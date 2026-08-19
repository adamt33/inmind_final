"""Strict Qwen multimodal judging for the isolated 26-row candidate."""

from __future__ import annotations

import argparse
import base64
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Sequence

ROOT_BOOTSTRAP = Path(__file__).resolve().parents[1]
if str(ROOT_BOOTSTRAP) not in sys.path:
    sys.path.insert(0, str(ROOT_BOOTSTRAP))

import httpx
from pydantic import ValidationError

from evaluation.evaluation_environment import load_qwen_evaluation_environment
from evaluation.judges.qwen_generation_judge import (
    JudgeResult,
    JudgeUsage,
    QwenJudgeConfig,
    TechnicalJudgeError,
    WIRE_ADAPTER_VERSION,
    build_judge_messages,
    normalize_provider_wire,
)
from evaluation.multimodal_candidate import (
    ROOT,
    RUNTIME_ROOT,
    canonical_sha256,
    sha256_file,
)
from evaluation.run_multimodal_candidate_evaluation import (
    CANARY_ARTIFACT as GEMINI_CANARY,
    CANARY_IDS,
    CORPUS_MANIFEST,
    DATASET,
    OUTPUTS as MULTIMODAL_OUTPUTS,
    TEXT_OUTPUTS,
    atomic_json,
    atomic_jsonl,
    verify_inputs,
)


TEXT_JUDGMENTS = ROOT / "evaluation/results/coursepilot_v2_generation_judgments_v4.jsonl"
QWEN_CANARY = ROOT / "evaluation/results/coursepilot_v2_multimodal_qwen_canary.json"
QWEN_JUDGMENTS = ROOT / "evaluation/results/coursepilot_v2_multimodal_qwen_judgments.jsonl"
QWEN_SUMMARY = ROOT / "evaluation/results/coursepilot_v2_multimodal_qwen_summary.json"
QWEN_INPUT_USD_PER_MILLION = 0.4
QWEN_OUTPUT_USD_PER_MILLION = 1.6


class MultimodalJudgeError(RuntimeError):
    """Sanitized multimodal-judge orchestration failure."""


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise MultimodalJudgeError("Expected JSON object")
    return value


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _wire_errors(exc: ValidationError) -> tuple[dict[str, Any], ...]:
    return tuple(
        {
            "location": [str(part) for part in error["loc"]],
            "error_code": str(error["type"]),
        }
        for error in exc.errors(include_input=False, include_url=False)
    )


class QwenMultimodalJudge:
    """OpenAI-compatible image judge retaining the canonical strict adapter."""

    def __init__(
        self,
        config: QwenJudgeConfig,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self._client = httpx.Client(
            timeout=config.timeout_seconds,
            transport=transport,
            headers={"Authorization": f"Bearer {config.api_key}"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "QwenMultimodalJudge":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def judge(self, item: dict[str, Any], images: Sequence[dict[str, Any]]) -> JudgeResult:
        base_messages = build_judge_messages(item)
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": base_messages[1]["content"]}
        ]
        for image in images:
            data = base64.b64encode(image["image_bytes"]).decode("ascii")
            user_content.extend(
                [
                    {
                        "type": "text",
                        "text": (
                            f"Visual evidence {image['source_id']}: exact retrieved "
                            f"{image['citation_unit']} {image['unit_number']}."
                        ),
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{image['mime_type']};base64,{data}"
                        },
                    },
                ]
            )
        payload = {
            "model": self.config.model,
            "messages": [base_messages[0], {"role": "user", "content": user_content}],
            "temperature": 0,
            "stream": False,
            "response_format": {"type": "json_object"},
            "enable_thinking": False,
        }
        try:
            response = self._client.post(
                self.config.base_url + "/chat/completions", json=payload
            )
        except httpx.TimeoutException:
            raise TechnicalJudgeError("transport_timeout") from None
        except httpx.TransportError:
            raise TechnicalJudgeError("transport_error") from None
        if response.status_code >= 400:
            category = (
                "provider_rate_limit"
                if response.status_code == 429
                else "provider_server_error"
                if response.status_code >= 500
                else "provider_request_rejected"
            )
            raise TechnicalJudgeError(category)
        try:
            body = response.json()
            choice = body["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise TechnicalJudgeError("invalid_response_shape") from None
        usage_body = body.get("usage") or {}
        usage = JudgeUsage(
            input_tokens=int(usage_body.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage_body.get("completion_tokens", 0) or 0),
            total_tokens=int(usage_body.get("total_tokens", 0) or 0),
        )
        model = body.get("model") if isinstance(body.get("model"), str) else None
        finish = choice.get("finish_reason") if isinstance(choice.get("finish_reason"), str) else None
        if not isinstance(content, str):
            raise TechnicalJudgeError(
                "invalid_response_shape", usage=usage, provider_model=model, finish_reason=finish
            )
        try:
            raw = json.loads(content)
        except json.JSONDecodeError:
            raise TechnicalJudgeError(
                "invalid_json", usage=usage, provider_model=model, finish_reason=finish
            ) from None
        try:
            normalized = normalize_provider_wire(raw)
        except ValidationError as exc:
            raise TechnicalJudgeError(
                "wire_schema_violation",
                usage=usage,
                provider_model=model,
                finish_reason=finish,
                validation_errors=_wire_errors(exc),
            ) from None
        except Exception as exc:
            code = getattr(exc, "code", "compatibility_error")
            raise TechnicalJudgeError(
                f"wire_{code}", usage=usage, provider_model=model, finish_reason=finish
            ) from None
        if normalized.judgment.query_id != item["query_id"]:
            raise TechnicalJudgeError(
                "schema_query_id_mismatch",
                usage=usage,
                provider_model=model,
                finish_reason=finish,
            )
        return JudgeResult(
            judgment=normalized.judgment,
            usage=usage,
            provider_model=model,
            finish_reason=finish,
            provider_shape_variant=normalized.provider_shape_variant,
            score_reason_present=normalized.score_reason_present,
        )


def _joined(candidate_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    questions = {item["query_id"]: item for item in _json(DATASET)["questions"]}
    text_rows = {item["query_id"]: item for item in _jsonl(TEXT_OUTPUTS)}
    joined = []
    for candidate in candidate_rows:
        case = questions[candidate["query_id"]]
        text = text_rows[candidate["query_id"]]
        joined.append(
            {
                "query_id": candidate["query_id"],
                "question": case["question"],
                "answerability": "answerable",
                "retrieved_contexts": text["contexts"],
                "generated_answer": candidate["answer"],
                "concise_reference_answer": case["concise_reference_answer"],
                "reference_factual_checklist": case["reference_factual_claims"],
                "abstention_source_flag": candidate["answerable"] is False,
                "expected_courses": case["expected_courses"],
                "difficulty": case["difficulty"],
                "question_type": case["question_type"],
                "visual_evidence": candidate["visual_evidence"],
                "input_fingerprint_sha256": canonical_sha256(
                    {
                        "query_id": candidate["query_id"],
                        "answer": candidate["answer"],
                        "context": candidate["context_set_fingerprint_sha256"],
                        "visual": candidate["visual_record_sha256"],
                    }
                ),
            }
        )
    return joined


def _images(row: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for item in row["visual_evidence"]:
        path = RUNTIME_ROOT / "multimodal_renders" / f"{item['cache_key']}.png"
        if not path.is_file() or sha256_file(path) != item["rendered_image_sha256"]:
            raise MultimodalJudgeError("Visual cache integrity failure")
        result.append({**item, "image_bytes": path.read_bytes()})
    return result


def judge_one(judge: Any, row: dict[str, Any]) -> dict[str, Any]:
    attempts = 0
    usage = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    started = time.perf_counter()
    last_category = None
    last_errors: list[dict[str, Any]] = []
    while attempts < 2:
        attempts += 1
        try:
            result = judge.judge(row, _images(row))
            for key in usage:
                usage[key] += getattr(result.usage, key)
            if result.judgment.abstention_detected != row["abstention_source_flag"]:
                raise TechnicalJudgeError("schema_abstention_mismatch", usage=result.usage)
            return {
                "schema_version": "1.0",
                "wire_adapter_version": WIRE_ADAPTER_VERSION,
                "query_id": row["query_id"],
                "status": "valid",
                "judgment": result.judgment.model_dump(),
                "attempt_count": attempts,
                "retry_count": attempts - 1,
                "usage": usage,
                "latency_seconds": time.perf_counter() - started,
                "provider_model": result.provider_model,
                "finish_reason": result.finish_reason,
                "provider_shape_variant": result.provider_shape_variant,
                "score_reason_present": result.score_reason_present,
                "failure_category": None,
                "validation_errors": [],
                "input_fingerprint_sha256": row["input_fingerprint_sha256"],
            }
        except TechnicalJudgeError as exc:
            last_category = exc.category
            last_errors = list(exc.validation_errors)
            for key in usage:
                usage[key] += getattr(exc.usage, key)
    return {
        "schema_version": "1.0",
        "wire_adapter_version": WIRE_ADAPTER_VERSION,
        "query_id": row["query_id"],
        "status": "invalid",
        "judgment": None,
        "attempt_count": attempts,
        "retry_count": attempts - 1,
        "usage": usage,
        "latency_seconds": time.perf_counter() - started,
        "provider_model": None,
        "finish_reason": None,
        "provider_shape_variant": None,
        "score_reason_present": False,
        "failure_category": last_category,
        "validation_errors": last_errors,
        "input_fingerprint_sha256": row["input_fingerprint_sha256"],
    }


def _summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    valid = [row for row in rows if row["status"] == "valid"]
    usage = {
        key: sum(int(row["usage"][key]) for row in rows)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    dimensions = {}
    for dimension in ("faithfulness", "correctness", "relevance"):
        scores = [row["judgment"][dimension]["score"] for row in valid]
        dimensions[dimension] = {
            "mean": statistics.mean(scores) if scores else None,
            "distribution": {str(score): scores.count(score) for score in range(1, 6)},
        }
    latencies = sorted(float(row["latency_seconds"]) for row in rows)
    cost = (
        usage["input_tokens"] / 1_000_000 * QWEN_INPUT_USD_PER_MILLION
        + usage["output_tokens"] / 1_000_000 * QWEN_OUTPUT_USD_PER_MILLION
    )
    return {
        "schema_version": "1.0",
        "expected_rows": 26,
        "rows_in_denominator": 26,
        "valid_rows": len(valid),
        "invalid_rows": len(rows) - len(valid),
        "dimensions": dimensions,
        "abstention_count": sum(
            row["judgment"]["abstention_detected"] for row in valid
        ),
        "calls": sum(row["attempt_count"] for row in rows),
        "retries": sum(row["retry_count"] for row in rows),
        "usage": usage,
        "latency_seconds": {
            "mean": statistics.mean(latencies) if latencies else None,
            "median": statistics.median(latencies) if latencies else None,
            "p95": latencies[max(0, math.ceil(0.95 * len(latencies)) - 1)] if latencies else None,
        },
        "estimated_cost_usd": round(cost, 8),
        "provider_capability": {
            "model": "qwen3.7-plus-2026-05-26",
            "region": "Singapore",
            "image_input": True,
            "structured_output_non_thinking": True,
            "verified_from_official_model_documentation": True,
        },
    }


def run_rows(
    *, rows: Sequence[dict[str, Any]], judge: Any, output: Path
) -> list[dict[str, Any]]:
    saved = _jsonl(output) if output.exists() else []
    by_id = {row["query_id"]: row for row in saved}
    for index, source in enumerate(rows, 1):
        existing = by_id.get(source["query_id"], {})
        if existing.get("status") == "valid":
            if existing.get("input_fingerprint_sha256") != source["input_fingerprint_sha256"]:
                raise MultimodalJudgeError("Successful judge resume fingerprint mismatch")
            print(f"[{index:02d}/{len(rows)}] resumed", flush=True)
            continue
        result = judge_one(judge, source)
        by_id[source["query_id"]] = result
        atomic_jsonl(output, [by_id[item["query_id"]] for item in rows if item["query_id"] in by_id])
        print(f"[{index:02d}/{len(rows)}] {result['status']}", flush=True)
    return [by_id[item["query_id"]] for item in rows if item["query_id"] in by_id]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("canary", "full"))
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    verify_inputs()
    config = QwenJudgeConfig.from_environment(load_qwen_evaluation_environment())
    if args.mode == "canary":
        source_rows = _json(GEMINI_CANARY)["rows"]
        if [row["query_id"] for row in source_rows] != list(CANARY_IDS):
            raise MultimodalJudgeError("Gemini canary identity mismatch")
        joined = _joined(source_rows)
        with QwenMultimodalJudge(config) as judge:
            results = [judge_one(judge, row) for row in joined]
        atomic_json(
            QWEN_CANARY,
            {"schema_version": "1.0", "rows": results, "gate_passed": all(row["status"] == "valid" for row in results)},
        )
        if not all(row["status"] == "valid" for row in results):
            raise MultimodalJudgeError("Qwen multimodal canary gate failed")
        return 0


    if not QWEN_CANARY.exists() or not _json(QWEN_CANARY).get("gate_passed"):
        raise MultimodalJudgeError("Qwen canary gate has not passed")
    candidate_rows = _jsonl(MULTIMODAL_OUTPUTS)
    if len(candidate_rows) != 26 or any(row["status"] != "success" for row in candidate_rows):
        raise MultimodalJudgeError("Multimodal generation output is incomplete")
    joined = _joined(candidate_rows)
    with QwenMultimodalJudge(config) as judge:
        results = run_rows(rows=joined, judge=judge, output=QWEN_JUDGMENTS)
    atomic_json(QWEN_SUMMARY, _summary(results))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
