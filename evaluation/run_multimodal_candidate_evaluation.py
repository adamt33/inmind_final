"""Prepare and run the isolated CoursePilot multimodal generation candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

ROOT_BOOTSTRAP = Path(__file__).resolve().parents[1]
if str(ROOT_BOOTSTRAP) not in sys.path:
    sys.path.insert(0, str(ROOT_BOOTSTRAP))

from google import genai
from google.genai import types
from pydantic import ValidationError

from app.generation import (
    GenerationOutput,
    _language_controlled_prompt,
    _parse_generation_output,
)
from app.language_control import abstention_answer, determine_response_language
from evaluation.multimodal_candidate import (
    ROOT,
    RUNTIME_ROOT,
    EvidenceMode,
    RenderedUnit,
    canonical_sha256,
    decide_evidence_mode,
    render_saved_top_five,
    safe_visual_manifest_record,
    select_nonvisual_controls,
    sha256_file,
)


DATASET = ROOT / "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json"
TEXT_OUTPUTS = ROOT / "evaluation/results/coursepilot_v2_generation_outputs.jsonl"
CORPUS_MANIFEST = ROOT / "evaluation/results/coursepilot_corpus_v2_manifest.json"
SCORING_POLICY = ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_scoring_policy.json"
TEXT_JUDGMENTS = ROOT / "evaluation/results/coursepilot_v2_generation_judgments_v4.jsonl"
AGENT_DATASET = ROOT / "evaluation/datasets/coursepilot_agent_system_evaluation.json"
AGENT_RESULT = ROOT / "evaluation/results/coursepilot_agent_system_evaluation.json"
AGENT_REPORT = (
    ROOT
    / "evaluation/results/coursepilot_mandatory_evaluation_report_historical.md"
)

BASELINE_METADATA = ROOT / "evaluation/results/coursepilot_agent_pre_multimodal_baseline.json"
CONTROL_ARTIFACT = ROOT / "evaluation/results/coursepilot_v2_multimodal_nonvisual_controls.json"
VISUAL_MANIFEST = ROOT / "evaluation/results/coursepilot_v2_multimodal_visual_evidence_manifest.json"
CANARY_ARTIFACT = ROOT / "evaluation/results/coursepilot_v2_multimodal_gemini_canary.json"
CANARY_ROWS = RUNTIME_ROOT / "multimodal_gemini_canary_rows.jsonl"
OUTPUTS = ROOT / "evaluation/results/coursepilot_v2_multimodal_outputs.jsonl"
SUMMARY = ROOT / "evaluation/results/coursepilot_v2_multimodal_run_summary.json"

EXPECTED_HASHES = {
    DATASET: "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b",
    TEXT_OUTPUTS: "87b610d7fff2c17b3753a5929ebfba79dcd9d58fcabf9deb3ccc1c659d687802",
    CORPUS_MANIFEST: "51b5fc84da9fbcadbf4d31d022801c771ae9bee8c4ee59498e16eb27ffbaa598",
    SCORING_POLICY: "303fcab9bcb2b44de0016913778ff74b6383cad604fa122d3cd786a78e185a0b",
    TEXT_JUDGMENTS: "1aa77395ef8e166f26843b86173950cbb220eed8dc3a22c22b8ee5188377821d",
    AGENT_DATASET: "31c156229ecfa23eef35c8ba9249b1087855b56c305b2cfc9731186cad9617d9",
    AGENT_RESULT: "41c49c24ff3ec0fc73b14aa592671497e4d3e4eb929522525e849afa3b42cdcc",
    AGENT_REPORT: "f92564891d4b3590da3889ec0b8a8bbd30b449ab9ad60f70680db75247a2ba46",
}
CANARY_IDS = ("CV2-F-SS-03", "CV2-F-EL-03")
GEMINI_INPUT_USD_PER_MILLION = 0.30
GEMINI_OUTPUT_USD_PER_MILLION = 2.50
MIN_GEMINI_CALL_INTERVAL_SECONDS = 4.5


class CandidateRunError(RuntimeError):
    """Sanitized candidate-run failure."""


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CandidateRunError("Expected a JSON object")
    return value


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _atomic_write(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False, newline="\n"
    ) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def atomic_json(path: Path, value: Any) -> None:
    _atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def atomic_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    _atomic_write(
        path,
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
    )


def verify_inputs() -> dict[str, str]:
    observed = {}
    for path, expected in EXPECTED_HASHES.items():
        actual = sha256_file(path)
        if actual != expected:
            raise CandidateRunError(f"Frozen input hash mismatch: {path.name}")
        observed[path.relative_to(ROOT).as_posix()] = actual
    return observed


def _timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def build_baseline_metadata(input_hashes: dict[str, str]) -> dict[str, Any]:
    result = _load_json(AGENT_RESULT)
    failures = []
    for row in result["results"]:
        if not row["score"].get("passed", False):
            failures.append(
                {
                    "case_id": row["case_id"],
                    "category": row["category"],
                    "expected_first_route": row["expected"].get("first_route"),
                    "actual_first_route": row["actual"].get("first_route"),
                    "diagnosis": row["score"].get("diagnosis"),
                }
            )
    return {
        "schema_version": "1.0",
        "label": "pre_multimodal",
        "created_at": _timestamp(),
        "dataset": {
            "path": AGENT_DATASET.relative_to(ROOT).as_posix(),
            "sha256": input_hashes[AGENT_DATASET.relative_to(ROOT).as_posix()],
        },
        "result": {
            "path": AGENT_RESULT.relative_to(ROOT).as_posix(),
            "sha256": input_hashes[AGENT_RESULT.relative_to(ROOT).as_posix()],
        },
        "report": {
            "path": AGENT_REPORT.relative_to(ROOT).as_posix(),
            "sha256": input_hashes[AGENT_REPORT.relative_to(ROOT).as_posix()],
            "status": "provisional_until_multimodal_and_final_routing_evaluation",
        },
        "metrics": result["aggregate"],
        "known_routing_weaknesses": failures,
        "production_evidence_mode": "text_only",
    }


def prepare_offline_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    hashes = verify_inputs()
    dataset = _load_json(DATASET)
    rows = {row["query_id"]: row for row in _load_jsonl(TEXT_OUTPUTS)}
    questions = dataset["questions"]
    controls = select_nonvisual_controls(questions, 26)
    visual = [row for row in questions if row["visual_dependency"]]
    if len(visual) != 26 or len(controls) != 26:
        raise CandidateRunError("Frozen subset cardinality mismatch")

    evaluated = []
    for expected_visual, selected in ((True, visual), (False, controls)):
        for case in selected:
            context_row = rows[case["query_id"]]
            course = None if case["cross_course"] else case["expected_courses"][0]
            decision = decide_evidence_mode(
                question=case["question"],
                course=course,
                retrieved_metadata=context_row["contexts"],
            )
            evaluated.append(
                {
                    "query_id": case["query_id"],
                    "expected_visual": expected_visual,
                    "decision": decision.model_dump(mode="json"),
                }
            )
    tp = sum(x["expected_visual"] and x["decision"]["mode"] == "text_and_image" for x in evaluated)
    fn = sum(x["expected_visual"] and x["decision"]["mode"] != "text_and_image" for x in evaluated)
    fp = sum(not x["expected_visual"] and x["decision"]["mode"] == "text_and_image" for x in evaluated)
    tn = sum(not x["expected_visual"] and x["decision"]["mode"] != "text_and_image" for x in evaluated)
    control_artifact = {
        "schema_version": "1.0",
        "created_at": _timestamp(),
        "selection": "deterministic course-balanced round-robin before provider execution",
        "dataset_sha256": hashes[DATASET.relative_to(ROOT).as_posix()],
        "visual_count": len(visual),
        "nonvisual_control_count": len(controls),
        "nonvisual_control_query_ids": [item["query_id"] for item in controls],
        "decision_contract_inputs": ["user_query", "safe_course_context", "retrieved_metadata"],
        "benchmark_labels_available_to_decision": False,
        "results": evaluated,
        "metrics": {
            "true_positive": tp,
            "false_negative": fn,
            "false_positive": fp,
            "true_negative": tn,
            "visual_sensitivity": tp / (tp + fn) if tp + fn else 0.0,
            "nonvisual_specificity": tn / (tn + fp) if tn + fp else 0.0,
            "unnecessary_visual_invocation_rate": fp / (fp + tn) if fp + tn else 0.0,
        },
    }
    baseline = build_baseline_metadata(hashes)
    atomic_json(BASELINE_METADATA, baseline)
    atomic_json(CONTROL_ARTIFACT, control_artifact)
    return baseline, control_artifact


@dataclass(frozen=True)
class GeminiCandidateResult:
    output: GenerationOutput
    usage: dict[str, int]
    model: str
    rate_limit_wait_seconds: float = 0.0


class GeminiMultimodalGenerator:
    def __init__(
        self,
        *,
        api_key: str,
        model: str,
        minimum_call_interval_seconds: float = MIN_GEMINI_CALL_INTERVAL_SECONDS,
    ) -> None:
        self._client = genai.Client(api_key=api_key)
        self.model = model
        self.minimum_call_interval_seconds = minimum_call_interval_seconds
        self._last_call_started: float | None = None
        self.last_wait_seconds = 0.0

    def generate(
        self,
        *,
        question: str,
        contexts: Sequence[dict[str, Any]],
        rendered: Sequence[RenderedUnit],
    ) -> GeminiCandidateResult:
        labelled = {str(item["source_id"]): item for item in contexts}
        language = determine_response_language(question, "auto")
        prompt = _language_controlled_prompt(
            question=question,
            labelled_sources=labelled,
            target_language=language.target_language,
        )
        contents: list[Any] = [prompt]
        for unit in rendered:
            metadata = unit.metadata
            contents.append(
                f"[{metadata['source_id']} visual evidence: exact retrieved "
                f"{metadata['citation_unit']} {metadata['unit_number']}]"
            )
            contents.append(
                types.Part.from_bytes(
                    data=unit.image_bytes,
                    mime_type=metadata["mime_type"],
                )
            )
        now = time.monotonic()
        wait_seconds = (
            max(0.0, self.minimum_call_interval_seconds - (now - self._last_call_started))
            if self._last_call_started is not None
            else 0.0
        )
        if wait_seconds:
            time.sleep(wait_seconds)
        self.last_wait_seconds = wait_seconds
        self._last_call_started = time.monotonic()
        response = self._client.models.generate_content(
            model=self.model,
            contents=contents,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=GenerationOutput,
            ),
        )
        output = _parse_generation_output(response)
        usage_source = getattr(response, "usage_metadata", None)
        usage = {
            "input_tokens": int(getattr(usage_source, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(usage_source, "candidates_token_count", 0) or 0),
            "total_tokens": int(getattr(usage_source, "total_token_count", 0) or 0),
        }
        return GeminiCandidateResult(
            output=output,
            usage=usage,
            model=self.model,
            rate_limit_wait_seconds=wait_seconds,
        )


def _citation(context: dict[str, Any]) -> dict[str, Any]:
    return {
        key: context.get(key)
        for key in (
            "source_id",
            "course",
            "document_id",
            "filename",
            "file_type",
            "page_number",
            "citation_unit",
            "unit_number",
            "chunk_id",
        )
    }


def _failure_category(exc: Exception) -> str:
    code = getattr(exc, "code", None)
    status_code = getattr(exc, "status_code", None)
    if code == 429 or status_code == 429:
        return "provider_rate_limit"
    name = type(exc).__name__.casefold()
    if isinstance(exc, ValidationError) or "validation" in name:
        return "schema_validation"
    if "timeout" in name:
        return "provider_timeout"
    if "resourceexhausted" in name or "rate" in name:
        return "provider_rate_limit"
    if isinstance(exc, CandidateRunError):
        return "candidate_validation"
    return "provider_execution"


def _safe_provider_diagnostic(exc: Exception) -> dict[str, Any]:
    code = getattr(exc, "code", None)
    if code is None:
        code = getattr(exc, "status_code", None)
    return {
        "exception_type": type(exc).__name__,
        "status_code": int(code) if isinstance(code, int) else None,
    }


def collect_candidate_row(
    *,
    case: dict[str, Any],
    text_row: dict[str, Any],
    manifest_by_id: dict[str, dict[str, Any]],
    generator: Any,
    input_hashes: dict[str, str],
    renderer: Callable[..., RenderedUnit] | None = None,
    maximum_attempts: int = 2,
) -> tuple[dict[str, Any], dict[str, Any]]:
    started = time.perf_counter()
    rendered = render_saved_top_five(
        contexts=text_row["contexts"],
        manifest_by_id=manifest_by_id,
        **({"renderer": renderer} if renderer is not None else {}),
    )
    visual_record = safe_visual_manifest_record(case["query_id"], rendered)
    row: dict[str, Any] = {
        "schema_version": "1.0",
        "query_id": case["query_id"],
        "question": case["question"],
        "expected_courses": case["expected_courses"],
        "status": "failed",
        "answer": None,
        "answerable": None,
        "citations": [],
        "context_set_fingerprint_sha256": text_row["context_set_fingerprint_sha256"],
        "text_context_hashes": [item["text_sha256"] for item in text_row["contexts"]],
        "visual_record_sha256": visual_record["record_sha256"],
        "visual_evidence": visual_record["images"],
        "image_count": len(rendered),
        "retrieval_condition": text_row["condition"],
        "top_k": 5,
        "retrieval_rankings_reused": True,
        "provider_model": generator.model,
        "calls": {"gemini": 0, "retries": 0},
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "latency_seconds": None,
        "failure_category": None,
        "safe_provider_diagnostic": None,
        "rate_limit_wait_seconds": 0.0,
        "input_fingerprint_sha256": canonical_sha256(
            {
                "query_id": case["query_id"],
                "question": case["question"],
                "context": text_row["context_set_fingerprint_sha256"],
                "visual": visual_record["record_sha256"],
                "inputs": input_hashes,
            }
        ),
    }
    last_error: Exception | None = None
    for attempt in range(maximum_attempts):
        row["calls"]["gemini"] += 1
        row["calls"]["retries"] = attempt
        try:
            result = generator.generate(
                question=case["question"],
                contexts=text_row["contexts"],
                rendered=rendered,
            )
            valid_ids = {
                str(item["source_id"]): item for item in text_row["contexts"]
            }
            used = [
                item
                for item in dict.fromkeys(result.output.used_source_ids)
                if item in valid_ids
            ]
            answerable = bool(
                result.output.answerable and result.output.answer.strip() and used
            )
            if not answerable:
                used = []
            language = determine_response_language(case["question"], "auto")
            row["answerable"] = answerable
            row["answer"] = (
                result.output.answer.strip()
                if answerable
                else abstention_answer(language.target_language)
            )
            row["citations"] = [_citation(valid_ids[source_id]) for source_id in used]
            row["usage"] = result.usage
            row["rate_limit_wait_seconds"] += result.rate_limit_wait_seconds
            row["status"] = "success"
            break
        except Exception as exc:
            last_error = exc
            row["failure_category"] = _failure_category(exc)
            row["safe_provider_diagnostic"] = _safe_provider_diagnostic(exc)
            row["rate_limit_wait_seconds"] += float(
                getattr(generator, "last_wait_seconds", 0.0)
            )
    row["latency_seconds"] = max(
        0.0,
        time.perf_counter() - started - row["rate_limit_wait_seconds"],
    )
    if row["status"] != "success" and last_error is None:
        row["failure_category"] = "unknown"
    return row, visual_record


def _summary(rows: Sequence[dict[str, Any]], hashes: dict[str, str]) -> dict[str, Any]:
    successful = [row for row in rows if row["status"] == "success"]
    latencies = [float(row["latency_seconds"]) for row in rows]
    usage = {
        name: sum(int(row["usage"].get(name, 0)) for row in rows)
        for name in ("input_tokens", "output_tokens", "total_tokens")
    }
    estimated_cost = (
        usage["input_tokens"] / 1_000_000 * GEMINI_INPUT_USD_PER_MILLION
        + usage["output_tokens"] / 1_000_000 * GEMINI_OUTPUT_USD_PER_MILLION
    )
    return {
        "schema_version": "1.0",
        "created_at": _timestamp(),
        "status": "complete" if len(successful) == 26 else "incomplete",
        "expected_rows": 26,
        "completed_rows": len(successful),
        "failed_rows": len(rows) - len(successful),
        "retrieval_calls": 0,
        "query_embedding_calls": 0,
        "gemini_calls": sum(row["calls"]["gemini"] for row in rows),
        "retries": sum(row["calls"]["retries"] for row in rows),
        "abstention_count": sum(row.get("answerable") is False for row in successful),
        "citation_valid_rows": sum(bool(row["citations"]) or row.get("answerable") is False for row in successful),
        "image_count": sum(row["image_count"] for row in rows),
        "usage": usage,
        "estimated_gemini_cost_usd": round(estimated_cost, 8),
        "latency_seconds": {
            "mean": statistics.mean(latencies) if latencies else 0.0,
            "median": statistics.median(latencies) if latencies else 0.0,
            "p95": sorted(latencies)[max(0, int(len(latencies) * 0.95 + 0.999) - 1)] if latencies else 0.0,
        },
        "immutable_input_hashes": hashes,
    }


def run_rows(
    *,
    query_ids: Sequence[str],
    output_path: Path,
    generator: Any,
    progress: Callable[[int, int, str], None] | None = None,
    renderer: Callable[..., RenderedUnit] | None = None,
) -> list[dict[str, Any]]:
    hashes = verify_inputs()
    dataset = _load_json(DATASET)
    cases = {item["query_id"]: item for item in dataset["questions"]}
    text_rows = {item["query_id"]: item for item in _load_jsonl(TEXT_OUTPUTS)}
    manifest_by_id = {
        item["document_id"]: item for item in _load_json(CORPUS_MANIFEST)["documents"]
    }
    saved = _load_jsonl(output_path) if output_path.exists() else []
    by_id = {row["query_id"]: row for row in saved}
    visual_records: dict[str, dict[str, Any]] = {}
    if VISUAL_MANIFEST.exists():
        existing = _load_json(VISUAL_MANIFEST)
        visual_records = {row["query_id"]: row for row in existing.get("records", [])}
    for index, query_id in enumerate(query_ids, 1):
        existing = by_id.get(query_id)
        if existing and existing.get("status") == "success":
            visual = visual_records.get(query_id)
            if visual is None:
                raise CandidateRunError("Successful resume row lacks visual provenance")
            expected_fingerprint = canonical_sha256(
                {
                    "query_id": query_id,
                    "question": cases[query_id]["question"],
                    "context": text_rows[query_id]["context_set_fingerprint_sha256"],
                    "visual": visual["record_sha256"],
                    "inputs": hashes,
                }
            )
            if existing.get("input_fingerprint_sha256") != expected_fingerprint:
                raise CandidateRunError("Successful resume input fingerprint mismatch")
            if progress:
                progress(index, len(query_ids), "resumed")
            continue
        row, visual = collect_candidate_row(
            case=cases[query_id],
            text_row=text_rows[query_id],
            manifest_by_id=manifest_by_id,
            generator=generator,
            input_hashes=hashes,
            renderer=renderer,
            maximum_attempts=(1 if existing else 2),
        )
        if existing:
            row["calls"]["gemini"] += int(existing["calls"].get("gemini", 0))
            row["calls"]["retries"] += int(existing["calls"].get("retries", 0))
            row["rate_limit_wait_seconds"] += float(
                existing.get("rate_limit_wait_seconds", 0.0)
            )
            row["quota_recovery_continuation"] = True
        by_id[query_id] = row
        visual_records[query_id] = visual
        ordered = [by_id[item] for item in query_ids if item in by_id]
        atomic_jsonl(output_path, ordered)
        atomic_json(
            VISUAL_MANIFEST,
            {
                "schema_version": "1.0",
                "selection_policy": "saved_phase4c_top5_only",
                "ground_truth_available_to_selector": False,
                "records": [visual_records[key] for key in sorted(visual_records)],
            },
        )
        if progress:
            progress(index, len(query_ids), row["status"])
    return [by_id[item] for item in query_ids if item in by_id]


def enforce_candidate_answer_contract(
    rows: Sequence[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Clear citations on abstentions, matching the production answer contract."""

    normalized = []
    for source in rows:
        row = dict(source)
        if row.get("answerable") is False and row.get("citations"):
            row["citations"] = []
            row["contract_normalization"] = "cleared_abstention_citations"
        normalized.append(row)
    return normalized


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "canary", "full"), required=True)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "prepare":
        prepare_offline_artifacts()
        print("offline_preparation=PASS")
        return 0

    hashes = verify_inputs()
    from app.core.config import Settings

    settings = Settings()
    api_key = settings.get_gemini_api_key()
    if not api_key:
        raise CandidateRunError("Gemini generation is not configured")
    if settings.generation_model != "gemini-3.5-flash-lite":
        raise CandidateRunError("Unexpected generation model")
    generator = GeminiMultimodalGenerator(api_key=api_key, model=settings.generation_model)
    if args.mode == "canary":
        rows = run_rows(query_ids=CANARY_IDS, output_path=CANARY_ROWS, generator=generator)
        atomic_json(
            CANARY_ARTIFACT,
            {
                "schema_version": "1.0",
                "created_at": _timestamp(),
                "gate": "two structurally valid multimodal answers",
                "rows": rows,
            },
        )
        if len(rows) != 2 or any(row["status"] != "success" for row in rows):
            raise CandidateRunError("Multimodal canary gate failed")
        return 0

    dataset = _load_json(DATASET)
    query_ids = [item["query_id"] for item in dataset["questions"] if item["visual_dependency"]]
    rows = run_rows(
        query_ids=query_ids,
        output_path=OUTPUTS,
        generator=generator,
        progress=lambda index, total, status: print(f"[{index:02d}/{total}] {status}", flush=True),
    )
    atomic_json(SUMMARY, _summary(rows, hashes))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
