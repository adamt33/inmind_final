"""Final versioned multi-course GPT-5.6 Sol Exam Generator evaluation."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import Settings
from app.exam_parts_contracts import AnswerKeyQuestionV2, GeneratedQuestionV2
from app.exam_parts_wire import GeneratedQuestionPartsBundle
from evaluation.calibrate_exam_generator_v6 import calibrate
from evaluation.exam_generator_openai_provider import (
    OPENAI_EXAM_MODEL,
    OpenAIExamComparisonProvider,
    OpenAIExamEvaluationConfig,
    estimated_openai_cost_usd,
)
from evaluation.exam_generator_openai_service_adapter import (
    OpenAIStructuredExamGenerator,
)
from evaluation.exam_provider_comparison import (
    ComparisonError,
    ProviderResult,
    ProviderUsage,
    atomic_write_json,
)
from evaluation.run_exam_generator_multicourse_v1 import (
    DATASET_SHA256,
    execute,
    load_frozen_inputs,
)


POLICY = Path(
    "evaluation/datasets/exam_generator_multicourse_validation_policy_v6.json"
)
POLICY_SHA256 = "326f16c4532bbb5b272e13dd9224cec9d29c05541a77949c225592ecbdafc530"
PRIOR_FINAL = Path("evaluation/results/exam_generator_multicourse_v1_final.json")
CALIBRATION = Path("evaluation/results/exam_generator_v6_offline_calibration.json")
CHECKPOINT = Path("evaluation/results/exam_generator_multicourse_v6_checkpoint.json")
OUTPUT = Path("evaluation/results/exam_generator_multicourse_v6_generation.json")
ARTIFACT_ROOT = Path("evaluation/results/exam_generator_multicourse_v6_artifacts")
EVALUATION_ID = "coursepilot-exam-generator-multicourse-v6-final"


class AtomicV6ProviderCheckpoint:
    """Persist normalized provider responses before canonical validation."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.case_id: str | None = None
        if path.exists():
            self.state = json.loads(path.read_text(encoding="utf-8"))
            if (
                self.state.get("dataset_sha256") != DATASET_SHA256
                or self.state.get("policy_sha256") != POLICY_SHA256
            ):
                raise RuntimeError("v6_provider_checkpoint_hash_mismatch")
        else:
            self.state = {
                "schema_version": "exam-generator-v6-provider-checkpoint",
                "evaluation_id": EVALUATION_ID,
                "dataset_sha256": DATASET_SHA256,
                "policy_sha256": POLICY_SHA256,
                "events": {},
            }
            atomic_write_json(self.path, self.state)

    def set_case_id(self, case_id: str) -> None:
        self.case_id = case_id

    def _key(self, question_key: str, attempt_type: str) -> str:
        if self.case_id is None:
            raise RuntimeError("v6_checkpoint_case_not_selected")
        return f"{self.case_id}:{question_key}:{attempt_type}"

    def record_result(self, context, specification, attempt_type, result) -> None:
        key = self._key(specification.question_key, attempt_type)
        event = {
            "case_id": self.case_id,
            "question_key": specification.question_key,
            "attempt_type": attempt_type,
            "status": "normalized_response_received",
            "request_count": result.calls,
            "technical_retry_count": result.technical_retries,
            "prompt_tokens": result.usage.prompt_tokens,
            "completion_tokens": result.usage.completion_tokens,
            "total_tokens": result.usage.total_tokens,
            "latency_ms": round(result.latency_ms, 3),
            "estimated_cost_usd": estimated_openai_cost_usd(result.usage),
            "normalized_bundle": {
                "question": result.bundle.question.model_dump(mode="json"),
                "solution": result.bundle.solution.model_dump(mode="json"),
            },
        }
        existing = self.state["events"].get(key)
        if existing is not None and existing != event:
            raise RuntimeError("v6_completed_provider_response_conflict")
        self.state["events"][key] = event
        atomic_write_json(self.path, self.state)

    def record_failure(self, context, specification, attempt_type, error) -> None:
        key = self._key(specification.question_key, attempt_type)
        event = {
            "case_id": self.case_id,
            "question_key": specification.question_key,
            "attempt_type": attempt_type,
            "status": "provider_failure",
            "request_count": error.calls,
            "technical_retry_count": error.technical_retries,
            "prompt_tokens": error.usage.prompt_tokens,
            "completion_tokens": error.usage.completion_tokens,
            "total_tokens": error.usage.total_tokens,
            "latency_ms": round(error.latency_ms, 3),
            "estimated_cost_usd": estimated_openai_cost_usd(error.usage),
            "failure_category": error.category,
            "retryable": bool(error.retryable),
        }
        existing = self.state["events"].get(key)
        if existing is not None and existing != event:
            raise RuntimeError("v6_completed_provider_response_conflict")
        self.state["events"][key] = event
        atomic_write_json(self.path, self.state)

    def replay_result(self, context, specification, attempt_type):
        event = self.state["events"].get(
            self._key(specification.question_key, attempt_type)
        )
        if not event or event.get("status") != "normalized_response_received":
            return None
        value = event["normalized_bundle"]
        return ProviderResult(
            bundle=GeneratedQuestionPartsBundle(
                question=GeneratedQuestionV2.model_validate(value["question"]),
                solution=AnswerKeyQuestionV2.model_validate(value["solution"]),
            ),
            latency_ms=float(event["latency_ms"]),
            usage=ProviderUsage(
                prompt_tokens=int(event["prompt_tokens"]),
                completion_tokens=int(event["completion_tokens"]),
                total_tokens=int(event["total_tokens"]),
            ),
            calls=int(event["request_count"]),
            technical_retries=int(event["technical_retry_count"]),
        )

    def replay_failure(self, context, specification, attempt_type):
        event = self.state["events"].get(
            self._key(specification.question_key, attempt_type)
        )
        if not event or event.get("status") != "provider_failure":
            return None
        return ComparisonError(
            str(event["failure_category"]),
            retryable=bool(event["retryable"]),
            calls=int(event["request_count"]),
            technical_retries=int(event["technical_retry_count"]),
            usage=ProviderUsage(
                prompt_tokens=int(event["prompt_tokens"]),
                completion_tokens=int(event["completion_tokens"]),
                total_tokens=int(event["total_tokens"]),
            ),
            latency_ms=float(event["latency_ms"]),
            diagnostic={"request_stage": "provider_request", "request_sent": True},
        )


class CheckpointedV6Generator(OpenAIStructuredExamGenerator):
    def __init__(self, provider, checkpoint: AtomicV6ProviderCheckpoint) -> None:
        self.checkpoint = checkpoint
        super().__init__(
            provider,
            replay_result=checkpoint.replay_result,
            replay_failure=checkpoint.replay_failure,
            on_provider_result=checkpoint.record_result,
            on_provider_failure=checkpoint.record_failure,
        )

    def set_case_id(self, case_id: str) -> None:
        self.checkpoint.set_case_id(case_id)


def preflight() -> dict[str, Any]:
    load_frozen_inputs()
    if not PRIOR_FINAL.is_file():
        raise RuntimeError("v6_prior_result_missing")
    prior = json.loads(PRIOR_FINAL.read_text(encoding="utf-8"))
    if prior.get("status") != "failed":
        raise RuntimeError("v6_prior_result_unexpected")
    if not POLICY.is_file() or _sha256(POLICY) != POLICY_SHA256:
        raise RuntimeError("v6_policy_hash_mismatch")
    calibration = calibrate(output_path=CALIBRATION)
    config = OpenAIExamEvaluationConfig.from_environment()
    result = {
        "frozen_cases": 13,
        "dataset_unchanged": True,
        "prior_result_preserved": True,
        "prior_result_classification": "academically_inconclusive — evaluation_harness_failure",
        "policy_frozen": True,
        "calibration_passed": calibration["passed"],
        "model": config.model,
        "reasoning_effort": config.reasoning_effort,
        "api_key_configured": bool(config.api_key.get_secret_value()),
        "feature_default_enabled": Settings.model_fields[
            "exam_generator_enabled"
        ].default,
        "production_provider": Settings.model_fields[
            "exam_generator_provider"
        ].default,
    }
    if not calibration["passed"]:
        raise RuntimeError("v6_offline_calibration_failed")
    if result["feature_default_enabled"] is not False:
        raise RuntimeError("v6_feature_default_changed")
    return result


def _sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


async def run() -> dict[str, Any]:
    preflight()
    checkpoint = AtomicV6ProviderCheckpoint(CHECKPOINT)
    provider = OpenAIExamComparisonProvider(
        OpenAIExamEvaluationConfig.from_environment()
    )
    generator = CheckpointedV6Generator(provider, checkpoint)
    return await execute(
        output=OUTPUT,
        artifact_root=ARTIFACT_ROOT,
        provider=generator,
        policy_sha256=POLICY_SHA256,
        evaluation_id=EVALUATION_ID,
        schema_version="exam-generator-multicourse-v6",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    status = preflight()
    print(json.dumps(status, indent=2))
    if not args.execute:
        return 0
    result = asyncio.run(run())
    print(json.dumps(result.get("accounting", {}), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
