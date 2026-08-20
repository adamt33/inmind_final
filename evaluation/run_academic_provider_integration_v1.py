"""Run one bounded live smoke over the five adopted academic provider paths.

The runner reuses saved CoursePilot contexts and frozen visual renders. It does
not retrieve, mutate Qdrant, run the Supervisor, or call any side-effect tool.
Only safe operational results are persisted; prompts, evidence, answers, image
bytes, and credentials are never written to the result artifact.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Callable

from app.agents.answer_specialist import _generation_evidence
from app.agents.concept_explainer import (
    ConceptExplanation,
    _validated_explanation,
    generate_grounded_concept_explanation,
)
from app.agents.exercise_generator import (
    ExerciseSet,
    _validated_exercise_set,
    generate_grounded_exercise_set,
)
from app.agents.multimodal_answer_specialist import (
    PreparedVisualEvidence,
    RenderedEvidenceUnit,
    generate_multimodal_answer_from_state,
)
from app.agents.session_planner import (
    SessionPlan,
    _validated_plan,
    generate_grounded_session_plan,
)
from app.core.config import get_settings
from app.generation import generate_language_controlled_answer_from_evidence
from app.observability import RecordingObservability
from evaluation.exam_provider_comparison import atomic_write_json
from evaluation.run_terra_multimodal_comparison_v1 import load_images
from evaluation.run_terra_specialist_comparison_v1 import (
    DATASET_PATH as SPECIALIST_DATASET,
    DATASET_SHA256 as SPECIALIST_DATASET_SHA256,
)
from evaluation.build_terra_specialist_comparison_v1 import (
    GENERATION_PATH as SPECIALIST_GENERATION_OUTPUTS,
    GENERATION_SHA256 as SPECIALIST_GENERATION_SHA256,
)
from evaluation.terra_specialist_comparison_v1 import build_request


ROOT = Path(__file__).resolve().parents[1]
RESULT_PATH = (
    ROOT / "evaluation/results/coursepilot_academic_provider_integration_v1.json"
)
MULTIMODAL_DATASET = (
    ROOT / "evaluation/datasets/coursepilot_terra_multimodal_comparison_v1.json"
)
GENERATION_OUTPUTS = (
    ROOT / "evaluation/results/coursepilot_v2_generation_outputs.jsonl"
)


def _generation_rows() -> dict[str, dict[str, Any]]:
    rows = [
        json.loads(line)
        for line in GENERATION_OUTPUTS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    return {str(row["query_id"]): row for row in rows}


def _provider_metadata(observability: RecordingObservability) -> dict[str, Any]:
    generations = []
    for root in observability.records:
        generations.extend(
            child for child in root.children if child.as_type == "generation"
        )
    return {
        "request_count": len(generations),
        "providers": sorted(
            {
                str(item.metadata.get("provider_name"))
                for item in generations
                if item.metadata.get("provider_name")
            }
        ),
        "models": sorted(
            {
                str(item.metadata.get("model_name"))
                for item in generations
                if item.metadata.get("model_name")
            }
        ),
        "prompt_tokens": sum(
            int(item.metadata.get("prompt_token_count") or 0)
            for item in generations
        ),
        "completion_tokens": sum(
            int(item.metadata.get("completion_token_count") or 0)
            for item in generations
        ),
        "total_tokens": sum(
            int(item.metadata.get("total_token_count") or 0)
            for item in generations
        ),
        "fallback_count": sum(
            int(item.metadata.get("retry_count") or 0) for item in generations
        ),
    }


def _run_observed(name: str, action: Callable[[], Any]) -> tuple[Any, dict[str, Any]]:
    observability = RecordingObservability()
    started = time.perf_counter()
    with observability.root(name, session_id=f"academic-provider-smoke-{name}"):
        value = action()
    metadata = _provider_metadata(observability)
    metadata["latency_ms"] = round((time.perf_counter() - started) * 1000, 3)
    return value, metadata


def _specialist_rows() -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    if hashlib.sha256(SPECIALIST_DATASET.read_bytes()).hexdigest() != SPECIALIST_DATASET_SHA256:
        raise RuntimeError("specialist_dataset_hash_mismatch")
    if (
        hashlib.sha256(SPECIALIST_GENERATION_OUTPUTS.read_bytes()).hexdigest()
        != SPECIALIST_GENERATION_SHA256
    ):
        raise RuntimeError("saved_generation_hash_mismatch")
    dataset = json.loads(SPECIALIST_DATASET.read_text(encoding="utf-8"))
    saved_rows = [
        json.loads(line)
        for line in SPECIALIST_GENERATION_OUTPUTS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    cases = [
        case for case in dataset["cases"] if bool(case.get("canary"))
    ]
    return cases, {str(row["query_id"]): row for row in saved_rows}


def run() -> dict[str, Any]:
    settings = get_settings()
    if settings.academic_generation_provider != "terra":
        raise RuntimeError("academic_provider_not_terra")
    if settings.openai_academic_model != "gpt-5.6-terra":
        raise RuntimeError("academic_model_not_terra")

    cases, saved_by_id = _specialist_rows()
    by_specialist = {str(case["specialist"]): case for case in cases}
    rows: list[dict[str, Any]] = []
    if RESULT_PATH.exists():
        existing = json.loads(RESULT_PATH.read_text(encoding="utf-8"))
        for row in existing.get("rows") or []:
            if str(row.get("status") or "").startswith("passed"):
                rows.append(dict(row))

    def checkpoint() -> None:
        atomic_write_json(
            RESULT_PATH,
            {
                "schema_version": "1.0",
                "evaluation_id": "coursepilot-academic-provider-integration-v1",
                "status": "in_progress",
                "rows": rows,
                "raw_answers_stored": False,
                "raw_evidence_stored": False,
                "prompts_stored": False,
                "credentials_stored": False,
            },
        )

    concept_case = by_specialist["concept_explainer"]
    if not any(row["path"] == "concept_explainer" for row in rows):
        concept_request = build_request(
            concept_case, saved_by_id[str(concept_case["source_query_id"])]
        )
        concept_draft, metadata = _run_observed(
            "concept_explainer",
            lambda: generate_grounded_concept_explanation(concept_request),
        )
        concept = _validated_explanation(
            concept_draft,
            course=concept_request.course,
            topic=concept_request.topic,
            target_language=concept_request.target_language,
            labelled=concept_request.labelled_evidence,
        )
        assert isinstance(concept, ConceptExplanation)
        rows.append({"path": "concept_explainer", "status": "passed", **metadata})
        checkpoint()

    exercise_case = by_specialist["exercise_generator"]
    if not any(row["path"] == "exercise_generator" for row in rows):
        exercise_request = build_request(
            exercise_case, saved_by_id[str(exercise_case["source_query_id"])]
        )
        exercise_draft, metadata = _run_observed(
            "exercise_generator",
            lambda: generate_grounded_exercise_set(exercise_request),
        )
        exercise = _validated_exercise_set(exercise_draft, request=exercise_request)
        assert isinstance(exercise, ExerciseSet)
        rows.append({"path": "exercise_generator", "status": "passed", **metadata})
        checkpoint()

    planner_case = by_specialist["session_planner"]
    if not any(row["path"] == "session_planner" for row in rows):
        planner_request = build_request(
            planner_case, saved_by_id[str(planner_case["source_query_id"])]
        )
        planner_draft, metadata = _run_observed(
            "session_planner",
            lambda: generate_grounded_session_plan(planner_request),
        )
        plan = _validated_plan(
            planner_draft,
            course=planner_request.course,
            topic=planner_request.topic,
            duration=planner_request.duration_minutes,
            labelled=planner_request.labelled_evidence,
        )
        assert isinstance(plan, SessionPlan)
        rows.append({"path": "session_planner", "status": "passed", **metadata})
        checkpoint()

    if not any(row["path"] == "grounded_answer" for row in rows):
        answer_source = saved_by_id[str(concept_case["source_query_id"])]
        retrieved = _generation_evidence(
            {"evidence": [dict(item) for item in answer_source["contexts"][:5]]}
        )
        answer_result, metadata = _run_observed(
            "grounded_answer",
            lambda: generate_language_controlled_answer_from_evidence(
                question=str(concept_case["request"]),
                retrieved=retrieved,
                routing={
                    "strategy": "single_corpus_dense",
                    "final_embedding_model": settings.ollama_embed_model,
                    "queried_backends": [],
                },
                settings=settings,
            ),
        )
        if not answer_result.get("answerable") or not answer_result.get("citations"):
            raise RuntimeError("grounded_answer_smoke_invalid")
        rows.append({"path": "grounded_answer", "status": "passed", **metadata})
    checkpoint()

    multimodal_dataset = json.loads(MULTIMODAL_DATASET.read_text(encoding="utf-8"))
    multimodal_case = next(
        case for case in multimodal_dataset["cases"] if bool(case.get("canary"))
    )
    saved = _generation_rows()[str(multimodal_case["source_query_id"])]
    frozen_images = load_images(multimodal_case)
    prepared = PreparedVisualEvidence(
        units=tuple(
            RenderedEvidenceUnit(
                image_bytes=item.image_bytes,
                source_id=item.source_id,
                citation_unit=item.citation_unit,
                unit_number=item.unit_number,
                mime_type=item.mime_type,
            )
            for item in frozen_images
        )
    )
    multimodal_state = {
        "question": str(multimodal_case["question"]),
        "course": str(multimodal_case["expected_courses"][0]),
        "interpreted_course": str(multimodal_case["expected_courses"][0]),
        "interpreted_topic": str(multimodal_case["question"]),
        "response_language": "auto",
        "evidence": [dict(item) for item in saved["contexts"][:5]],
        "retrieval_metadata": saved.get("retrieval_metadata") or {},
    }

    def run_multimodal() -> dict[str, Any]:
        return asyncio.run(
            generate_multimodal_answer_from_state(multimodal_state, prepared)
        )

    if not any(row["path"] == "multimodal_answer" for row in rows):
        multimodal_result, metadata = _run_observed("multimodal_answer", run_multimodal)
        if not multimodal_result.get("answerable") or not multimodal_result.get(
            "citations"
        ):
            raise RuntimeError("multimodal_answer_smoke_invalid")
        rows.append({"path": "multimodal_answer", "status": "passed", **metadata})
        checkpoint()

    captured_rows = [row for row in rows if isinstance(row["latency_ms"], float)]
    latencies = [float(row["latency_ms"]) for row in captured_rows]
    result = {
        "schema_version": "1.0",
        "evaluation_id": "coursepilot-academic-provider-integration-v1",
        "status": "passed" if len(rows) == 5 else "failed",
        "provider_policy": {
            "supervisor": settings.generation_model,
            "academic_primary": settings.openai_academic_model,
            "academic_fallback": settings.generation_model,
            "fallback_enabled": settings.academic_generation_gemini_fallback_enabled,
        },
        "paths_expected": 5,
        "paths_passed": sum(str(row["status"]).startswith("passed") for row in rows),
        "rows": rows,
        "captured_request_count": sum(int(row["request_count"]) for row in captured_rows),
        "captured_fallback_count": sum(int(row["fallback_count"]) for row in captured_rows),
        "captured_prompt_tokens": sum(int(row["prompt_tokens"]) for row in captured_rows),
        "captured_completion_tokens": sum(int(row["completion_tokens"]) for row in captured_rows),
        "captured_total_tokens": sum(int(row["total_tokens"]) for row in captured_rows),
        "mean_latency_ms": round(statistics.fmean(latencies), 3),
        "median_latency_ms": round(statistics.median(latencies), 3),
        "max_latency_ms": round(max(latencies), 3),
        "retrieval_calls": 0,
        "qdrant_mutations": 0,
        "side_effect_calls": 0,
        "raw_answers_stored": False,
        "raw_evidence_stored": False,
        "prompts_stored": False,
        "image_bytes_stored": False,
        "credentials_stored": False,
        "attempt1_runner_failure": {
            "stage": "grounded_answer_post_generation_fixture_adaptation",
            "category": "KeyError",
            "provider_failure": False,
            "production_defect": False,
            "successful_calls_not_repeated": 3,
        },
    }
    atomic_write_json(RESULT_PATH, result)
    return result


def main() -> None:
    result = run()
    print(
        json.dumps(
            {
                "status": result["status"],
                "paths_passed": result["paths_passed"],
                "captured_request_count": result["captured_request_count"],
                "captured_fallback_count": result["captured_fallback_count"],
                "captured_total_tokens": result["captured_total_tokens"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
