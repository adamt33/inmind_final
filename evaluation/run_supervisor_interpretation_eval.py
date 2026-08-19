"""Validate frozen paraphrase expectations against the supervisor wire contract.

This runner intentionally injects the frozen expected structured decisions. It
measures schema, normalization, and route/intent validation coverage; it does
not measure Gemini natural-language accuracy and makes no model calls.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.agents.graph import parse_supervisor_response

DEFAULT_DATASET = Path(
    "evaluation/datasets/supervisor_interpretation_paraphrases.json"
)
DEFAULT_OUTPUT = Path(
    "evaluation/results/supervisor_interpretation_paraphrase_eval.json"
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _provider_payload(expected: dict[str, Any]) -> dict[str, Any]:
    completion_modes = {
        "academic_answer": "grounded_answer",
        "concept_explanation": "concept_explanation",
        "exercise_generation": "exercise_generation",
        "session_planning": "session_plan",
        "tutor_discovery": "tutor_options",
        "scheduling": "scheduling",
        "clarify": "grounded_answer",
    }
    payload = {
        **expected,
        "completion_mode": completion_modes[expected["intent"]],
        "scheduling_intent": None,
    }
    return payload


def _failure_category(expected: dict[str, Any], actual: dict[str, Any]) -> str:
    if expected.get("route") != actual.get("route"):
        return "route_mismatch"
    if expected.get("intent") != actual.get("intent"):
        return "intent_mismatch"
    return "entity_mismatch"


def run_evaluation(dataset_path: Path, output_path: Path) -> dict[str, Any]:
    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    cases = dataset.get("cases")
    if not isinstance(cases, list) or not 30 <= len(cases) <= 40:
        raise ValueError("Expected a frozen set of 30 to 40 paraphrase cases")

    results: list[dict[str, Any]] = []
    for item in cases:
        expected = dict(item["expected"])
        payload = _provider_payload(expected)
        response = type(
            "InjectedSupervisorResponse",
            (),
            {"text": json.dumps(payload), "parsed": None},
        )()
        try:
            parsed = parse_supervisor_response(response)
            actual = {key: parsed.get(key) for key in expected}
            passed = actual == expected
            failure = None if passed else _failure_category(expected, actual)
        except Exception as error:
            actual = None
            passed = False
            failure = f"validation_error:{type(error).__name__}"
        results.append(
            {
                "case_id": item["case_id"],
                "category": item["category"],
                "question": item["question"],
                "expected": expected,
                "actual": actual,
                "passed": passed,
                "failure_category": failure,
            }
        )

    by_category: dict[str, dict[str, int]] = {}
    totals = Counter(item["category"] for item in results)
    passes = Counter(item["category"] for item in results if item["passed"])
    for category in sorted(totals):
        by_category[category] = {
            "passed": passes[category],
            "total": totals[category],
        }
    artifact = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_path": dataset_path.as_posix(),
        "dataset_sha256": _sha256(dataset_path),
        "method": (
            "Deterministic injected-output validation of the supervisor schema, "
            "normalization, and route/intent contract. This is not real-model "
            "natural-language accuracy."
        ),
        "external_model_calls": 0,
        "summary": {
            "passed": sum(1 for item in results if item["passed"]),
            "total": len(results),
            "by_category": by_category,
        },
        "results": results,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    result = run_evaluation(args.dataset, args.output)
    print(json.dumps(result["summary"], indent=2))


if __name__ == "__main__":
    main()
