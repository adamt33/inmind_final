"""Offline calibration for the frozen generic V6 Exam Generator policy."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.exam_similarity import PrivateQuestionInventory, compare_within_exam
from app.exam_validation import _answer_solution_agreement
from evaluation.exam_provider_comparison import atomic_write_json


POLICY = Path(
    "evaluation/datasets/exam_generator_multicourse_validation_policy_v6.json"
)
SAVED_OUTPUTS = Path(
    "evaluation/results/exam_generator_v5_1_acceptance_generation.json"
)
OUTPUT = Path("evaluation/results/exam_generator_v6_offline_calibration.json")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def calibrate(
    *,
    policy_path: Path = POLICY,
    saved_outputs_path: Path = SAVED_OUTPUTS,
    output_path: Path | None = OUTPUT,
) -> dict[str, Any]:
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    saved = json.loads(saved_outputs_path.read_text(encoding="utf-8"))
    normalized = [
        row["normalized_question"]
        for row in saved.get("rows", [])
        if isinstance(row.get("normalized_question"), dict)
    ]
    saved_content_is_substantive = bool(normalized) and all(
        all(
            part.get("prompt", "").strip()
            for part in item["question"].get("parts", [])
        )
        for item in normalized
    )

    checks = {
        "saved_normalized_outputs_loaded": len(normalized) == 5,
        "saved_outputs_are_substantive": saved_content_is_substantive,
        "equivalent_symbolic_answer_supported": _answer_solution_agreement(
            "$x=\\frac{1}{2}$", "The complete derivation gives $x=0.5$."
        )
        == "supported",
        "equivalent_units_supported": _answer_solution_agreement(
            "$f=1\\text{ kHz}$", "The complete solution gives $f=1000\\text{ Hz}$."
        )
        == "supported",
        "concise_conclusion_supported_by_complete_solution": (
            _answer_solution_agreement(
                "The stable option is selected.",
                "The cited definition applies. The stable option is selected.",
                allow_prose_equivalence=True,
            )
            == "supported"
        ),
        "uncertain_wording_defers_to_review": _answer_solution_agreement(
            "The behavior is appropriately bounded.",
            "The derivation establishes the requested result.",
            allow_prose_equivalence=True,
        )
        == "uncertain",
        "contradictory_value_rejected": _answer_solution_agreement(
            "$x=4$", "The derivation gives $x=5$."
        )
        == "contradicted",
        "whitespace_rejected_safely": not PrivateQuestionInventory().compare(
            "   "
        ).accepted,
        "shared_formula_not_duplicate": 1
        not in compare_within_exam(
            [
                "Derive $Y=XH$ for the first system.",
                "Interpret $Y=XH$ for a second system.",
            ],
            required_outputs=["one derivation", "one interpretation"],
        ),
        "same_task_structure_is_duplicate": 1
        in compare_within_exam(
            [
                "Calculate the requested value for the first supplied case.",
                "Calculate the requested value for the second supplied case.",
            ],
            required_outputs=["one numeric value", "one numeric value"],
        ),
        "topic_specific_policy_disabled": policy.get("topic_specific_rules")
        is False,
    }
    result = {
        "schema_version": "exam-generator-v6-offline-calibration",
        "policy_sha256": _sha256(policy_path),
        "saved_fixture_sha256": _sha256(saved_outputs_path),
        "saved_normalized_fixture_count": len(normalized),
        "checks": checks,
        "passed": all(checks.values()),
        "external_calls": 0,
    }
    if output_path is not None:
        atomic_write_json(output_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, default=POLICY)
    parser.add_argument("--saved-outputs", type=Path, default=SAVED_OUTPUTS)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    result = calibrate(
        policy_path=args.policy,
        saved_outputs_path=args.saved_outputs,
        output_path=args.output,
    )
    print(json.dumps({"passed": result["passed"], "checks": result["checks"]}, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
