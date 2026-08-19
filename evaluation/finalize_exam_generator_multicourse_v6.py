"""Finalize V6 with the frozen generic policy and independent review."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.finalize_exam_generator_multicourse_v1 import finalize
from evaluation.run_exam_generator_multicourse_v6 import POLICY_SHA256


GENERATION = Path("evaluation/results/exam_generator_multicourse_v6_generation.json")
REVIEW = Path("evaluation/results/exam_generator_multicourse_v6_academic_review.json")
FINAL = Path("evaluation/results/exam_generator_multicourse_v6_final.json")


def main() -> int:
    result = finalize(
        generation_path=GENERATION,
        review_path=REVIEW,
        output_path=FINAL,
        policy_sha256=POLICY_SHA256,
    )
    print(
        json.dumps(
            {
                "passed": result["passed"],
                "metrics": result["metrics"],
                "gate": result["gate"],
            },
            indent=2,
        )
    )
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
