"""Build and freeze the CoursePilot intent dataset without model calls."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.intent_classifier_dataset import (
    atomic_json,
    build_dataset,
    sha256_file,
    validate_dataset,
)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("evaluation/datasets/coursepilot_intent_classifier_v1.json"),
    )
    args = parser.parse_args()
    root = ROOT
    payload = build_dataset(root)
    atomic_json(args.output, payload)
    print(
        {
            **validate_dataset(payload, root=root),
            "sha256": sha256_file(args.output),
        }
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
