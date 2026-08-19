"""Offline integrity validator for CoursePilot Retrieval Final Holdout V1."""

from __future__ import annotations

import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.build_coursepilot_retrieval_final_holdout_v1 import (
    DATASET_PATH,
    FREEZE_PATH,
    HISTORICAL_BENCHMARK,
    VALIDATION_PATH,
    build_dataset,
    sha256_file,
    validate_dataset,
)


def validate_frozen_files() -> dict[str, object]:
    if not DATASET_PATH.is_file() or not FREEZE_PATH.is_file() or not VALIDATION_PATH.is_file():
        raise ValueError("one or more final-holdout artifacts are missing")
    dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    freeze = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    saved_validation = json.loads(VALIDATION_PATH.read_text(encoding="utf-8"))

    current = validate_dataset(dataset)
    if current["status"] != "pass":
        raise ValueError("saved dataset failed validation: " + "; ".join(current["errors"]))
    if dataset != build_dataset():
        raise ValueError("saved dataset is not identical to deterministic rebuild")
    dataset_sha = sha256_file(DATASET_PATH)
    if freeze.get("dataset_sha256") != dataset_sha:
        raise ValueError("freeze artifact does not match the dataset hash")
    if saved_validation.get("dataset", {}).get("sha256") != dataset_sha:
        raise ValueError("validation artifact does not match the dataset hash")
    expected_historical_sha = dataset["source_artifacts"]["historical_development_benchmark"]["sha256"]
    if sha256_file(HISTORICAL_BENCHMARK) != expected_historical_sha:
        raise ValueError("historical development benchmark changed after freeze")
    if freeze.get("retrieval_executions_before_freeze") != 0:
        raise ValueError("freeze artifact does not certify zero pre-freeze retrieval")
    if freeze.get("model_or_provider_calls_before_freeze") != 0:
        raise ValueError("freeze artifact does not certify zero pre-freeze provider calls")
    return {
        "status": "pass",
        "dataset_sha256": dataset_sha,
        "questions": len(dataset["questions"]),
        "counts": dataset["counts"],
        "source_hashes": current["source_hashes"],
        "deterministic_rebuild": True,
        "retrieval_or_model_calls": 0,
    }


def main() -> int:
    print(json.dumps(validate_frozen_files(), ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
