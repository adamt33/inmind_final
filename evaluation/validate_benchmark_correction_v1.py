"""Validate Benchmark Correction V1 without retrieval or external services."""

from __future__ import annotations

import json

from evaluation.build_benchmark_correction_v1 import (
    CORRECTED_DATASET,
    CORRECTION_LOG,
    MANIFEST,
    METRICS,
    VALIDATION,
    build,
)
from evaluation.build_benchmark_quality_audit_v1 import ROOT, sha256_file


OUTPUTS = (CORRECTED_DATASET, CORRECTION_LOG, METRICS, VALIDATION, MANIFEST)


def validate() -> dict[str, object]:
    build()
    first = {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in OUTPUTS}
    result = build()
    second = {path.relative_to(ROOT).as_posix(): sha256_file(path) for path in OUTPUTS}
    if first != second:
        raise RuntimeError("Benchmark Correction V1 output is not deterministic")
    validation = result["validation"]
    if validation["status"] != "pass":
        raise RuntimeError("Benchmark Correction V1 validation did not pass")
    return {
        "status": "pass",
        "case_count": validation["case_count"],
        "independent_review_case_count": validation["independent_review_case_count"],
        "multi_evidence_case_count": validation["multi_evidence_case_count"],
        "source_units_resolved": validation["all_source_documents_and_units_resolve"],
        "original_frozen_files_unchanged": validation["original_frozen_files_unchanged"],
        "deterministic_repeated_output": True,
        "output_sha256": second,
    }


def main() -> int:
    print(json.dumps(validate(), indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
