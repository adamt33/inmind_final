from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
AUDIT_PATH = ROOT / "evaluation" / "results" / "mandatory_evaluation_audit.json"
PLAN_PATH = ROOT / "docs" / "evaluation_execution_plan.md"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_mandatory_audit_is_valid_and_frozen_inputs_still_match() -> None:
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))

    assert audit["mode"] == "offline_read_only"
    assert len(audit["mandatory_requirement_matrix"]) == 12
    assert audit["corpus_v2_dataset_audit"]["question_count"] == 60
    assert audit["corpus_v2_dataset_audit"]["reference_answer"]["complete_rows"] == 60
    assert audit["corpus_v2_dataset_audit"]["fact_checklist"]["complete_rows"] == 60
    assert audit["retrieval_reuse"]["stored_depth"] == 10
    assert audit["generation_coverage"]["actual_coursepilot_answers_available"] == 0

    for relative_path, expected_hash in audit[
        "frozen_artifact_hashes_verified_during_audit"
    ].items():
        assert _sha256(ROOT / relative_path) == expected_hash


def test_execution_plan_contains_required_methodology() -> None:
    plan = PLAN_PATH.read_text(encoding="utf-8")

    for required_text in (
        "Precision@K",
        "Recall@K",
        "MRR@10",
        "K=3 vs K=5",
        "Global vs course-filtered",
        "Faithfulness",
        "Correctness",
        "Relevance",
        "quadratic-weighted Cohen's kappa",
        "tool-name accuracy",
        "important-argument accuracy",
        "invented-tool rate",
        "in-order trajectory",
        "Prompt failure",
        "Design failure",
        "Model failure",
    ):
        assert required_text in plan
