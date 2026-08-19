from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation import rescore_development_precision_v2 as scorer


def test_saved_development_rankings_have_one_useful_evidence_precision() -> None:
    labels, metrics = scorer.build_artifacts()

    assert metrics["metric_name"] == "Precision@5"
    assert metrics["overall"] == {
        "questions": 59,
        "precision_at_5": pytest.approx(152 / 295),
        "useful_result_count": 152,
        "evaluated_positions": 295,
        "returned_result_count": 285,
        "result_fill_rate_at_5": pytest.approx(285 / 295),
    }
    assert labels["population"]["excluded_case"] == "CV2-F-EL-01"
    assert metrics["retrieval_rerun"] is False
    assert metrics["external_calls"] == 0


def test_three_previously_unreviewed_units_have_explicit_decisions() -> None:
    labels, metrics = scorer.build_artifacts()
    case = next(row for row in labels["cases"] if row["query_id"] == "CV2-F-CP-02")
    completed = [
        item
        for item in case["decisions"]
        if item["label_basis"]
        == "manual_completion_of_three_units_missing_from_source_audit"
    ]

    assert len(completed) == 3
    assert sum(item["relevant"] for item in completed) == 2
    assert metrics["audit_completion"]["returned_top_five_units"] == 285
    assert metrics["audit_completion"]["already_source_audited_units"] == 282


def test_artifact_construction_is_deterministic() -> None:
    first = scorer.build_artifacts()
    second = scorer.build_artifacts()

    assert json.dumps(first, ensure_ascii=False, sort_keys=True) == json.dumps(
        second, ensure_ascii=False, sort_keys=True
    )


def test_frozen_hash_mismatch_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    real_sha256_file = scorer.sha256_file

    def changed_hash(path: Path) -> str:
        if path == scorer.DATASET:
            return "0" * 64
        return real_sha256_file(path)

    monkeypatch.setattr(scorer, "sha256_file", changed_hash)

    with pytest.raises(scorer.DevelopmentPrecisionError, match="hash mismatch"):
        scorer.verify_inputs()
