from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation.run_mandatory_retrieval_metrics import (
    MandatoryRetrievalMetricsError,
    _canonical_bytes,
    _paired_counts,
    atomic_write_json,
    citations_equivalent,
    reciprocal_rank,
    score_ranking,
    sha256_file,
    verify_sha256,
)


def _unit(document: str, kind: str, number: int, course: str = "Course") -> dict:
    return {
        "document_id": document,
        "citation_unit": kind,
        "unit_number": number,
        "course": course,
    }


def _row(query_id: str, p3: float, p5: float, rr: float = 0.0) -> dict:
    return {
        "query_id": query_id,
        "at_3": {"precision": p3, "recall": p3, "f1": p3},
        "at_5": {"precision": p5, "recall": p5, "f1": p5},
        "reciprocal_rank_at_10": rr,
    }


def test_precision_recall_f1_mrr_and_cutoff_arithmetic() -> None:
    required = [_unit("a", "page", 1), _unit("b", "page", 2)]
    retrieved = [
        _unit("a", "page", 1),
        _unit("x", "page", 1),
        _unit("y", "page", 1),
        _unit("b", "page", 2),
        _unit("z", "page", 1),
    ]

    at_three = score_ranking(
        required_units=required,
        retrieved=retrieved,
        verified_normalized_ppt_ids=set(),
        cutoff=3,
    )
    at_five = score_ranking(
        required_units=required,
        retrieved=retrieved,
        verified_normalized_ppt_ids=set(),
        cutoff=5,
    )

    assert at_three["precision"] == pytest.approx(1 / 3)
    assert at_three["recall"] == pytest.approx(1 / 2)
    assert at_three["f1"] == pytest.approx(0.4)
    assert at_five["precision"] == pytest.approx(2 / 5)
    assert at_five["recall"] == 1.0
    assert at_five["complete_evidence_success"] is True
    assert reciprocal_rank(required, retrieved, set()) == 1.0


def test_multi_document_recall_is_unique_and_duplicates_do_not_gain_credit() -> None:
    required = [_unit("a", "page", 1), _unit("b", "page", 1)]
    duplicated = [_unit("a", "page", 1), _unit("a", "page", 1), _unit("x", "page", 1)]
    scored = score_ranking(
        required_units=required,
        retrieved=duplicated,
        verified_normalized_ppt_ids=set(),
        cutoff=3,
    )
    assert scored["retrieved_relevant_unique_count"] == 1
    assert scored["duplicate_relevant_result_count"] == 1
    assert scored["recall"] == 0.5
    assert scored["precision"] == pytest.approx(1 / 3)


def test_only_verified_normalized_ppt_page_to_slide_is_equivalent() -> None:
    page = _unit("legacy", "page", 7)
    slide = _unit("legacy", "slide", 7)
    assert citations_equivalent(page, slide, {"legacy"}) is True
    assert citations_equivalent(page, slide, set()) is False
    assert citations_equivalent(page, _unit("legacy", "slide", 8), {"legacy"}) is False
    assert citations_equivalent(page, _unit("other", "slide", 7), {"legacy"}) is False


def test_zero_relevant_evidence_is_safe() -> None:
    scored = score_ranking(
        required_units=[],
        retrieved=[_unit("x", "page", 1)],
        verified_normalized_ppt_ids=set(),
        cutoff=3,
    )
    assert scored["precision"] == 0.0
    assert scored["recall"] == 0.0
    assert scored["f1"] == 0.0
    assert reciprocal_rank([], [], set()) == 0.0


def test_cross_course_is_excluded_from_scoped_paired_counts_by_population() -> None:
    global_rows = [_row("single", 0.0, 0.0), _row("cross", 0.0, 0.0)]
    scoped_rows = [_row("single", 1.0, 1.0)]
    applicable_global = [row for row in global_rows if row["query_id"] != "cross"]
    outcome = _paired_counts(applicable_global, scoped_rows, "at_5.f1")
    assert outcome == {
        "course_filtered_wins": 1,
        "ties": 0,
        "course_filtered_losses": 0,
    }


def test_paired_comparison_counts_wins_ties_and_losses() -> None:
    global_rows = [_row("a", 0.0, 0.0), _row("b", 0.5, 0.5), _row("c", 1.0, 1.0)]
    scoped_rows = [_row("a", 1.0, 1.0), _row("b", 0.5, 0.5), _row("c", 0.0, 0.0)]
    assert _paired_counts(global_rows, scoped_rows, "at_3.precision") == {
        "course_filtered_wins": 1,
        "ties": 1,
        "course_filtered_losses": 1,
    }


def test_input_hash_enforcement(tmp_path: Path) -> None:
    path = tmp_path / "input.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(MandatoryRetrievalMetricsError, match="hash mismatch"):
        verify_sha256(path, "0" * 64)


def test_canonical_output_is_deterministic() -> None:
    first = {"z": [2, 1], "a": {"b": 1}}
    second = json.loads(json.dumps(first))
    assert _canonical_bytes(first) == _canonical_bytes(second)


def test_repeated_atomic_output_is_byte_identical(tmp_path: Path) -> None:
    output = tmp_path / "result.json"
    value = {"z": [2, 1], "a": {"b": 1}}
    atomic_write_json(output, value)
    first_hash = sha256_file(output)
    atomic_write_json(output, value)
    assert sha256_file(output) == first_hash
