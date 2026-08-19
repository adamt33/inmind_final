from __future__ import annotations

import json
from pathlib import Path

import pytest

from evaluation import build_benchmark_correction_v1 as correction
from evaluation.build_benchmark_quality_audit_v1 import EXPECTED_HASHES, sha256_file


@pytest.fixture(scope="module")
def built() -> dict[str, object]:
    return correction.build()


def test_completed_independent_review_is_exact_and_fully_decided() -> None:
    rows = correction._load_completed_labels()
    assert len(rows) == 15
    assert {row["case_id"] for row in rows} == set(correction.MANUAL_CASE_IDS)
    for row in rows:
        assert {
            row["question_valid"],
            row["reference_answer_correct"],
            row["required_facts_complete"],
            row["gold_evidence_complete"],
        } <= {"yes", "no"}


def test_corrected_benchmark_has_controlled_metadata_and_database_fix(
    built: dict[str, object],
) -> None:
    questions = built["corrected_dataset"]["questions"]  # type: ignore[index]
    assert len(questions) == 60
    assert len({case["query_id"] for case in questions}) == 60
    assert {case["language"] for case in questions} <= {"english", "arabic"}
    assert {case["answerability"] for case in questions} == {"answerable"}
    assert {case["source_scope"] for case in questions} <= correction.CONTROLLED_SCOPE
    database = next(case for case in questions if case["query_id"] == "CV2-F-DB-M01")
    assert database["concise_reference_answer"] == correction.DB_M01_REFERENCE


def test_electronics_case_is_visual_only_for_text_metrics(
    built: dict[str, object],
) -> None:
    questions = built["corrected_dataset"]["questions"]  # type: ignore[index]
    case = next(value for value in questions if value["query_id"] == "CV2-F-EL-01")
    assert case["text_only_evaluation"]["eligible"] is False
    assert case["multimodal_evaluation"]["eligible"] is True
    annotation = case["visual_evidence_annotations"][0]
    assert annotation["unit_number"] == 4
    assert len(annotation["supports"]) == 2


def test_all_sixteen_multi_evidence_cases_map_every_fact_to_known_units(
    built: dict[str, object],
) -> None:
    questions = built["corrected_dataset"]["questions"]  # type: ignore[index]
    multi = [case for case in questions if len(case["required_units"]) > 1]
    assert len(multi) == 16
    for case in multi:
        facts = case["reference_factual_claims"]
        mappings = case["fact_to_evidence_mappings"]
        assert [mapping["required_fact"] for mapping in mappings] == facts
        assert all(len(mapping["evidence_units"]) == 1 for mapping in mappings)
        assert {
            mapping["evidence_units"][0]["document_id"] for mapping in mappings
        } == {unit["document_id"] for unit in case["required_units"]}


def test_metrics_reconcile_and_exclude_only_visual_text_insufficient_case(
    built: dict[str, object],
) -> None:
    metrics = built["metrics"]  # type: ignore[index]
    assert metrics["population"] == {
        "historical_case_count": 60,
        "corrected_text_only_case_count": 59,
        "text_only_excluded_case_ids": ["CV2-F-EL-01"],
    }
    assert metrics["original_strict_metrics"]["overall"]["query_count"] == 60
    audited = metrics["audited_required_only_and_useful_context_metrics"]["overall"]
    assert audited["query_count"] == 59
    assert 0 <= audited["precision_at_5"] <= 1
    assert 0 <= audited["useful_context_rate_at_5"] <= 1


def test_repeated_build_is_byte_deterministic_and_frozen_inputs_are_unchanged(
    built: dict[str, object],
) -> None:
    output_paths = (
        correction.CORRECTED_DATASET,
        correction.CORRECTION_LOG,
        correction.METRICS,
        correction.VALIDATION,
        correction.MANIFEST,
    )
    first = {path: sha256_file(path) for path in output_paths}
    correction.build()
    second = {path: sha256_file(path) for path in output_paths}
    assert first == second
    for path, expected in EXPECTED_HASHES.items():
        assert sha256_file(path) == expected
