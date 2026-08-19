from __future__ import annotations

import json
from collections import Counter

from evaluation.build_coursepilot_retrieval_final_holdout_v1 import (
    DATASET_PATH,
    EXPECTED_COURSES,
    build_dataset,
    sha256_file,
    validate_dataset,
)
from evaluation.validate_coursepilot_retrieval_final_holdout_v1 import (
    validate_frozen_files,
)


def test_final_holdout_has_frozen_distribution_and_unique_cases() -> None:
    dataset = build_dataset()
    questions = dataset["questions"]

    assert len(questions) == 60
    assert len({item["query_id"] for item in questions}) == 60
    assert Counter(item["source_scope"] for item in questions) == {
        "single_source": 44,
        "within_course_multi_document": 11,
        "cross_course": 5,
    }
    assert Counter(item["difficulty"] for item in questions) == {
        "easy": 15,
        "medium": 25,
        "hard": 20,
    }
    assert sum(item["visual_dependency"] for item in questions) == 12
    assert {item["primary_course"] for item in questions} == set(EXPECTED_COURSES)


def test_every_required_fact_has_resolved_authoritative_evidence() -> None:
    dataset = build_dataset()

    for item in dataset["questions"]:
        assert item["answerability"] == "answerable"
        assert item["required_facts"]
        assert item["reference_answer"].strip()
        assert len(item["required_facts"]) == len(item["fact_to_evidence_mappings"])
        for fact, mapping in zip(
            item["required_facts"], item["fact_to_evidence_mappings"], strict=True
        ):
            assert mapping["required_fact"] == fact
            assert mapping["evidence_units"]
            for unit in mapping["evidence_units"]:
                assert unit["document_id"].startswith("cp2-")
                assert unit["unit_number"] >= 1
                assert len(unit["canonical_sha256"]) == 64
                assert len(unit["source_sha256"]) == 64


def test_scopes_have_correct_document_and_course_structure() -> None:
    for item in build_dataset()["questions"]:
        document_ids = {unit["document_id"] for unit in item["required_units"]}
        courses = {unit["course"] for unit in item["required_units"]}
        if item["source_scope"] == "single_source":
            assert len(document_ids) == 1
            assert len(courses) == 1
        elif item["source_scope"] == "within_course_multi_document":
            assert len(document_ids) >= 2
            assert len(courses) == 1
        else:
            assert item["source_scope"] == "cross_course"
            assert len(courses) >= 2


def test_metric_policy_freezes_one_contextual_precision_definition() -> None:
    policy = build_dataset()["frozen_metric_policy"]

    assert policy["headline_precision_name"] == "AI-judged contextual Precision@5"
    assert "five positions per query" in policy["precision_denominator"]
    assert "directly supports at least one required fact" in policy["binary_relevance_rule"]
    assert "Merely sharing the topic is insufficient" in policy["binary_relevance_rule"]
    assert "first occurrence" in policy["duplicate_rule"]
    assert "configuration identity" in policy["blind_judging_rule"]


def test_frozen_files_match_deterministic_rebuild_and_hash() -> None:
    saved = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    current = build_dataset()

    assert saved == current
    assert validate_dataset(saved)["status"] == "pass"
    result = validate_frozen_files()
    assert result["status"] == "pass"
    assert result["dataset_sha256"] == sha256_file(DATASET_PATH)
    assert result["retrieval_or_model_calls"] == 0
