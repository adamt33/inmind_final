from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from evaluation.coursepilot_retrieval_final_holdout_v1 import (
    FinalHoldoutValidationError,
    build_blind_packet,
    canonical_unit_id,
    evidence_key,
    score_case,
    score_holdout,
    validate_labels,
    validate_population,
)
from evaluation.run_coursepilot_retrieval_final_holdout_v1 import (
    DATASET,
    DATASET_SHA256,
    FREEZE,
    FREEZE_SHA256,
    execute_retrieval,
    prepare_interrupted_resume,
    sha256_file,
)


def _case(query_id: str = "Q1") -> dict:
    return {
        "query_id": query_id,
        "question": "Explain alpha.",
        "primary_course": "Networks",
        "expected_courses": ["Networks"],
        "difficulty": "easy",
        "language": "english",
        "answerability": "answerable",
        "source_scope": "single_source",
        "cross_course": False,
        "visual_dependency": False,
        "required_facts": ["Alpha is the first concept."],
        "reference_answer": "Alpha is first.",
        "required_units": [
            {
                "document_id": "doc",
                "citation_unit": "page",
                "unit_number": 1,
            }
        ],
    }


def _evidence(number: int, text: str, course: str = "Networks") -> dict:
    return {
        "text": text,
        "course": course,
        "filename": "lecture.pdf",
        "document_id": "doc",
        "citation_unit": "page",
        "authoritative_unit_number": number,
        "page_number": number,
        "chunk_id": f"doc:p{number:04d}:c0001",
        "retrieval_score": 0.9 - number / 100,
    }


def _dataset() -> dict:
    case = _case()
    return {
        "questions": [case] * 60,
        "frozen_metric_policy": {"headline_precision_name": "AI-judged contextual Precision@5"},
    }


def test_frozen_hashes_still_match() -> None:
    assert sha256_file(DATASET) == DATASET_SHA256
    assert sha256_file(FREEZE) == FREEZE_SHA256


def test_real_population_has_exactly_60_unique_cases() -> None:
    dataset = json.loads(DATASET.read_text(encoding="utf-8"))
    assert len(validate_population(dataset)) == 60


def test_canonical_provenance_contract() -> None:
    assert canonical_unit_id(_evidence(7, "value")) == "doc:page:0007"
    with pytest.raises(FinalHoldoutValidationError):
        canonical_unit_id({"document_id": "doc", "citation_unit": "page"})


def test_blind_packet_hides_rank_score_route_and_configuration() -> None:
    case = _case()
    dataset = {
        "questions": [{**case, "query_id": f"Q{i}"} for i in range(60)],
        "frozen_metric_policy": {"headline_precision_name": "AI contextual"},
    }
    checkpoint = {
        "completed_cases": {
            f"Q{i}": {
                "status": "success",
                "routing": {"final_embedding_model": "hidden"},
                "evidence": [_evidence(j, f"candidate {j}") for j in range(1, 6)],
            }
            for i in range(60)
        }
    }
    packet = build_blind_packet(dataset, checkpoint)
    candidate_keys = {
        key
        for case in packet["cases"]
        for candidate in case["candidates"]
        for key in candidate
    }
    assert "retrieval_score" not in candidate_keys
    assert "rank" not in candidate_keys
    assert "routing" not in candidate_keys
    assert "final_embedding_model" not in candidate_keys
    assert packet["judge_blinding"]["candidate_order_randomized"] is True


def test_label_validation_rejects_missing_or_invalid_decisions() -> None:
    packet = {
        "cases": [
            {
                "query_id": "Q1",
                "required_facts": ["fact"],
                "candidates": [{"evidence_key": "key"}],
            }
        ]
    }
    with pytest.raises(FinalHoldoutValidationError):
        validate_labels(packet, {"cases": []})
    with pytest.raises(FinalHoldoutValidationError):
        validate_labels(
            packet,
            {
                "cases": [
                    {
                        "query_id": "Q1",
                        "decisions": [
                            {
                                "evidence_key": "key",
                                "relevant": False,
                                "supported_fact_indices": [0],
                                "reason": "unsupported contradiction",
                            }
                        ],
                    }
                ]
            },
        )


def test_scoring_uses_clean_contextual_precision_denominator_five() -> None:
    case = _case()
    cases = [{**case, "query_id": f"Q{i}"} for i in range(60)]
    checkpoint = {"completed_cases": {}}
    packet_cases = []
    label_cases = []
    for case in cases:
        qid = case["query_id"]
        evidence = [_evidence(index, f"candidate {index}") for index in range(1, 6)]
        checkpoint["completed_cases"][qid] = {
            "status": "success",
            "latency_ms": 10,
            "routing": {"final_embedding_model": "nomic-embed-text:latest"},
            "evidence": evidence,
        }
        packet_candidates = [
            {"evidence_key": evidence_key(qid, item)} for item in evidence
        ]
        packet_cases.append(
            {"query_id": qid, "required_facts": case["required_facts"], "candidates": packet_candidates}
        )
        label_cases.append(
            {
                "query_id": qid,
                "decisions": [
                    {
                        "evidence_key": candidate["evidence_key"],
                        "relevant": index < 2,
                        "supported_fact_indices": [0] if index == 0 else [],
                        "reason": "Direct support." if index < 2 else "Only shares the broad topic.",
                    }
                    for index, candidate in enumerate(packet_candidates)
                ],
            }
        )
    metrics = score_holdout(
        {"questions": cases},
        checkpoint,
        {"cases": packet_cases},
        {"cases": label_cases},
    )
    assert metrics["overall"]["ai_judged_contextual_precision_at_5"] == pytest.approx(0.4)
    assert metrics["overall"]["required_fact_recall_at_5"] == 1.0
    assert metrics["overall"]["complete_evidence_count"] == 60


def test_missing_slots_reduce_precision_and_fill_not_purity_or_citation_validity() -> None:
    case = _case()
    evidence = [_evidence(1, "Direct support.")]
    key = evidence_key(case["query_id"], evidence[0])
    row = score_case(
        case,
        {
            "status": "success",
            "latency_ms": 1,
            "routing": {"final_embedding_model": "test"},
            "evidence": evidence,
        },
        {
            key: {
                "relevant": True,
                "supported_fact_indices": [0],
                "reason": "Direct support.",
            }
        },
    )
    assert row["contextual_precision_at_5"] == pytest.approx(0.2)
    assert row["result_fill_rate_at_5"] == pytest.approx(0.2)
    assert row["course_purity_at_5"] == 1.0
    assert row["citation_validity_at_5"] == 1.0


def test_execute_retrieval_calls_each_case_once_and_resume_skips() -> None:
    calls = []

    async def fake_retrieve(**kwargs):
        calls.append(kwargs)
        return {
            "routing": {"latency_ms": 1.0},
            "evidence": [_evidence(index, f"candidate {index}") for index in range(1, 6)],
        }

    cases = [_case("Q1"), _case("Q2")]
    checkpoint = {"completed_cases": {}, "retrieval_attempt_count": 0}
    saves = []
    asyncio.run(
        execute_retrieval(
            cases=cases,
            checkpoint=checkpoint,
            retrieve=fake_retrieve,
            save=lambda value: saves.append(json.loads(json.dumps(value))),
        )
    )
    asyncio.run(
        execute_retrieval(
            cases=cases,
            checkpoint=checkpoint,
            retrieve=fake_retrieve,
            save=lambda value: saves.append(value),
        )
    )
    assert len(calls) == 2
    assert checkpoint["retrieval_attempt_count"] == 2
    assert all(row["status"] == "success" for row in checkpoint["completed_cases"].values())
    assert any(row["completed_cases"]["Q1"]["status"] == "pending_call_started" for row in saves)


def test_interrupted_call_gets_only_one_transparent_resume_retry() -> None:
    checkpoint = {
        "completed_cases": {
            "Q1": {"status": "success"},
            "Q2": {"status": "pending_call_started"},
        },
        "retrieval_attempt_count": 2,
    }
    assert prepare_interrupted_resume(checkpoint) == ["Q2"]
    assert "Q2" not in checkpoint["completed_cases"]
    assert checkpoint["technical_resume_retry_count"] == 1
    checkpoint["completed_cases"]["Q2"] = {"status": "pending_call_started"}
    assert prepare_interrupted_resume(checkpoint) == []
    assert checkpoint["completed_cases"]["Q2"]["status"] == "failed"


def test_runner_has_no_reranker_bm25_or_query_expansion() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "evaluation/run_coursepilot_retrieval_final_holdout_v1.py"
    ).read_text(encoding="utf-8")
    assert '"multi_query": False' in source
    assert '"reranker": None' in source
    assert '"bm25": False' in source
