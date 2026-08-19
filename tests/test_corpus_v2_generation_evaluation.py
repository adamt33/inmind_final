from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from evaluation.run_corpus_v2_generation_evaluation import (
    EvaluationDependencies,
    GenerationCollectionError,
    SafeProductionConfig,
    TOP_K,
    atomic_write_jsonl,
    collect_one,
    load_jsonl,
    run_collection,
    sha256_file,
    summarize,
    verify_sha256,
)


CONFIG = SafeProductionConfig(
    corpus_version="v2",
    corpus_document_count=141,
    collection="coursepilot_corpus_v2_nomic",
    embedding_model="nomic-embed-text:latest",
    generation_model="fake-gemini",
    qdrant_path_label="test",
)
HASHES = {"dataset": "frozen"}


def _case(index: int, *, cross_course: bool = False) -> dict:
    return {
        "query_id": f"Q{index:02d}",
        "question": f"Question {index}",
        "expected_courses": ["A", "B"] if cross_course else ["A"],
        "cross_course": cross_course,
    }


def _source(rank: int = 1) -> dict:
    return {
        "score": 0.9,
        "text": f"Evidence {rank}",
        "course": "A",
        "source_course": "A",
        "filename": "lecture.pdf",
        "document_id": "doc",
        "file_type": "pdf",
        "page_number": rank,
        "citation_unit": "page",
        "unit_number": rank,
        "chunk_id": f"chunk-{rank}",
        "collection_name": "coursepilot_corpus_v2_nomic",
        "embedding_model": "nomic-embed-text:latest",
        "content_type": "native_text",
    }


def _dependencies(log: list[dict], *, fail_on: str | None = None) -> EvaluationDependencies:
    def retrieve(question: str, course: str | None, top_k: int, state: dict):
        log.append(
            {
                "stage": "retrieve",
                "question": question,
                "course": course,
                "top_k": top_k,
                "state_identity": id(state),
                "messages": list(state["messages"]),
            }
        )
        if fail_on == question:
            raise ConnectionError("safe fake failure")
        return [_source(i) for i in range(1, 6)], {
            "strategy": "dense_single_corpus",
            "first_stage_query_embedding_count": 1,
            "queried_backends": [],
            "final_embedding_model": "nomic-embed-text:latest",
        }

    def generate(question: str, retrieved: list[dict], routing: dict, state: dict):
        log.append(
            {
                "stage": "generate",
                "question": question,
                "context_count": len(retrieved),
                "state_identity": id(state),
            }
        )
        return {
            "answer": "Grounded answer",
            "answerable": True,
            "citations": [{"source_id": "S1", "document_id": "doc"}],
            "_language_control": {"repair_attempt_count": 0},
        }

    return EvaluationDependencies(retrieve=retrieve, generate=generate)


def _dataset() -> dict:
    return {"questions": [_case(i, cross_course=i > 55) for i in range(1, 61)]}


def test_fresh_state_scoped_global_k5_and_context_capture() -> None:
    log: list[dict] = []
    dependencies = _dependencies(log)
    scoped = collect_one(
        case=_case(1), dependencies=dependencies, config=CONFIG, input_hashes=HASHES
    )
    global_row = collect_one(
        case=_case(56, cross_course=True),
        dependencies=dependencies,
        config=CONFIG,
        input_hashes=HASHES,
    )

    retrieval_calls = [entry for entry in log if entry["stage"] == "retrieve"]
    assert retrieval_calls[0]["course"] == "A"
    assert retrieval_calls[1]["course"] is None
    assert all(entry["top_k"] == TOP_K for entry in retrieval_calls)
    assert retrieval_calls[0]["state_identity"] != retrieval_calls[1]["state_identity"]
    assert all(entry["messages"] == [] for entry in retrieval_calls)
    assert len(scoped["contexts"]) == 5
    assert scoped["contexts"][0]["text"] == "Evidence 1"
    assert scoped["context_set_fingerprint_sha256"]
    assert global_row["condition"] == "global"


def test_atomic_jsonl_resume_skips_existing_success_and_preserves_order(tmp_path: Path) -> None:
    log: list[dict] = []
    output = tmp_path / "rows.jsonl"
    summary = tmp_path / "summary.json"
    first = collect_one(
        case=_case(1), dependencies=_dependencies(log), config=CONFIG, input_hashes=HASHES
    )
    atomic_write_jsonl(output, [first])
    log.clear()

    rows = run_collection(
        dataset=_dataset(),
        dependencies=_dependencies(log),
        config=CONFIG,
        input_hashes=HASHES,
        jsonl_path=output,
        summary_path=summary,
    )

    assert len(rows) == 60
    assert len([entry for entry in log if entry["stage"] == "retrieve"]) == 59
    assert load_jsonl(output)[0]["query_id"] == "Q01"
    assert json.loads(summary.read_text(encoding="utf-8"))["rows_in_denominator"] == 60


def test_failed_row_is_saved_and_not_silently_retried(tmp_path: Path) -> None:
    log: list[dict] = []
    output = tmp_path / "rows.jsonl"
    summary = tmp_path / "summary.json"
    run_collection(
        dataset=_dataset(),
        dependencies=_dependencies(log, fail_on="Question 2"),
        config=CONFIG,
        input_hashes=HASHES,
        jsonl_path=output,
        summary_path=summary,
    )
    rows = load_jsonl(output)
    failed = next(row for row in rows if row["query_id"] == "Q02")
    assert failed["status"] == "failed"
    assert failed["failure_category"] == "retrieval_connection"
    assert failed["calls"]["generation_calls"] == 0
    assert len([entry for entry in log if entry["question"] == "Question 2"]) == 1

    log.clear()
    run_collection(
        dataset=_dataset(),
        dependencies=_dependencies(log),
        config=CONFIG,
        input_hashes=HASHES,
        jsonl_path=output,
        summary_path=summary,
    )
    assert log == []
    assert next(row for row in load_jsonl(output) if row["query_id"] == "Q02")[
        "status"
    ] == "failed"


def test_hash_mismatch_refusal(tmp_path: Path) -> None:
    path = tmp_path / "frozen.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(GenerationCollectionError, match="hash mismatch"):
        verify_sha256(path, "0" * 64)


def test_atomic_row_saving_survives_complete_lines(tmp_path: Path) -> None:
    output = tmp_path / "rows.jsonl"
    rows = [{"query_id": "A", "text": "مرحبا"}, {"query_id": "B", "text": "ok"}]
    atomic_write_jsonl(output, rows)
    assert load_jsonl(output) == rows


def test_summary_is_deterministic_and_counts_all_rows() -> None:
    rows = []
    log: list[dict] = []
    dependencies = _dependencies(log)
    for index in range(1, 4):
        rows.append(
            collect_one(
                case=_case(index),
                dependencies=dependencies,
                config=CONFIG,
                input_hashes=HASHES,
            )
        )
    first = summarize(rows, HASHES, CONFIG)
    second = summarize(json.loads(json.dumps(rows)), HASHES, CONFIG)
    assert first == second
    assert first["completed_rows"] == 3
    assert first["calls"]["generation"] == 3
    assert first["calls"]["query_embedding"] == 3
    assert first["fixed_condition"]["mongo_persistence"] is False


def test_runner_has_no_production_mongodb_dependency() -> None:
    source = (
        Path(__file__).resolve().parents[1]
        / "evaluation/run_corpus_v2_generation_evaluation.py"
    ).read_text(encoding="utf-8")
    assert "from app.mongodb" not in source
    assert "build_coursepilot_agent_graph" not in source
