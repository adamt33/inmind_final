"""Deterministic tests for persistent student mastery evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from app.chat_api import create_chat_app
from app.mastery import (
    MasteryEvidenceEvent,
    MasteryPersistenceError,
    MasteryStore,
)
from app.oral_exam import (
    GeneratedQuestion,
    GradingResult,
    OralExamService,
    RubricScores,
)


class FakeGraph:
    checkpointer = None

    async def ainvoke(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]:
        del config
        return {
            **state,
            "answer": "Normal chat remains unchanged.",
            "citations": [],
            "activity": [],
            "status": "completed",
        }


class FakeRetriever:
    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "evidence": [
                {
                    "text": "Pooling summarizes local regions and reduces dimensions.",
                    "course": kwargs["course"],
                    "document_id": "doc-cnn",
                    "filename": "CNN.pdf",
                    "citation_unit": "page",
                    "authoritative_unit_number": 19,
                    "page_number": 19,
                }
            ]
        }


class FakeMasteryExamModel:
    async def generate_question(self, **kwargs: Any) -> GeneratedQuestion:
        focus = str(kwargs["focus"])
        number = len(kwargs["previous_questions"]) + 1
        return GeneratedQuestion(
            question_text=f"Question {number}: explain {focus}?",
            concept=focus,
            key_concepts=[focus],
            source_ids=["S1"],
        )

    async def grade_answer(self, **kwargs: Any) -> GradingResult:
        answer = str(kwargs["confirmed_answer"]).casefold()
        weak = "weak" in answer or "failed" in answer
        if weak:
            return GradingResult(
                scores=RubricScores(
                    factual_accuracy=0,
                    completeness=0,
                    conceptual_understanding=0,
                ),
                correct_points=[],
                missing_or_wrong=["Spatial reduction was not demonstrated."],
                improvement_suggestion="Review pooling spatial dimensions.",
                concepts_demonstrated=[],
                weak_concepts=["pooling spatial dimensions"],
                misconception_detected=True,
                misconceptions=["Pooling increases spatial dimensions."],
                needs_followup=True,
                used_source_ids=["S1"],
            )
        return GradingResult(
            scores=RubricScores(
                factual_accuracy=4,
                completeness=3,
                conceptual_understanding=3,
            ),
            correct_points=["Correctly explained spatial reduction."],
            missing_or_wrong=[],
            improvement_suggestion="Continue using precise terminology.",
            concepts_demonstrated=["pooling spatial dimensions"],
            weak_concepts=[],
            misconception_detected=False,
            misconceptions=[],
            needs_followup=False,
            used_source_ids=["S1"],
        )


class InvalidGradeModel(FakeMasteryExamModel):
    async def grade_answer(self, **kwargs: Any) -> dict[str, Any]:
        del kwargs
        return {
            "scores": {
                "factual_accuracy": 8,
                "completeness": 3,
                "conceptual_understanding": 3,
            },
            "correct_points": [],
            "missing_or_wrong": [],
            "improvement_suggestion": "Invalid grade.",
            "concepts_demonstrated": [],
            "weak_concepts": [],
            "misconception_detected": False,
            "misconceptions": [],
            "needs_followup": False,
            "used_source_ids": ["S1"],
        }


class FailingMasteryStore(MasteryStore):
    def record_event(self, event: MasteryEvidenceEvent) -> bool:
        del event
        raise MasteryPersistenceError("simulated local storage failure")


def _client(
    database: Path,
    *,
    model: Any | None = None,
    store: MasteryStore | None = None,
) -> tuple[TestClient, OralExamService, MasteryStore]:
    selected_store = store or MasteryStore(database)
    service = OralExamService(
        retriever=FakeRetriever(),
        model=model or FakeMasteryExamModel(),
        mastery_store=selected_store,
    )
    app = create_chat_app(
        graph=FakeGraph(),
        oral_exam_service=service,
    )
    return TestClient(app), service, selected_store


def _start(
    client: TestClient,
    *,
    student_id: str = "student-001",
    count: int = 2,
) -> dict[str, Any]:
    response = client.post(
        "/oral-exams",
        json={
            "student_id": student_id,
            "course": "Deep Learning",
            "topic": "pooling",
            "question_count": count,
        },
    )
    assert response.status_code == 201
    return response.json()


def _answer(
    client: TestClient,
    *,
    exam_id: str,
    question_number: int,
    answer: str,
) -> Any:
    return client.post(
        f"/oral-exams/{exam_id}/answers",
        json={
            "question_number": question_number,
            "answer_text": answer,
            "confirmed": True,
        },
    )


def _event(
    *,
    student_id: str,
    exam_id: str,
    question_number: int,
    score: int,
) -> MasteryEvidenceEvent:
    return MasteryEvidenceEvent(
        student_id=student_id,
        exam_id=exam_id,
        question_number=question_number,
        course="Deep Learning",
        concept="pooling",
        score=score,
        maximum_score=10,
        factual_accuracy=4 if score == 10 else 0,
        completeness=3 if score == 10 else 0,
        conceptual_understanding=3 if score == 10 else 0,
        demonstrated_concepts=["pooling"] if score == 10 else [],
        weak_concepts=["pooling"] if score == 0 else [],
        misconceptions=(
            ["Pooling increases dimensions."] if score == 0 else []
        ),
        assessed_at=f"2026-08-08T10:00:0{question_number}+00:00",
    )


def test_confirmed_grade_creates_one_auditable_mastery_event(tmp_path: Path) -> None:
    client, _, store = _client(tmp_path / "mastery.sqlite3")
    started = _start(client, count=1)

    response = _answer(
        client,
        exam_id=started["exam_id"],
        question_number=1,
        answer="strong correct answer",
    )
    events = store.list_events("student-001")

    assert response.status_code == 200
    assert len(events) == 1
    event = events[0]
    assert event.exam_id == started["exam_id"]
    assert event.score == 10
    assert event.factual_accuracy == 4
    assert event.demonstrated_concepts == ["pooling spatial dimensions"]
    assert event.citations[0].document_id == "doc-cnn"
    assert "answer" not in event.model_dump()


def test_unconfirmed_and_failed_grades_create_no_mastery_event(tmp_path: Path) -> None:
    client, _, store = _client(tmp_path / "unconfirmed.sqlite3")
    started = _start(client, count=1)
    unconfirmed = client.post(
        f"/oral-exams/{started['exam_id']}/answers",
        json={
            "question_number": 1,
            "answer_text": "provisional",
            "confirmed": False,
        },
    )
    assert unconfirmed.status_code == 422
    assert store.list_events("student-001") == []

    failed_client, failed_service, failed_store = _client(
        tmp_path / "failed-grade.sqlite3",
        model=InvalidGradeModel(),
    )
    failed_exam = _start(failed_client, count=1)
    failed = _answer(
        failed_client,
        exam_id=failed_exam["exam_id"],
        question_number=1,
        answer="confirmed but invalid grade",
    )
    assert failed.status_code == 503
    assert failed_store.list_events("student-001") == []
    assert failed_service._exams[failed_exam["exam_id"]].questions[0].grading is None


def test_identical_answer_retry_is_idempotent_and_never_grades_next_question(
    tmp_path: Path,
) -> None:
    client, service, store = _client(tmp_path / "retry.sqlite3")
    started = _start(client, count=2)
    payload = {
        "exam_id": started["exam_id"],
        "question_number": 1,
        "answer": "strong correct answer",
    }

    first = _answer(client, **payload)
    second = _answer(client, **payload)

    assert first.status_code == 200
    assert second.status_code == 200
    assert len(store.list_events("student-001")) == 1
    state = service._exams[started["exam_id"]]
    assert state.questions[0].grading is not None
    assert state.questions[1].grading is None


def test_beta_evidence_scores_strong_and_weak_performance_conservatively(
    tmp_path: Path,
) -> None:
    store = MasteryStore(tmp_path / "scores.sqlite3")
    store.record_event(
        _event(student_id="strong", exam_id="exam-a", question_number=1, score=10)
    )
    first = store.get_student_mastery("strong").concepts[0]
    assert first.status == "INSUFFICIENT_EVIDENCE"
    assert first.mastery_estimate == 0.6667
    store.record_event(
        _event(student_id="strong", exam_id="exam-b", question_number=1, score=10)
    )
    strong = store.get_student_mastery("strong").concepts[0]
    assert strong.status == "MASTERED"
    assert strong.mastery_estimate == 0.75

    store.record_event(
        _event(student_id="weak", exam_id="exam-c", question_number=1, score=0)
    )
    store.record_event(
        _event(student_id="weak", exam_id="exam-d", question_number=1, score=0)
    )
    weak = store.get_student_mastery("weak").concepts[0]
    assert weak.status == "WEAK"
    assert weak.mastery_estimate == 0.25
    assert weak.misconception_count == 2


def test_targeted_followup_recovery_uses_existing_oral_exam_rule(tmp_path: Path) -> None:
    client, _, store = _client(tmp_path / "recovery.sqlite3")
    started = _start(client, count=2)
    _answer(
        client,
        exam_id=started["exam_id"],
        question_number=1,
        answer="weak initial answer",
    )
    recovered_response = _answer(
        client,
        exam_id=started["exam_id"],
        question_number=2,
        answer="strong corrected answer",
    )
    concept = next(
        item
        for item in store.get_student_mastery("student-001").concepts
        if item.concept == "pooling spatial dimensions"
    )

    assert recovered_response.status_code == 200
    assert concept.recovered is True
    assert concept.observation_count == 2
    assert concept.misconception_count == 1
    assert store.list_events("student-001")[1].recovery_outcome is True


def test_failed_targeted_reassessment_remains_unresolved(tmp_path: Path) -> None:
    client, _, store = _client(tmp_path / "failed-recovery.sqlite3")
    started = _start(client, count=2)
    _answer(
        client,
        exam_id=started["exam_id"],
        question_number=1,
        answer="weak initial answer",
    )
    _answer(
        client,
        exam_id=started["exam_id"],
        question_number=2,
        answer="failed followup answer",
    )
    concept = next(
        item
        for item in store.get_student_mastery("student-001").concepts
        if item.concept == "pooling spatial dimensions"
    )

    assert concept.recovered is False
    assert concept.status == "WEAK"
    assert store.list_events("student-001")[1].recovery_outcome is False


def test_students_are_isolated_and_mastery_survives_store_reconstruction(
    tmp_path: Path,
) -> None:
    path = tmp_path / "persistent.sqlite3"
    store = MasteryStore(path)
    store.record_event(
        _event(student_id="alice", exam_id="exam-a", question_number=1, score=10)
    )
    store.record_event(
        _event(student_id="bob", exam_id="exam-b", question_number=1, score=0)
    )
    assert store.list_events("alice")[0].score == 10
    assert store.list_events("bob")[0].score == 0
    store.close()

    reconstructed = MasteryStore(path)
    assert reconstructed.get_student_mastery("alice").concepts[0].mastery_estimate == (
        0.6667
    )
    assert reconstructed.get_student_mastery("bob").concepts[0].mastery_estimate == (
        0.3333
    )


def test_mastery_api_exposes_only_allowlisted_projection_fields(tmp_path: Path) -> None:
    client, _, store = _client(tmp_path / "api.sqlite3")
    store.record_event(
        _event(
            student_id="student-001",
            exam_id="exam-safe",
            question_number=1,
            score=0,
        )
    )

    response = client.get("/students/student-001/mastery")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"student_id", "concepts"}
    assert set(body["concepts"][0]) == {
        "concept",
        "mastery_estimate",
        "status",
        "observation_count",
        "last_assessed_at",
        "recovered",
        "misconception_count",
    }
    serialized = response.text.casefold()
    assert "sqlite" not in serialized
    assert "citation" not in serialized
    assert "pooling increases dimensions" not in serialized


def test_student_id_is_validated_before_exam_or_mastery_access(tmp_path: Path) -> None:
    client, _, store = _client(tmp_path / "student-id.sqlite3")

    start_response = client.post(
        "/oral-exams",
        json={
            "student_id": "../another-student",
            "course": "Deep Learning",
            "topic": "pooling",
            "question_count": 1,
        },
    )
    mastery_response = client.get("/students/not%20safe/mastery")

    assert start_response.status_code == 422
    assert mastery_response.status_code == 422
    assert store.list_events("student-001") == []


def test_mastery_persistence_failure_does_not_advance_exam_state(tmp_path: Path) -> None:
    failing_store = FailingMasteryStore(":memory:")
    client, service, _ = _client(
        tmp_path / "unused.sqlite3",
        store=failing_store,
    )
    started = _start(client, count=1)

    response = _answer(
        client,
        exam_id=started["exam_id"],
        question_number=1,
        answer="strong correct answer",
    )

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "oral_exam_execution_failed"
    stored = service._exams[started["exam_id"]]
    assert stored.status == "awaiting_answer"
    assert stored.questions[0].grading is None
    assert failing_store.list_events("student-001") == []
