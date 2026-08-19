"""Focused deterministic tests for the isolated oral-examination backend."""

from __future__ import annotations

import base64
import gc
import io
from typing import Any
import weakref
import wave

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.chat_api import create_chat_app
from app.oral_exam_api import OralExamFinalReportResponse
from app.oral_exam import (
    GeminiOralExamModel,
    GeneratedQuestion,
    GeneratedQuestionWire,
    GradingResultWire,
    GradingResult,
    OralExamService,
    RubricScores,
)
from app.core.config import get_settings
from app.mastery import MasteryStore
from app.tts import (
    GEMINI_TTS_MODEL,
    GEMINI_TTS_VOICE,
    GeminiQuestionSpeechSynthesizer,
    SpeechSynthesisError,
    pcm_to_wav,
)


class FakeExamRetriever:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        focus = str(kwargs["focus"])
        return {
            "evidence": [
                {
                    "text": (
                        f"Evidence about {focus}: pooling summarizes local "
                        "regions and reduces spatial dimensions."
                    ),
                    "course": kwargs["course"],
                    "document_id": "doc-deep-learning",
                    "filename": r"C:\private\lectures\L5 CNN.pdf",
                    "citation_unit": "page",
                    "authoritative_unit_number": 19,
                    "page_number": 19,
                },
                {
                    "text": "Max pooling retains the largest value in a region.",
                    "course": kwargs["course"],
                    "document_id": "doc-deep-learning",
                    "filename": "L5 CNN.pdf",
                    "citation_unit": "page",
                    "authoritative_unit_number": 20,
                    "page_number": 20,
                },
            ]
        }


class FakeExamModel:
    def __init__(self) -> None:
        self.generated = 0
        self.graded_answers: list[str] = []

    async def generate_question(self, **kwargs: Any) -> GeneratedQuestion:
        self.generated += 1
        focus = str(kwargs["focus"])
        return GeneratedQuestion(
            question_text=f"Question {self.generated}: explain {focus}?",
            concept=focus,
            key_concepts=[focus, "evidence"],
            source_ids=["S1"],
        )

    async def grade_answer(self, **kwargs: Any) -> GradingResult:
        answer = str(kwargs["confirmed_answer"])
        self.graded_answers.append(answer)
        weak = "weak" in answer.casefold()
        return GradingResult(
            scores=(
                RubricScores(
                    factual_accuracy=1,
                    completeness=1,
                    conceptual_understanding=1,
                )
                if weak
                else RubricScores(
                    factual_accuracy=4,
                    completeness=3,
                    conceptual_understanding=3,
                )
            ),
            correct_points=["Recognized the local operation."],
            missing_or_wrong=["Spatial reduction was missing."] if weak else [],
            improvement_suggestion=(
                "Explain spatial reduction." if weak else "Continue using precise terms."
            ),
            concepts_demonstrated=[] if weak else ["pooling"],
            weak_concepts=["spatial reduction"] if weak else [],
            misconception_detected=weak,
            misconceptions=["Pooling preserves every activation."] if weak else [],
            needs_followup=weak,
            used_source_ids=["S1"],
        )


class InvalidGradeModel(FakeExamModel):
    async def grade_answer(self, **kwargs: Any) -> dict[str, Any]:
        return {
            "scores": {
                "factual_accuracy": 9,
                "completeness": 3,
                "conceptual_understanding": 3,
            },
            "correct_points": [],
            "missing_or_wrong": [],
            "improvement_suggestion": "Review the concept.",
            "concepts_demonstrated": [],
            "weak_concepts": [],
            "misconception_detected": False,
            "misconceptions": [],
            "needs_followup": False,
            "used_source_ids": ["S1"],
        }


class RecoveryExamModel(FakeExamModel):
    """Deterministic grades for explicit recovery-lineage tests."""

    async def grade_answer(self, **kwargs: Any) -> GradingResult:
        answer = str(kwargs["confirmed_answer"])
        self.graded_answers.append(answer)
        if "initial wrong" in answer:
            return GradingResult(
                scores=RubricScores(
                    factual_accuracy=0,
                    completeness=0,
                    conceptual_understanding=0,
                ),
                correct_points=[],
                missing_or_wrong=["Both pooling claims were incorrect."],
                improvement_suggestion="Review pooling operations.",
                concepts_demonstrated=[],
                weak_concepts=[
                    "pooling layer spatial dimensions",
                    "feature extraction in pooling layers",
                ],
                misconception_detected=True,
                misconceptions=["Pooling increases spatial dimensions."],
                needs_followup=True,
                used_source_ids=["S1"],
            )
        if "failed followup" in answer:
            return GradingResult(
                scores=RubricScores(
                    factual_accuracy=1,
                    completeness=1,
                    conceptual_understanding=1,
                ),
                correct_points=["Recognized pooling."],
                missing_or_wrong=["Spatial behavior remains incorrect."],
                improvement_suggestion="Review spatial reduction.",
                concepts_demonstrated=[],
                weak_concepts=["pooling layer spatial dimensions"],
                misconception_detected=True,
                misconceptions=["Pooling still increases dimensions."],
                needs_followup=True,
                used_source_ids=["S1"],
            )
        return GradingResult(
            scores=RubricScores(
                factual_accuracy=4,
                completeness=3,
                conceptual_understanding=3,
            ),
            correct_points=["Correct evidence-grounded explanation."],
            missing_or_wrong=[],
            improvement_suggestion="Continue using precise terms.",
            concepts_demonstrated=["pooling"],
            weak_concepts=[],
            misconception_detected=False,
            misconceptions=[],
            needs_followup=False,
            used_source_ids=["S1"],
        )


class FakeChatGraph:
    checkpointer = None

    async def ainvoke(self, state: dict[str, Any], config: Any = None) -> dict[str, Any]:
        return {
            **state,
            "answer": "The unchanged chat path answered normally.",
            "citations": [],
            "activity": [],
            "status": "completed",
        }


class FakeQuestionSpeechSynthesizer:
    def __init__(self, wav_audio: bytes | None = None) -> None:
        self.wav_audio = wav_audio or pcm_to_wav(b"\x00\x00" * 80)
        self.calls: list[str] = []

    def synthesize_question(self, question_text: str) -> bytes:
        self.calls.append(question_text)
        return self.wav_audio


class FailingQuestionSpeechSynthesizer:
    def synthesize_question(self, question_text: str) -> bytes:
        del question_text
        raise SpeechSynthesisError("provider details must stay private")


def _client(
    *,
    question_count: int = 3,
    model: FakeExamModel | None = None,
    synthesizer: Any | None = None,
) -> tuple[TestClient, OralExamService, FakeExamRetriever, FakeExamModel]:
    del question_count
    retriever = FakeExamRetriever()
    selected_model = model or FakeExamModel()
    service = OralExamService(
        retriever=retriever,
        model=selected_model,
        mastery_store=MasteryStore(":memory:"),
    )
    app = create_chat_app(
        graph=FakeChatGraph(),
        oral_exam_service=service,
        question_speech_synthesizer=synthesizer,
    )
    return TestClient(app), service, retriever, selected_model


def _start(client: TestClient, *, count: int = 3) -> dict[str, Any]:
    response = client.post(
        "/oral-exams",
        json={
            "student_id": "student-001",
            "course": "Deep Learning",
            "topic": "convolutional pooling",
            "question_count": count,
        },
    )
    assert response.status_code == 201
    return response.json()


def _answer(client: TestClient, exam_id: str, text: str) -> Any:
    current = client.get(f"/oral-exams/{exam_id}")
    question_number = (
        current.json()["questions"][-1]["question_number"]
        if current.status_code == 200
        else 1
    )
    return client.post(
        f"/oral-exams/{exam_id}/answers",
        json={
            "question_number": question_number,
            "answer_text": text,
            "confirmed": True,
        },
    )


def test_exam_starts_with_grounded_question_and_sanitized_citation() -> None:
    client, service, retriever, _ = _client()

    started = _start(client)

    assert retriever.calls[0]["course"] == "Deep Learning"
    assert started["question"]["citations"][0] == {
        "source_id": "S1",
        "course": "Deep Learning",
        "document_id": "doc-deep-learning",
        "filename": "L5 CNN.pdf",
        "citation_unit": "page",
        "unit_number": 19,
        "page_number": 19,
    }
    assert "private" not in str(started).casefold()
    stored = service._exams[started["exam_id"]]
    assert stored.questions[0].evidence[0].text
    assert "text" not in started["question"]["citations"][0]


def test_confirmed_strong_answer_is_graded_and_progresses_normally() -> None:
    client, _, retriever, model = _client()
    started = _start(client)

    response = _answer(client, started["exam_id"], "A strong complete answer.")

    assert response.status_code == 200
    body = response.json()
    assert body["grading"]["total_score"] == 10
    assert body["next_question"]["adaptive_follow_up"] is False
    assert body["progress"]["answered_questions"] == 1
    assert model.graded_answers == ["A strong complete answer."]
    assert retriever.calls[-1]["focus"] == "convolutional pooling"


def test_weak_answer_triggers_grounded_adaptive_followup() -> None:
    client, _, retriever, _ = _client()
    started = _start(client)

    body = _answer(client, started["exam_id"], "This is a weak answer.").json()

    assert body["grading"]["needs_follow_up"] is True
    assert body["grading"]["misconceptions"]
    assert body["next_question"]["adaptive_follow_up"] is True
    assert body["next_question"]["concept"] == "spatial reduction"
    assert body["next_question"]["citations"]
    assert retriever.calls[-1]["focus"] == "spatial reduction"


def test_hard_request_bound_and_answer_cap_are_enforced() -> None:
    client, service, _, _ = _client()
    too_many = client.post(
        "/oral-exams",
        json={
            "student_id": "student-001",
            "course": "Deep Learning",
            "topic": "pooling",
            "question_count": 9,
        },
    )
    assert too_many.status_code == 422

    started = _start(client, count=2)
    first = _answer(client, started["exam_id"], "weak first answer")
    assert first.json()["status"] == "in_progress"
    second = _answer(client, started["exam_id"], "weak second answer")
    assert second.status_code == 200
    assert second.json()["status"] == "completed"
    assert second.json()["next_question"] is None
    assert len(service._exams[started["exam_id"]].questions) == 2


def test_completed_exam_returns_structured_final_report() -> None:
    client, service, _, _ = _client()
    started = _start(client, count=1)

    completed = _answer(client, started["exam_id"], "A complete answer.").json()
    report = completed["final_report"]

    assert report["overall_score_percent"] == 100.0
    assert report["maximum_score_per_question"] == 10
    assert report["per_question"][0]["score"] == 10
    assert report["concepts_demonstrated"] == ["pooling"]
    assert report["citations"][0]["document_id"] == "doc-deep-learning"
    current = client.get(f"/oral-exams/{started['exam_id']}")
    assert current.status_code == 200
    assert current.json()["final_report"] == report
    assert "pooling summarizes local regions" not in current.text
    assert service._exams[started["exam_id"]].transition_history == [
        "prepare_question_evidence",
        "generate_question",
        "grade_confirmed_answer",
        "choose_next_step",
        "finalize_exam",
    ]


def test_successful_adaptive_followup_records_recovery_without_rewriting_history() -> None:
    client, service, _, _ = _client(model=RecoveryExamModel())
    started = _start(client, count=3)

    first = _answer(client, started["exam_id"], "initial wrong answer").json()
    assert first["next_question"]["adaptive_follow_up"] is True
    assert first["next_question"]["adaptive_source_question_number"] == 1
    assert first["next_question"]["adaptive_target_concepts"] == [
        "pooling layer spatial dimensions"
    ]
    second = _answer(client, started["exam_id"], "correct recovered answer").json()
    assert second["grading"]["total_score"] == 10
    completed = _answer(client, started["exam_id"], "correct standard answer").json()
    report = completed["final_report"]

    assert report["overall_score_percent"] == 66.67
    assert [item["score"] for item in report["per_question"]] == [0, 10, 10]
    assert report["weak_concepts_observed"] == [
        "pooling layer spatial dimensions",
        "feature extraction in pooling layers",
    ]
    assert report["recovered_concepts"] == [
        "pooling layer spatial dimensions"
    ]
    assert report["remaining_weak_concepts"] == [
        "feature extraction in pooling layers"
    ]
    assert report["weak_concepts"] == report["remaining_weak_concepts"]
    assert report["misconceptions"] == [
        "Pooling increases spatial dimensions."
    ]
    assert report["adaptation_history"][1] == {
        "question_number": 2,
        "adaptive_followup": True,
        "triggered_adaptive_followup": False,
        "adaptive_source_question_number": 1,
        "adaptive_target_concepts": ["pooling layer spatial dimensions"],
        "recovery_status": "recovered",
    }
    OralExamFinalReportResponse.model_validate(report)
    stored = service._exams[started["exam_id"]]
    assert stored.questions[0].grading.scores.total == 0
    assert stored.questions[0].grading.misconceptions == [
        "Pooling increases spatial dimensions."
    ]


def test_failed_adaptive_followup_keeps_target_concept_unresolved() -> None:
    client, service, _, _ = _client(model=RecoveryExamModel())
    started = _start(client, count=2)
    _answer(client, started["exam_id"], "initial wrong answer")

    completed = _answer(
        client,
        started["exam_id"],
        "failed followup answer",
    ).json()
    report = completed["final_report"]

    assert report["overall_score_percent"] == 15.0
    assert report["recovered_concepts"] == []
    assert report["remaining_weak_concepts"] == [
        "pooling layer spatial dimensions",
        "feature extraction in pooling layers",
    ]
    assert report["adaptation_history"][1]["recovery_status"] == (
        "not_recovered"
    )
    assert len(report["misconceptions"]) == 2
    stored = service._exams[started["exam_id"]]
    assert stored.questions[1].adaptive_recovery_successful is False
    assert stored.questions[1].recovered_target_concepts == []


def test_exam_ids_are_isolated() -> None:
    client, _, _, _ = _client()
    first = _start(client, count=1)
    second = _start(client, count=1)

    _answer(client, first["exam_id"], "First student's answer.")
    second_state = client.get(f"/oral-exams/{second['exam_id']}").json()

    assert first["exam_id"] != second["exam_id"]
    assert second_state["progress"]["answered_questions"] == 0
    assert second_state["questions"][0]["confirmed_answer"] is None


def test_unknown_and_completed_exam_answers_fail_safely() -> None:
    client, _, _, _ = _client()
    missing_read = client.get("/oral-exams/missing-id")
    assert missing_read.status_code == 404
    missing = _answer(client, "missing-id", "Confirmed answer.")
    assert missing.status_code == 404
    assert missing.json()["detail"]["code"] == "oral_exam_not_found"

    started = _start(client, count=1)
    assert _answer(client, started["exam_id"], "First answer.").status_code == 200
    repeated = _answer(client, started["exam_id"], "Second answer.")
    assert repeated.status_code == 409
    assert repeated.json()["detail"]["code"] == "oral_exam_conflict"


def test_unconfirmed_or_raw_audio_payload_never_reaches_grading_state() -> None:
    client, service, _, model = _client()
    started = _start(client, count=1)
    exam_id = started["exam_id"]

    unconfirmed = client.post(
        f"/oral-exams/{exam_id}/answers",
        json={
            "question_number": 1,
            "answer_text": "provisional ASR",
            "confirmed": False,
        },
    )
    raw_audio = client.post(
        f"/oral-exams/{exam_id}/answers",
        json={
            "question_number": 1,
            "answer_text": "provisional ASR",
            "confirmed": True,
            "audio": "raw bytes",
            "transcript": "unconfirmed",
        },
    )

    assert unconfirmed.status_code == 422
    assert raw_audio.status_code == 422
    assert model.graded_answers == []
    state = service._exams[exam_id]
    assert state.questions[0].confirmed_answer is None
    serialized_state = state.model_dump_json()
    assert "audio" not in serialized_state
    assert "transcript" not in serialized_state


def test_out_of_bounds_grading_is_rejected_without_mutating_exam(
    caplog: Any,
) -> None:
    invalid_model = InvalidGradeModel()
    client, service, _, _ = _client(model=invalid_model)
    started = _start(client, count=1)

    response = _answer(client, started["exam_id"], "Confirmed answer.")

    assert response.status_code == 503
    assert response.json()["detail"]["code"] == "oral_exam_execution_failed"
    assert "ValidationError" in caplog.text
    assert "Confirmed answer." not in caplog.text
    stored = service._exams[started["exam_id"]]
    assert stored.questions[0].grading is None
    assert stored.questions[0].confirmed_answer is None


def test_normal_chat_endpoint_behavior_is_unchanged() -> None:
    client, _, retriever, model = _client()

    response = client.post("/chat", json={"message": "What is pooling?"})

    assert response.status_code == 200
    assert response.json()["answer"] == "The unchanged chat path answered normally."
    assert retriever.calls == []
    assert model.generated == 0


def test_gemini_client_remains_alive_until_structured_request_completes(
    monkeypatch: Any,
) -> None:
    """Regress the real failure caused by taking models from a temporary client."""

    class FakeResponse:
        parsed = GeneratedQuestionWire(
            question_text="What does pooling do?",
            concept="pooling",
            key_concepts=["spatial reduction"],
            source_ids=["S1"],
        )

    class FakeModels:
        def __init__(self, owner: Any) -> None:
            self.owner = weakref.ref(owner)

        def generate_content(self, **kwargs: Any) -> FakeResponse:
            del kwargs
            gc.collect()
            if self.owner() is None:
                raise RuntimeError("Cannot send a request, as the client has been closed.")
            return FakeResponse()

    class LifetimeSensitiveClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.models = FakeModels(self)

    monkeypatch.setattr("app.oral_exam.genai.Client", LifetimeSensitiveClient)
    settings = get_settings().model_copy(
        update={"gemini_api_key": SecretStr("test-placeholder")}
    )

    parsed = GeminiOralExamModel(settings)._generate(
        prompt="safe test prompt",
        schema=GeneratedQuestionWire,
    )

    assert isinstance(parsed, GeneratedQuestionWire)


def test_grading_wire_schema_avoids_gemini_additional_properties(
    monkeypatch: Any,
) -> None:
    """Regress Gemini Developer API rejecting dictionary response schemas."""

    def contains_additional_properties(value: Any) -> bool:
        if isinstance(value, dict):
            return "additionalProperties" in value or any(
                contains_additional_properties(child) for child in value.values()
            )
        if isinstance(value, list):
            return any(contains_additional_properties(child) for child in value)
        return False

    class FakeResponse:
        parsed = GradingResultWire(
            scores=GradingResultWire.Scores(
                factual_accuracy=1,
                completeness=1,
                conceptual_understanding=1,
            ),
            correct_points=["One supported point."],
            missing_or_wrong=["One missing point."],
            improvement_suggestion="Review the missing concept.",
            concepts_demonstrated=["pooling"],
            weak_concepts=["spatial reduction"],
            misconception_detected=True,
            misconceptions=["Pooling increases spatial dimensions."],
            needs_followup=True,
            used_source_ids=["S1"],
        )

    class SchemaCheckingModels:
        def generate_content(self, **kwargs: Any) -> FakeResponse:
            response_schema = kwargs["config"].response_schema
            schema = response_schema.model_json_schema()
            if contains_additional_properties(schema):
                raise ValueError(
                    "additionalProperties is only supported in Enterprise mode"
                )
            return FakeResponse()

    class SchemaCheckingClient:
        def __init__(self, **kwargs: Any) -> None:
            del kwargs
            self.models = SchemaCheckingModels()

    monkeypatch.setattr("app.oral_exam.genai.Client", SchemaCheckingClient)
    settings = get_settings().model_copy(
        update={"gemini_api_key": SecretStr("test-placeholder")}
    )

    parsed = GeminiOralExamModel(settings)._generate(
        prompt="safe grading test prompt",
        schema=GradingResultWire,
    )

    assert isinstance(parsed, GradingResultWire)
    assert not contains_additional_properties(
        GradingResultWire.model_json_schema()
    )


def test_gemini_question_tts_uses_official_interactions_audio_contract() -> None:
    pcm_audio = b"\x01\x00" * 120
    recorded: list[dict[str, Any]] = []

    class FakeInteractions:
        def create(self, **kwargs: Any) -> Any:
            recorded.append(kwargs)
            output_audio = type(
                "OutputAudio",
                (),
                {"data": base64.b64encode(pcm_audio).decode("ascii")},
            )()
            return type("Interaction", (), {"output_audio": output_audio})()

    class FakeClient:
        def __init__(self) -> None:
            self.interactions = FakeInteractions()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    fake_client = FakeClient()
    factory_calls: list[dict[str, Any]] = []

    def client_factory(**kwargs: Any) -> FakeClient:
        factory_calls.append(kwargs)
        return fake_client

    settings = get_settings().model_copy(
        update={"gemini_api_key": SecretStr("test-placeholder")}
    )
    question = "How does pooling affect spatial dimensions?"
    wav_audio = GeminiQuestionSpeechSynthesizer(
        settings,
        client_factory=client_factory,
    ).synthesize_question(question)

    assert len(factory_calls) == 1
    assert recorded[0]["model"] == GEMINI_TTS_MODEL
    assert recorded[0]["response_format"] == {"type": "audio"}
    assert recorded[0]["generation_config"] == {
        "speech_config": [{"voice": GEMINI_TTS_VOICE}]
    }
    assert recorded[0]["input"].endswith(question)
    assert "moderate pace" in recorded[0]["input"]
    assert fake_client.closed is True
    assert wav_audio[:4] == b"RIFF"
    assert wav_audio[8:12] == b"WAVE"
    with wave.open(io.BytesIO(wav_audio), "rb") as wav_file:
        assert wav_file.getnchannels() == 1
        assert wav_file.getsampwidth() == 2
        assert wav_file.getframerate() == 24_000
        assert wav_file.readframes(wav_file.getnframes()) == pcm_audio


def test_gemini_question_tts_provider_failure_is_sanitized() -> None:
    class FailingInteractions:
        def create(self, **kwargs: Any) -> Any:
            del kwargs
            raise RuntimeError("private provider payload and credential")

    class FailingClient:
        interactions = FailingInteractions()

        def close(self) -> None:
            return None

    settings = get_settings().model_copy(
        update={"gemini_api_key": SecretStr("test-placeholder")}
    )
    synthesizer = GeminiQuestionSpeechSynthesizer(
        settings,
        client_factory=lambda **kwargs: FailingClient(),
    )

    try:
        synthesizer.synthesize_question("What does pooling do?")
    except SpeechSynthesisError as error:
        message = str(error)
    else:
        raise AssertionError("Expected a safe synthesis error")

    assert message == "CoursePilot could not synthesize this question safely."
    assert "credential" not in message
    assert "payload" not in message


def test_current_question_speech_returns_wav_without_mutating_exam_state() -> None:
    synthesizer = FakeQuestionSpeechSynthesizer()
    client, _, _, _ = _client(synthesizer=synthesizer)
    started = _start(client)
    exam_id = started["exam_id"]
    question = started["question"]
    before = client.get(f"/oral-exams/{exam_id}").json()

    response = client.post(
        f"/oral-exams/{exam_id}/questions/{question['question_number']}/speech"
    )
    after = client.get(f"/oral-exams/{exam_id}").json()

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("audio/wav")
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-coursepilot-question-number"] == "1"
    assert response.content == synthesizer.wav_audio
    assert synthesizer.calls == [question["question_text"]]
    assert after == before


def test_question_speech_failure_is_isolated_and_exam_remains_usable() -> None:
    client, _, _, _ = _client(
        synthesizer=FailingQuestionSpeechSynthesizer()
    )
    started = _start(client)
    exam_id = started["exam_id"]
    before = client.get(f"/oral-exams/{exam_id}").json()

    response = client.post(f"/oral-exams/{exam_id}/questions/1/speech")
    after = client.get(f"/oral-exams/{exam_id}").json()

    assert response.status_code == 503
    assert response.json() == {
        "detail": {
            "code": "oral_exam_speech_unavailable",
            "message": "CoursePilot could not read this question aloud.",
        }
    }
    assert "provider details" not in response.text
    assert after == before


def test_question_speech_rejects_a_stale_question_without_synthesis() -> None:
    synthesizer = FakeQuestionSpeechSynthesizer()
    client, _, _, _ = _client(synthesizer=synthesizer)
    started = _start(client)
    answered = _answer(client, started["exam_id"], "correct answer")
    assert answered.status_code == 200

    response = client.post(
        f"/oral-exams/{started['exam_id']}/questions/1/speech"
    )

    assert response.status_code == 409
    assert synthesizer.calls == []
