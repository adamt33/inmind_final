"""Focused pure-client tests for the separate Oral Exam Streamlit UI."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from app.oral_exam_client import (
    OralExamApiUnavailable,
    apply_transcription_to_exam_state,
    build_confirmed_answer_payload,
    build_start_exam_payload,
    get_question_audio,
    get_student_mastery,
    initialize_oral_exam_state,
    parse_answer_response,
    parse_start_exam_response,
    parse_student_mastery_response,
    reset_oral_exam_state,
    set_current_exam_question,
    start_oral_exam,
    store_question_audio,
    submit_confirmed_answer,
    synthesize_question_audio,
)
from app.tts import pcm_to_wav


def _citation() -> dict[str, Any]:
    return {
        "source_id": "S1",
        "course": "Deep Learning",
        "document_id": "doc-cnn",
        "filename": r"C:\private\lectures\CNN.pdf",
        "citation_unit": "page",
        "unit_number": 19,
        "page_number": 19,
        "raw_evidence": "must not reach UI",
    }


def _question(*, adaptive: bool = False, number: int = 1) -> dict[str, Any]:
    return {
        "question_number": number,
        "question_text": "How does pooling affect a feature map?",
        "topic": "pooling",
        "concept": "spatial reduction",
        "citations": [_citation()],
        "adaptive_follow_up": adaptive,
        "hidden_prompt": "must not reach UI",
    }


def _progress(*, answered: int = 0, generated: int = 1) -> dict[str, int]:
    return {
        "answered_questions": answered,
        "generated_questions": generated,
        "requested_questions": 3,
        "hard_question_cap": 8,
    }


def _grading() -> dict[str, Any]:
    return {
        "scores": {
            "factual_accuracy": 1,
            "completeness": 1,
            "conceptual_understanding": 1,
        },
        "total_score": 3,
        "correct_points": ["Identified pooling as a local operation."],
        "missing_or_incorrect_points": ["Spatial reduction was reversed."],
        "improvement_feedback": "Explain that pooling reduces dimensions.",
        "demonstrated_concepts": ["local regions"],
        "weak_concepts": ["spatial reduction"],
        "misconceptions": ["Pooling increases feature-map dimensions."],
        "needs_follow_up": True,
        "citations": [_citation()],
        "reasoning": "must not reach UI",
    }


def _start_response() -> dict[str, Any]:
    return {
        "exam_id": "exam-1",
        "student_id": "student-001",
        "status": "in_progress",
        "course": "Deep Learning",
        "topic": "pooling",
        "question": _question(),
        "progress": _progress(),
    }


def _final_report() -> dict[str, Any]:
    return {
        "overall_score_percent": 70.0,
        "maximum_score_per_question": 10,
        "per_question": [
            {
                "question_number": 1,
                "concept": "pooling",
                "score": 7,
                "adaptive_followup": False,
                "triggered_adaptive_followup": True,
            }
        ],
        "concepts_demonstrated": ["local aggregation"],
        "weak_concepts_observed": ["spatial reduction", "feature extraction"],
        "recovered_concepts": ["spatial reduction"],
        "remaining_weak_concepts": ["feature extraction"],
        "weak_concepts": ["feature extraction"],
        "misconceptions": ["Pooling increases dimensions."],
        "adaptation_history": [
            {
                "question_number": 1,
                "adaptive_followup": False,
                "triggered_adaptive_followup": True,
                "adaptive_source_question_number": None,
                "adaptive_target_concepts": [],
                "recovery_status": None,
            }
        ],
        "citations": [_citation()],
        "overall_feedback": "Review spatial reduction before reassessment.",
        "private_evidence": "must not reach UI",
    }


def test_oral_exam_entrypoint_client_imports_exist() -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "oral_exam_app.py"
    tree = ast.parse(entrypoint.read_text(encoding="utf-8"))
    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "app.oral_exam_client"
        for alias in node.names
    }
    module = importlib.import_module("app.oral_exam_client")

    assert imported_names
    assert {name for name in imported_names if not hasattr(module, name)} == set()


def test_start_exam_payload_and_request_are_exact() -> None:
    assert build_start_exam_payload(
        student_id=" student-001 ",
        course="  Deep   Learning ",
        topic=" pooling ",
        question_count=3,
    ) == {
        "student_id": "student-001",
        "course": "Deep Learning",
        "topic": "pooling",
        "question_count": 3,
    }
    requests: list[httpx.Request] = []

    def started(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(201, json=_start_response())

    with httpx.Client(transport=httpx.MockTransport(started)) as client:
        result = start_oral_exam(
            client,
            api_url="http://127.0.0.1:8000",
            student_id="student-001",
            course="Deep Learning",
            topic="pooling",
            question_count=3,
        )

    assert str(requests[0].url) == "http://127.0.0.1:8000/oral-exams"
    assert json.loads(requests[0].content) == {
        "student_id": "student-001",
        "course": "Deep Learning",
        "topic": "pooling",
        "question_count": 3,
    }
    assert result["exam_id"] == "exam-1"


def test_question_rendering_data_is_safe_and_adaptive_flag_is_preserved() -> None:
    response = _start_response()
    response["question"] = _question(adaptive=True)

    parsed = parse_start_exam_response(response)

    assert parsed["question"]["adaptive_follow_up"] is True
    assert parsed["question"]["question_text"]
    assert parsed["question"]["citations"] == [
        {
            "label": "CNN.pdf \u2014 Page 19",
            "document_id": "doc-cnn",
            "course": "Deep Learning",
            "source_id": "S1",
        }
    ]
    assert "private" not in repr(parsed).casefold()
    assert "hidden_prompt" not in repr(parsed)


def test_typed_answer_is_sent_only_as_explicitly_confirmed_text() -> None:
    requests: list[httpx.Request] = []

    def graded(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "exam_id": "exam-1",
                "student_id": "student-001",
                "status": "in_progress",
                "grading": _grading(),
                "next_question": _question(adaptive=True, number=2),
                "progress": _progress(answered=1, generated=2),
                "final_report": None,
            },
        )

    with httpx.Client(transport=httpx.MockTransport(graded)) as client:
        result = submit_confirmed_answer(
            client,
            api_url="http://127.0.0.1:8000",
            exam_id="exam-1",
            question_number=1,
            answer_text="  My reviewed   typed answer. ",
            confirmed=True,
        )

    assert len(requests) == 1
    assert json.loads(requests[0].content) == {
        "question_number": 1,
        "answer_text": "My reviewed typed answer.",
        "confirmed": True,
    }
    assert result["grading"]["total_score"] == 3
    assert result["next_question"]["adaptive_follow_up"] is True


def test_speech_transcript_is_editable_and_never_submitted_automatically() -> None:
    session: dict[str, Any] = {"messages": ["normal chat remains"]}
    initialize_oral_exam_state(session)
    requests: list[httpx.Request] = []

    apply_transcription_to_exam_state(
        session,
        transcript="  pooling   reduces dimensions ",
        language="en",
        question_number=1,
    )

    assert requests == []
    assert session["oral_exam_answer_text"] == "pooling reduces dimensions"
    assert session["oral_exam_answer_editor_1"] == "pooling reduces dimensions"
    session["oral_exam_answer_editor_1"] = "Pooling reduces spatial dimensions."
    assert session["oral_exam_answer_editor_1"] != session["oral_exam_answer_text"]
    assert session["messages"] == ["normal chat remains"]


def test_unconfirmed_answer_cannot_make_an_http_grading_request() -> None:
    requests: list[httpx.Request] = []

    def unexpected(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    with pytest.raises(OralExamApiUnavailable, match="must confirm"):
        with httpx.Client(transport=httpx.MockTransport(unexpected)) as client:
            submit_confirmed_answer(
                client,
                api_url="http://127.0.0.1:8000",
                exam_id="exam-1",
                question_number=1,
                answer_text="Provisional ASR text",
                confirmed=False,
            )

    assert requests == []
    with pytest.raises(ValueError, match="must confirm"):
        build_confirmed_answer_payload(
            question_number=1,
            answer_text="Provisional ASR text",
            confirmed=False,
        )


def test_completed_report_is_parsed_without_private_fields() -> None:
    parsed = parse_answer_response(
        {
            "exam_id": "exam-1",
            "student_id": "student-001",
            "status": "completed",
            "grading": _grading(),
            "next_question": None,
            "progress": _progress(answered=3, generated=3),
            "final_report": _final_report(),
        }
    )

    report = parsed["final_report"]
    assert report["overall_score_percent"] == 70.0
    assert report["per_question"][0]["score"] == 7
    assert report["weak_concepts_observed"] == [
        "spatial reduction",
        "feature extraction",
    ]
    assert report["recovered_concepts"] == ["spatial reduction"]
    assert report["remaining_weak_concepts"] == ["feature extraction"]
    assert report["weak_concepts"] == ["feature extraction"]
    assert report["adaptation_history"][0][
        "triggered_adaptive_follow_up"
    ] is True
    assert report["citations"][0]["label"] == "CNN.pdf \u2014 Page 19"
    assert "private_evidence" not in repr(parsed)
    assert "must not reach UI" not in repr(parsed)


def test_oral_exam_frontend_renders_recovery_report_sections() -> None:
    parsed = parse_answer_response(
        {
            "exam_id": "exam-1",
            "student_id": "student-001",
            "status": "completed",
            "grading": _grading(),
            "next_question": None,
            "progress": _progress(answered=3, generated=3),
            "final_report": _final_report(),
        }
    )
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "oral_exam_app.py"),
        default_timeout=10,
    )
    app.session_state["oral_exam_id"] = "exam-1"
    app.session_state["oral_exam_question"] = None
    app.session_state["oral_exam_answer_text"] = ""
    app.session_state["oral_exam_grading"] = None
    app.session_state["oral_exam_progress"] = parsed["progress"]
    app.session_state["oral_exam_final_report"] = parsed["final_report"]
    app.session_state["oral_exam_transcription_language"] = None

    app.run()

    assert len(app.exception) == 0
    headings = [item.value for item in app.subheader]
    assert "Weak concepts observed" in headings
    assert "Recovered concepts" in headings
    assert "Remaining weak concepts" in headings
    assert "Misconceptions observed" in headings


def test_api_errors_are_sanitized_for_students() -> None:
    def failed(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"detail": "provider key and private traceback"},
        )

    with httpx.Client(transport=httpx.MockTransport(failed)) as client:
        with pytest.raises(OralExamApiUnavailable) as raised:
            start_oral_exam(
                client,
                api_url="http://127.0.0.1:8000",
                student_id="student-001",
                course="Deep Learning",
                topic="pooling",
                question_count=3,
            )

    assert "provider" not in str(raised.value).casefold()
    assert "traceback" not in str(raised.value).casefold()


def test_new_exam_state_does_not_touch_normal_chat_state() -> None:
    session: dict[str, Any] = {
        "thread_id": "thread-1",
        "messages": [{"role": "user", "content": "Existing chat"}],
        "chat_threads": [{"thread_id": "thread-1", "title": "Existing chat"}],
        "oral_exam_student_id": "student-001",
        "oral_exam_id": "exam-1",
        "oral_exam_question": _question(),
        "oral_exam_answer_text": "draft",
        "oral_exam_grading": _grading(),
        "oral_exam_progress": _progress(),
        "oral_exam_final_report": None,
        "oral_exam_mastery": {"concepts": []},
        "oral_exam_transcription_language": "en",
        "oral_exam_answer_editor_1": "draft",
        "oral_exam_confirmed_1": True,
    }

    reset_oral_exam_state(session)

    assert session["thread_id"] == "thread-1"
    assert session["messages"] == [
        {"role": "user", "content": "Existing chat"}
    ]
    assert session["chat_threads"] == [
        {"thread_id": "thread-1", "title": "Existing chat"}
    ]
    assert session["oral_exam_id"] is None
    assert session["oral_exam_student_id"] == ""
    assert session["oral_exam_question"] is None
    assert session["oral_exam_mastery"] is None
    assert "oral_exam_answer_editor_1" not in session
    assert "oral_exam_confirmed_1" not in session


def test_question_audio_request_uses_server_known_question_without_text_body() -> None:
    wav_audio = pcm_to_wav(b"\x00\x00" * 40)
    requests: list[httpx.Request] = []

    def synthesized(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            content=wav_audio,
            headers={
                "content-type": "audio/wav",
                "x-coursepilot-question-number": "1",
            },
        )

    with httpx.Client(transport=httpx.MockTransport(synthesized)) as client:
        result = synthesize_question_audio(
            client,
            api_url="http://127.0.0.1:8000",
            exam_id="exam-1",
            question_number=1,
        )

    assert result == wav_audio
    assert len(requests) == 1
    assert requests[0].method == "POST"
    assert requests[0].url.path == "/oral-exams/exam-1/questions/1/speech"
    assert requests[0].content == b""


def test_question_audio_is_bound_to_exact_question_and_new_question_clears_it() -> None:
    session: dict[str, Any] = {}
    initialize_oral_exam_state(session)
    first = _question(number=1)
    second = {
        **_question(number=2),
        "question_text": "How does max pooling choose a value?",
    }
    wav_audio = pcm_to_wav(b"\x01\x00" * 40)
    set_current_exam_question(session, first)
    store_question_audio(
        session,
        exam_id="exam-1",
        question=first,
        wav_audio=wav_audio,
    )

    assert get_question_audio(
        session,
        exam_id="exam-1",
        question=first,
    ) == wav_audio
    assert get_question_audio(
        session,
        exam_id="another-exam",
        question=first,
    ) is None

    set_current_exam_question(session, second)

    assert session["oral_exam_question"] == second
    assert session["oral_exam_question_audio"] is None
    assert session["oral_exam_question_audio_identity"] is None


def test_oral_exam_frontend_requests_tts_only_inside_explicit_button_branch() -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "oral_exam_app.py"
    tree = ast.parse(entrypoint.read_text(encoding="utf-8"))
    speech_calls = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "synthesize_question_audio"
    ]
    button_branches = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and any(
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "st"
            and call.func.attr == "button"
            and call.args
            and isinstance(call.args[0], ast.Constant)
            and call.args[0].value == "🔊 Read question aloud"
            for call in ast.walk(node.test)
        )
    ]

    assert len(speech_calls) == 1
    assert len(button_branches) == 1
    assert speech_calls[0] in list(ast.walk(button_branches[0]))


def test_question_audio_api_error_is_safe_and_keeps_written_path_available() -> None:
    def failed(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"detail": "private provider response and credential"},
        )

    with httpx.Client(transport=httpx.MockTransport(failed)) as client:
        with pytest.raises(OralExamApiUnavailable) as raised:
            synthesize_question_audio(
                client,
                api_url="http://127.0.0.1:8000",
                exam_id="exam-1",
                question_number=1,
            )

    message = str(raised.value)
    assert "written question" in message
    assert "provider" not in message.casefold()
    assert "credential" not in message.casefold()


def test_student_mastery_client_keeps_only_safe_projection_fields() -> None:
    requests: list[httpx.Request] = []

    def mastery_response(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(
            200,
            json={
                "student_id": "student-001",
                "concepts": [
                    {
                        "concept": "pooling spatial dimensions",
                        "mastery_estimate": 0.5,
                        "status": "DEVELOPING",
                        "observation_count": 2,
                        "last_assessed_at": "2026-08-08T10:00:00+00:00",
                        "recovered": True,
                        "misconception_count": 1,
                        "raw_events": "must not reach the UI",
                    }
                ],
                "database_path": "must not reach the UI",
            },
        )

    with httpx.Client(transport=httpx.MockTransport(mastery_response)) as client:
        parsed = get_student_mastery(
            client,
            api_url="http://127.0.0.1:8000",
            student_id="student-001",
        )

    assert requests[0].url.path == "/students/student-001/mastery"
    assert parsed == parse_student_mastery_response(
        {
            "student_id": "student-001",
            "concepts": [
                {
                    "concept": "pooling spatial dimensions",
                    "mastery_estimate": 0.5,
                    "status": "DEVELOPING",
                    "observation_count": 2,
                    "last_assessed_at": "2026-08-08T10:00:00+00:00",
                    "recovered": True,
                    "misconception_count": 1,
                }
            ],
        }
    )
    assert "raw_events" not in repr(parsed)
    assert "database_path" not in repr(parsed)
