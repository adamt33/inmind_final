"""Explicit Streamlit workflow tests for the disabled-by-default Exam Generator."""

from __future__ import annotations

import json
from pathlib import Path
from uuid import uuid4

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from app.streamlit_client import (
    DEFAULT_API_URL,
    build_exam_request,
    download_exam_pdf,
    fetch_exam_answer_key,
    fetch_exam_capabilities,
    generate_exam,
)


def _student_exam(exam_id: str, *, question_count: int = 1) -> dict:
    return {
        "exam_id": exam_id,
        "title": "Signals exam",
        "course": "Signals and Systems",
        "topics": ["convolution"],
        "instructions": ["Answer every question."],
        "duration_minutes": 60,
        "total_marks": question_count * 10,
        "questions": [
            {
                "question_id": f"Q{index}",
                "question_type": "conceptual",
                "difficulty": "introductory",
                "prompt": f"Explain convolution concept {index}.",
                "marks": 10,
                "options": [],
                "provided_formulas_data": [],
            }
            for index in range(1, question_count + 1)
        ],
    }


def _answer_key(exam_id: str, *, question_count: int = 1) -> dict:
    return {
        "exam_id": exam_id,
        "title": "Signals exam answer key",
        "course": "Signals and Systems",
        "total_marks": question_count * 10,
        "solutions": [
            {
                "question_id": f"Q{index}",
                "final_answer": f"Validated result {index}.",
                "worked_steps": ["Apply the lecture definition."],
                "mark_allocation": ["10 marks for a complete result."],
                "misconceptions_or_checks": [],
                "citations": [
                    {
                        "source_id": "SRC-1",
                        "course": "Signals and Systems",
                        "document_id": "doc-1",
                        "filename": "lecture.pdf",
                        "citation_unit": "page",
                        "unit_number": 1,
                        "page_number": 1,
                    }
                ],
                "correct_option_id": None,
                "assumptions": [],
                "limitations": [],
            }
            for index in range(1, question_count + 1)
        ],
    }


def test_exam_client_builds_strict_explicit_request() -> None:
    payload = build_exam_request(
        thread_id="signals-thread",
        course="Signals and Systems",
        topics=[" Z-transform ", "sampling"],
        question_count=3,
        difficulty="mixed",
        question_types=["calculation", "derivation"],
        duration_minutes=60,
        total_marks=100,
        past_exam_style=True,
        assignment_style=True,
    )
    assert payload == {
        "thread_id": "signals-thread",
        "course": "Signals and Systems",
        "topics": ["Z-transform", "sampling"],
        "question_count": 3,
        "difficulty": "mixed",
        "question_types": ["calculation", "derivation"],
        "duration_minutes": 60,
        "total_marks": 100,
        "past_exam_style": True,
        "assignment_style": True,
    }
    with pytest.raises(ValueError):
        build_exam_request(**{**payload, "course": "Unknown Course"})


def test_exam_client_capabilities_generation_and_separate_downloads() -> None:
    exam_id = str(uuid4())
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": True,
                    "course": "Signals and Systems",
                    "selection": "explicit_exam_ui_mode",
                    "question_types": ["conceptual"],
                    "conditional_question_types": [],
                    "difficulties": ["introductory"],
                    "past_exam_style_available": True,
                    "assignment_style_available": True,
                    "generator_status": "configured",
                },
            )
        if request.method == "POST" and request.url.path == "/v1/exams":
            payload = json.loads(request.content)
            return httpx.Response(
                201,
                json={
                    "exam": {
                        "exam_id": exam_id,
                        "thread_id": payload["thread_id"],
                        "course": "Signals and Systems",
                        "title": "Signals exam",
                        "question_count": 1,
                        "total_marks": 10,
                        "duration_minutes": 30,
                        "student_filename": "student.pdf",
                        "answer_key_filename": "answer-key.pdf",
                        "status": "completed",
                    },
                    "student_exam": _student_exam(exam_id),
                    "pdf_availability": {
                        "student": "not_requested",
                        "answer_key": "not_requested",
                    },
                    "activity": [],
                },
            )
        if request.url.path.endswith("/answer-key"):
            return httpx.Response(
                200,
                json={
                    "exam": {
                        "exam_id": exam_id,
                        "thread_id": "signals-thread",
                        "course": "Signals and Systems",
                        "title": "Signals exam",
                        "question_count": 1,
                        "total_marks": 10,
                        "duration_minutes": 30,
                        "student_filename": "student.pdf",
                        "answer_key_filename": "answer-key.pdf",
                        "status": "completed",
                    },
                    "answer_key": _answer_key(exam_id),
                    "pdf_availability": {
                        "student": "not_requested",
                        "answer_key": "not_requested",
                    },
                },
            )
        if request.url.path.endswith("/student.pdf"):
            return httpx.Response(200, content=b"%PDF-student", headers={"content-type": "application/pdf"})
        if request.url.path.endswith("/answer-key.pdf"):
            return httpx.Response(200, content=b"%PDF-key", headers={"content-type": "application/pdf"})
        raise AssertionError(request.url.path)

    payload = build_exam_request(
        thread_id="signals-thread",
        course="Signals and Systems",
        topics=["sampling"],
        question_count=1,
        difficulty="introductory",
        question_types=["conceptual"],
        duration_minutes=30,
        total_marks=10,
        past_exam_style=False,
        assignment_style=True,
    )
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        assert fetch_exam_capabilities(client, api_url=DEFAULT_API_URL)["enabled"]
        generated = generate_exam(client, api_url=DEFAULT_API_URL, payload=payload)
        protected = fetch_exam_answer_key(
            client,
            api_url=DEFAULT_API_URL,
            exam_id=exam_id,
            thread_id="signals-thread",
        )
        student = download_exam_pdf(
            client,
            api_url=DEFAULT_API_URL,
            exam_id=exam_id,
            thread_id="signals-thread",
            kind="student",
        )
        key = download_exam_pdf(
            client,
            api_url=DEFAULT_API_URL,
            exam_id=exam_id,
            thread_id="signals-thread",
            kind="answer-key",
        )
    assert student != key
    assert generated["student_exam"]["exam_id"] == exam_id
    assert "answer_key" not in generated
    assert protected["answer_key"]["solutions"][0]["final_answer"]
    assert calls == [
        ("GET", "/v1/exams/capabilities"),
        ("POST", "/v1/exams"),
        ("GET", f"/v1/exams/{exam_id}/answer-key"),
        ("GET", f"/v1/exams/{exam_id}/student.pdf"),
        ("GET", f"/v1/exams/{exam_id}/answer-key.pdf"),
    ]


def test_streamlit_exam_workflow_is_hidden_when_backend_capability_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client = httpx.Client
    capability_calls = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal capability_calls
        if request.url.path == "/courses":
            return httpx.Response(200, json={"courses": [{"name": "Signals and Systems"}]})
        if request.url.path == "/threads":
            if request.method == "GET":
                return httpx.Response(200, json={"threads": []})
            return httpx.Response(
                201,
                json={
                    "thread_id": "signals-thread",
                    "title": "Signals chat",
                    "active_course": "Signals and Systems",
                    "created_at": "2026-08-13T00:00:00+00:00",
                    "updated_at": "2026-08-13T00:00:00+00:00",
                },
            )
        if request.url.path == "/v1/exams/capabilities":
            capability_calls += 1
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "course": "Signals and Systems",
                    "selection": "explicit_exam_ui_mode",
                    "question_types": ["conceptual", "calculation"],
                    "conditional_question_types": [],
                    "difficulties": ["introductory", "intermediate", "advanced", "mixed"],
                    "past_exam_style_available": True,
                    "assignment_style_available": True,
                    "generator_status": "disabled",
                },
            )
        raise AssertionError(request.url.path)

    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", factory)
    app = AppTest.from_file(str(Path("streamlit_app.py").resolve()), default_timeout=10)
    app.run()
    next(item for item in app.selectbox if item.label == "Course").select(
        "Signals and Systems"
    )
    next(item for item in app.button if item.label == "Start course chat").click().run()
    assert "Generate Exam" not in {item.label for item in app.get("expander")}
    assert capability_calls == 1
    assert app.chat_input[0].disabled is False


def test_streamlit_explicit_signals_workflow_generates_separate_downloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The backend capability response is authoritative; the Streamlit process
    # must not require a duplicate environment flag.
    monkeypatch.delenv("EXAM_GENERATOR_ENABLED", raising=False)
    real_client = httpx.Client
    exam_id = str(uuid4())
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request.url.path)
        if request.url.path == "/courses":
            return httpx.Response(200, json={"courses": [{"name": "Signals and Systems"}]})
        if request.url.path == "/threads":
            if request.method == "GET":
                return httpx.Response(200, json={"threads": []})
            return httpx.Response(
                201,
                json={
                    "thread_id": "signals-thread",
                    "title": "Signals chat",
                    "active_course": "Signals and Systems",
                    "created_at": "2026-08-13T00:00:00+00:00",
                    "updated_at": "2026-08-13T00:00:00+00:00",
                },
            )
        if request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": True,
                    "course": "Signals and Systems",
                    "selection": "explicit_exam_ui_mode",
                    "question_types": ["conceptual", "calculation"],
                    "conditional_question_types": [],
                    "difficulties": ["introductory", "intermediate", "advanced", "mixed"],
                    "past_exam_style_available": True,
                    "assignment_style_available": True,
                    "generator_status": "configured",
                },
            )
        if request.method == "POST" and request.url.path == "/v1/exams":
            return httpx.Response(
                201,
                json={
                    "exam": {
                        "exam_id": exam_id,
                        "thread_id": "signals-thread",
                        "course": "Signals and Systems",
                        "title": "Signals exam",
                        "question_count": 3,
                        "total_marks": 30,
                        "duration_minutes": 60,
                        "student_filename": "student.pdf",
                        "answer_key_filename": "answer-key.pdf",
                        "status": "completed",
                    },
                    "student_exam": _student_exam(exam_id, question_count=3),
                    "pdf_availability": {
                        "student": "not_requested",
                        "answer_key": "not_requested",
                    },
                    "activity": [],
                },
            )
        if request.url.path.endswith("/answer-key"):
            return httpx.Response(
                200,
                json={
                    "exam": {
                        "exam_id": exam_id,
                        "thread_id": "signals-thread",
                        "course": "Signals and Systems",
                        "title": "Signals exam",
                        "question_count": 3,
                        "total_marks": 30,
                        "duration_minutes": 60,
                        "student_filename": "student.pdf",
                        "answer_key_filename": "answer-key.pdf",
                        "status": "completed",
                    },
                    "answer_key": _answer_key(exam_id, question_count=3),
                    "pdf_availability": {
                        "student": "not_requested",
                        "answer_key": "not_requested",
                    },
                },
            )
        if request.url.path.endswith("/student.pdf"):
            return httpx.Response(200, content=b"%PDF-student", headers={"content-type": "application/pdf"})
        if request.url.path.endswith("/answer-key.pdf"):
            return httpx.Response(200, content=b"%PDF-key", headers={"content-type": "application/pdf"})
        raise AssertionError(request.url.path)

    transport = httpx.MockTransport(handler)

    def factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", factory)
    app = AppTest.from_file(str(Path("streamlit_app.py").resolve()), default_timeout=10)
    app.run()
    next(item for item in app.selectbox if item.label == "Course").select(
        "Signals and Systems"
    )
    next(item for item in app.button if item.label == "Start course chat").click().run()
    assert "Generate Exam" in {item.label for item in app.get("expander")}
    next(item for item in app.text_input if item.label == "Exam topics").input(
        "convolution"
    )
    next(item for item in app.button if item.label == "Generate Exam").click().run()
    assert "/v1/exams" in calls
    stored = app.session_state["exam_artifacts_by_thread"]["signals-thread"]
    assert stored["student_exam"]["exam_id"] == exam_id
    assert stored["answer_key"] is None
    assert calls.count("/v1/exams") == 1
    assert not any(path.endswith(".pdf") for path in calls)
    assert "Reveal answer key" in {item.label for item in app.button}
    assert len(app.get("download_button")) == 1
    initial_markdown = "\n".join(item.value for item in app.markdown)
    assert initial_markdown.count("# Signals exam") == 1
    assert "Validated result" not in initial_markdown
    next(item for item in app.button if item.label == "Reveal answer key").click().run()
    assert calls.count(f"/v1/exams/{exam_id}/answer-key") == 1
    assert calls.count("/v1/exams") == 1
    assert "Hide answer key" in {item.label for item in app.button}
    assert len(app.get("download_button")) == 2
    assert "Validated result" in "\n".join(item.value for item in app.markdown)
    next(item for item in app.button if item.label == "Hide answer key").click().run()
    assert "Reveal answer key" in {item.label for item in app.button}
    assert "Hide answer key" not in {item.label for item in app.button}
    assert len(app.get("download_button")) == 1
    assert "Validated result" not in "\n".join(
        item.value for item in app.markdown
    )
    assert app.chat_input[0].disabled is False
