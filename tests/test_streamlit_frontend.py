"""Focused pure-helper tests for the Streamlit CoursePilot client."""

from __future__ import annotations

import ast
import httpx
import importlib
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from app.streamlit_client import (
    CourseCatalogUnavailable,
    DEFAULT_API_URL,
    SpeechTranscriptionUnavailable,
    ThreadHistoryUnavailable,
    ThreadListUnavailable,
    build_chat_payload,
    classify_booking_approval_text,
    create_course_thread,
    fetch_chat_threads,
    fetch_course_catalog,
    fetch_thread_history,
    fetch_thread_snapshot,
    format_activity_event,
    format_citation,
    get_api_url,
    pending_booking_approval_for_thread,
    parse_chat_response,
    remember_pending_booking_approval,
    remember_chat_thread,
    resolve_pending_booking_approval,
    restore_chat_thread,
    sanitize_activity,
    start_new_chat,
    transcribe_wav_audio,
    voice_submission_requested,
)


def test_course_catalog_and_thread_creation_use_backend_contract() -> None:
    requests: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requests.append((request.method, request.url.path))
        if request.url.path == "/courses":
            return httpx.Response(
                200,
                json={
                    "courses": [
                        {"name": "Deep Learning"},
                        {"name": "Signals and Systems"},
                    ]
                },
            )
        if request.url.path == "/threads":
            return httpx.Response(
                201,
                json={
                    "thread_id": "new-course-thread",
                    "title": "Signals and Systems chat",
                    "active_course": "Signals and Systems",
                    "created_at": "2026-08-13T10:00:00+00:00",
                    "updated_at": "2026-08-13T10:00:00+00:00",
                },
            )
        raise AssertionError(request.url.path)

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        courses = fetch_course_catalog(client, api_url=DEFAULT_API_URL)
        thread = create_course_thread(
            client,
            api_url=DEFAULT_API_URL,
            course="Signals and Systems",
        )

    assert courses == ["Deep Learning", "Signals and Systems"]
    assert thread == {
        "thread_id": "new-course-thread",
        "active_course": "Signals and Systems",
    }
    assert requests == [("GET", "/courses"), ("POST", "/threads")]


def test_invalid_public_course_catalog_fails_safely() -> None:
    with httpx.Client(
        transport=httpx.MockTransport(
            lambda _: httpx.Response(200, json={"documents": ["private"]})
        )
    ) as client:
        with pytest.raises(CourseCatalogUnavailable):
            fetch_course_catalog(client, api_url=DEFAULT_API_URL)


def test_streamlit_requires_backend_course_before_chat_and_new_chat_resets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client = httpx.Client
    created: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200,
                json={
                    "courses": [
                        {"name": "Deep Learning"},
                        {"name": "Signals and Systems"},
                    ]
                },
            )
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "course": "Deep Learning",
                    "selection": "explicit_exam_ui_mode",
                },
            )
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "generator_status": "disabled",
                    "course": "Signals and Systems",
                    "selection": "explicit_exam_ui_mode",
                },
            )
        if request.method == "POST" and request.url.path == "/threads":
            course = __import__("json").loads(request.content)["course"]
            created.append(course)
            return httpx.Response(
                201,
                json={
                    "thread_id": f"course-thread-{len(created)}",
                    "title": f"{course} chat",
                    "active_course": course,
                    "created_at": "2026-08-13T10:00:00+00:00",
                    "updated_at": "2026-08-13T10:00:00+00:00",
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    transport = httpx.MockTransport(handler)

    def client_factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.run()

    assert app.chat_input[0].disabled is True
    assert app.chat_input[0].placeholder == "Select a course to begin"
    assert app.get("audio_input")[0].disabled is True
    assert next(
        item for item in app.button if item.label == "Transcribe recording"
    ).disabled is True
    assert "Course (optional)" not in {item.label for item in app.text_input}
    selector = next(item for item in app.selectbox if item.label == "Course")
    assert selector.options == ["Select one course", "Deep Learning", "Signals and Systems"]

    selector.select("Signals and Systems")
    next(item for item in app.button if item.label == "Start course chat").click().run()

    assert created == ["Signals and Systems"]
    assert app.session_state["active_course"] == "Signals and Systems"
    assert app.session_state["course_status"] == "valid"
    assert app.chat_input[0].disabled is False
    assert app.get("audio_input")[0].disabled is False
    assert any("Active course: Signals and Systems" in item.value for item in app.success)

    next(item for item in app.button if item.label == "New Chat").click().run()

    assert app.session_state["thread_id"] is None
    assert app.session_state["active_course"] is None
    assert app.chat_input[0].disabled is True


def test_streamlit_confirmed_course_change_creates_new_thread_and_preserves_old(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    real_client = httpx.Client
    created: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200,
                json={
                    "courses": [
                        {"name": "Deep Learning"},
                        {"name": "Signals and Systems"},
                    ]
                },
            )
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "POST" and request.url.path == "/threads":
            course = __import__("json").loads(request.content)["course"]
            thread_id = f"thread-{len(created) + 1}"
            created.append((thread_id, course))
            return httpx.Response(
                201,
                json={
                    "thread_id": thread_id,
                    "title": f"{course} chat",
                    "active_course": course,
                    "created_at": "2026-08-13T10:00:00+00:00",
                    "updated_at": "2026-08-13T10:00:00+00:00",
                },
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    transport = httpx.MockTransport(handler)

    def client_factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.run()
    next(item for item in app.selectbox if item.label == "Course").select(
        "Signals and Systems"
    )
    next(item for item in app.button if item.label == "Start course chat").click().run()
    old_thread = app.session_state["thread_id"]

    next(item for item in app.button if item.label == "Change course").click().run()
    next(item for item in app.selectbox if item.label == "New course").select(
        "Deep Learning"
    )
    next(item for item in app.button if item.label == "Confirm new course").click().run()

    assert created == [
        ("thread-1", "Signals and Systems"),
        ("thread-2", "Deep Learning"),
    ]
    assert old_thread == "thread-1"
    assert app.session_state["thread_id"] == "thread-2"
    assert app.session_state["active_course"] == "Deep Learning"
    assert app.session_state["course_status"] == "valid"


def _booking_workflow(status: str = "approval_required") -> dict[str, object]:
    return {
        "tutor_display_name": "Tutor Ada",
        "course": "Deep Learning",
        "topic": "CNN pooling",
        "start_time": "2026-08-10T14:00:00+00:00",
        "end_time": "2026-08-10T15:00:00+00:00",
        "timezone": "Asia/Beirut",
        "confirmation_email": "student@example.test",
        "status": status,
        "email_delivery_status": "not_sent",
    }


def _chat_result(
    *,
    status: str,
    approval_required: bool = False,
) -> dict[str, object]:
    return {
        "thread_id": "booking-thread",
        "answer": (
            "Review and confirm the booking."
            if approval_required
            else "Booking decision applied."
        ),
        "citations": [],
        "activity": [],
        "status": status,
        "booking_workflow": _booking_workflow(status),
        "approval_required": approval_required,
    }


def _booking_app(
    monkeypatch: pytest.MonkeyPatch,
    *,
    resume_failure_count: int = 0,
) -> tuple[AppTest, dict[str, object]]:
    real_client = httpx.Client
    calls: dict[str, object] = {"chat": [], "resume": [], "failures": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200,
                json={"courses": [{"name": "Deep Learning"}]},
            )
        if request.method == "POST" and request.url.path == "/threads":
            return httpx.Response(
                201,
                json={
                    "thread_id": "booking-thread",
                    "title": "Deep Learning chat",
                    "active_course": "Deep Learning",
                    "created_at": "2026-08-13T10:00:00+00:00",
                    "updated_at": "2026-08-13T10:00:00+00:00",
                },
            )
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "course": "Deep Learning",
                    "selection": "explicit_exam_ui_mode",
                },
            )
        if request.method == "POST" and request.url.path == "/chat":
            chat_calls = calls["chat"]
            assert isinstance(chat_calls, list)
            chat_calls.append(__import__("json").loads(request.content))
            if len(chat_calls) > 1:
                return httpx.Response(
                    200,
                    json={
                        "thread_id": "booking-thread",
                        "answer": "Pooling reduces spatial dimensions.",
                        "citations": [],
                        "activity": [],
                        "status": "answered",
                        "approval_required": False,
                    },
                )
            return httpx.Response(
                200,
                json=_chat_result(
                    status="approval_required",
                    approval_required=True,
                ),
            )
        if request.method == "POST" and request.url.path == "/chat/booking-resume":
            body = __import__("json").loads(request.content)
            resume_calls = calls["resume"]
            assert isinstance(resume_calls, list)
            resume_calls.append(body)
            if int(calls["failures"]) < resume_failure_count:
                calls["failures"] = int(calls["failures"]) + 1
                return httpx.Response(503, json={"detail": "safe failure"})
            decision = body["decision"]
            return httpx.Response(
                200,
                json=_chat_result(
                    status=(
                        "booking_cancelled"
                        if decision == "cancel"
                        else "booking_confirmed"
                    ),
                ),
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    transport = httpx.MockTransport(handler)

    def client_factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.run()
    next(item for item in app.selectbox if item.label == "Course").select(
        "Deep Learning"
    )
    next(item for item in app.button if item.label == "Start course chat").click().run()
    return app, calls


def _chat_only_scheduling_app(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[AppTest, dict[str, list[dict[str, object]]]]:
    """Run the real Streamlit entrypoint against one deterministic chat flow."""

    real_client = httpx.Client
    calls: dict[str, list[dict[str, object]]] = {"chat": [], "resume": []}
    workflow = _booking_workflow("pending_confirmation")
    slot = {
        "number": 1,
        "slot_id": "slot-1",
        "start_time": "2026-08-10T17:00:00+03:00",
        "end_time": "2026-08-10T17:45:00+03:00",
        "timezone": "Asia/Beirut",
        "status": "available",
    }

    def chat_response(answer: str, **extra: object) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "thread_id": "schedule-thread",
                "answer": answer,
                "citations": [],
                "activity": [],
                "status": "answered",
                "approval_required": False,
                **extra,
            },
        )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "GET" and request.url.path == "/courses":
            return httpx.Response(
                200,
                json={"courses": [{"name": "Signals and Systems"}]},
            )
        if request.method == "POST" and request.url.path == "/threads":
            return httpx.Response(
                201,
                json={
                    "thread_id": "schedule-thread",
                    "title": "Signals and Systems chat",
                    "active_course": "Signals and Systems",
                    "created_at": "2026-08-13T10:00:00+00:00",
                    "updated_at": "2026-08-13T10:00:00+00:00",
                },
            )
        if request.method == "GET" and request.url.path == "/threads":
            return httpx.Response(200, json={"threads": []})
        if request.method == "GET" and request.url.path == "/v1/exams/capabilities":
            return httpx.Response(
                200,
                json={
                    "enabled": False,
                    "generator_status": "disabled",
                    "course": "Signals and Systems",
                    "selection": "explicit_exam_ui_mode",
                },
            )
        if request.method == "POST" and request.url.path == "/chat":
            body = __import__("json").loads(request.content)
            calls["chat"].append(body)
            prompt = body["message"]
            if prompt.startswith("Find me a tutor"):
                return chat_response(
                    "**Tutoring options**\n\n"
                    "- **Tutor Kappa** \N{EM DASH} Signals and Systems tutor\n"
                    "  - Course/topic: Signals and Systems / Z-transform\n"
                    "  - Duration: 45 minutes",
                    tutor_options=[
                        {
                            "tutor_display_name": "Tutor Kappa",
                            "synthetic_identity": True,
                            "tutor_specialism": "Signals and Systems tutor",
                            "supported_course": "Signals and Systems",
                            "supported_topic": "Z-transform",
                            "proposed_duration_minutes": 45,
                            "tutoring_mode": "unspecified",
                            "availability_status": "placeholder_unconfirmed",
                            "availability_description": "Scheduling required",
                            "timezone": "Asia/Beirut",
                            "match_reasons": ["Course/topic match"],
                        }
                    ],
                )
            if prompt == "Show me available times next week.":
                return chat_response(
                    "**Available tutoring slots**\n"
                    "- Slot 1: 2026-08-10 17:00\N{EN DASH}17:45 Asia/Beirut",
                    available_slots=[slot],
                )
            if prompt == "Slot 1 seems good.":
                return chat_response(
                    "What email address should receive the confirmation?"
                )
            if prompt == "student@example.com":
                return chat_response(
                    "**Booking proposal**\n"
                    "- Tutor: Tutor Kappa\n"
                    "- Time: 10 August 2026, 17:00\N{EN DASH}17:45 Asia/Beirut\n\n"
                    "Type confirm to book this session, or cancel to stop.",
                    status="approval_required",
                    approval_required=True,
                    booking_workflow=workflow,
                )
            raise AssertionError(f"Unexpected chat prompt: {prompt}")
        if request.method == "POST" and request.url.path == "/chat/booking-resume":
            body = __import__("json").loads(request.content)
            calls["resume"].append(body)
            return chat_response(
                "Booked: 10 August 2026, 17:00\N{EN DASH}17:45 Asia/Beirut. "
                "A confirmation email was sent to student@example.com.",
                status="answered",
            )
        raise AssertionError(f"Unexpected request: {request.method} {request.url.path}")

    transport = httpx.MockTransport(handler)

    def client_factory(*args, **kwargs):
        kwargs.pop("transport", None)
        return real_client(*args, transport=transport, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "streamlit_app.py"),
        default_timeout=10,
    )
    app.run()
    next(item for item in app.selectbox if item.label == "Course").select(
        "Signals and Systems"
    )
    next(item for item in app.button if item.label == "Start course chat").click().run()
    return app, calls


def test_streamlit_chat_only_scheduling_renders_each_stage_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, calls = _chat_only_scheduling_app(monkeypatch)
    prompts = (
        "Find me a tutor for Z-transform.",
        "Show me available times next week.",
        "Slot 1 seems good.",
        "student@example.com",
    )
    for prompt in prompts:
        app.chat_input[0].set_value(prompt).run()

    app.run()
    markdown = "\n".join(item.value for item in app.markdown)
    labels = {button.label for button in app.button}
    assert markdown.count("**Tutor Kappa**") == 1
    assert markdown.count("**Available tutoring slots**") == 1
    assert markdown.count("**Booking proposal**") == 1
    assert app.chat_input[0].placeholder == "Type confirm or cancel"
    assert "Choose a tutoring slot" not in {
        item.label for item in app.selectbox
    }
    assert "Confirmation email" not in {
        item.label for item in app.text_input
    }
    assert {
        "Propose selected slot",
        "Change booking",
        "Cancel booked session",
    }.isdisjoint(labels)

    app.chat_input[0].set_value("confirm").run()
    app.run()
    final_markdown = "\n".join(item.value for item in app.markdown)
    assert calls["resume"] == [
        {"thread_id": "schedule-thread", "decision": "confirm"}
    ]
    assert final_markdown.count("**Tutor Kappa**") == 1
    assert final_markdown.count("**Available tutoring slots**") == 1
    assert final_markdown.count("**Booking proposal**") == 1
    assert final_markdown.count("Booked: 10 August 2026") == 1


@pytest.mark.parametrize(
    ("phrase", "expected"),
    [
        ("confirm", "confirm"),
        ("YES", "confirm"),
        ("  yes,   confirm  ", "confirm"),
        ("book it", "confirm"),
        ("proceed", "confirm"),
        ("confirm booking", "confirm"),
        ("cancel", "cancel"),
        ("NO", "cancel"),
        (" no,   cancel ", "cancel"),
        ("stop", "cancel"),
        ("do not book", "cancel"),
        ("cancel booking", "cancel"),
        ("maybe", "ambiguous"),
        ("I think so", "ambiguous"),
        ("confirm something else", "ambiguous"),
        ("yes, but change the time", "ambiguous"),
        ("What does pooling do?", "academic"),
    ],
)
def test_booking_approval_text_uses_exact_normalized_rules(
    phrase: str,
    expected: str,
) -> None:
    assert classify_booking_approval_text(phrase) == expected


def test_streamlit_entrypoint_client_imports_exist() -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    tree = ast.parse(entrypoint.read_text(encoding="utf-8"))
    imported_names = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and node.module == "app.streamlit_client"
        for alias in node.names
    }
    client_module = importlib.import_module("app.streamlit_client")

    assert imported_names
    assert {
        name for name in imported_names if not hasattr(client_module, name)
    } == set()


def test_streamlit_uses_builtin_audio_input_with_explicit_submit() -> None:
    entrypoint = Path(__file__).resolve().parents[1] / "streamlit_app.py"
    tree = ast.parse(entrypoint.read_text(encoding="utf-8"))
    calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
    audio_calls = [
        node
        for node in calls
        if isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "st"
        and node.func.attr == "audio_input"
    ]
    button_labels = {
        node.args[0].value
        for node in calls
        if isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "st"
        and node.func.attr == "button"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    }
    speech_language_selectors = [
        node
        for node in calls
        if isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "st"
        and node.func.attr == "selectbox"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and node.args[0].value == "Speech language"
    ]

    assert len(audio_calls) == 1
    assert any(
        keyword.arg == "sample_rate"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value == 16_000
        for keyword in audio_calls[0].keywords
    )
    assert "Send voice question" in button_labels
    assert len(speech_language_selectors) == 1
    selector = speech_language_selectors[0]
    assert isinstance(selector.args[1], (ast.Tuple, ast.List))
    assert [item.value for item in selector.args[1].elts] == [
        "Auto",
        "English",
        "Arabic",
    ]
    assert any(
        keyword.arg == "index"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value == 0
        for keyword in selector.keywords
    )


def test_frontend_api_configuration_defaults_and_validates(monkeypatch) -> None:
    monkeypatch.delenv("COURSEPILOT_API_URL", raising=False)
    assert get_api_url() == DEFAULT_API_URL
    monkeypatch.setenv("COURSEPILOT_API_URL", "http://localhost:9000/")
    assert get_api_url() == "http://localhost:9000"
    with pytest.raises(ValueError, match="safe HTTP"):
        get_api_url("http://user:password@localhost:8000")


def test_citation_formatter_keeps_user_fields_and_strips_paths() -> None:
    assert format_citation(
        {
            "filename": "C:\\private\\lectures\\CNN.pdf",
            "citation_unit": "slide",
            "unit_number": 71,
            "collection_name": "internal-collection",
            "retrieval_score": 0.99,
        }
    ) == "CNN.pdf — Slide 71"
    assert format_citation({"filename": "/private/L10.pdf", "page_number": 42}) == (
        "L10.pdf — Page 42"
    )


def test_chat_response_parser_keeps_only_safe_display_data() -> None:
    parsed = parse_chat_response(
        {
            "thread_id": "thread-1",
            "answer": "Grounded answer [S1].",
            "status": "answered",
            "citations": [
                {
                    "filename": "lecture.pdf",
                    "citation_unit": "page",
                    "unit_number": 4,
                    "embedding_model": "internal-model",
                    "score": 0.9,
                }
            ],
            "activity": [
                {
                    "type": "tool",
                    "name": "retrieve_course_evidence",
                    "status": "completed",
                    "result_count": 3,
                    "raw_result": "private evidence",
                    "api_key": "secret-value",
                }
            ],
            "graph_state": {"reasoning": "private"},
        }
    )

    assert parsed == {
        "thread_id": "thread-1",
        "answer": "Grounded answer [S1].",
        "citations": ["lecture.pdf — Page 4"],
        "activity": [
            {
                "type": "tool",
                "name": "retrieve_course_evidence",
                "status": "completed",
                "result_count": 3,
            }
        ],
            "status": "answered",
            "evidence_mode": "text",
            "visual_units_used": 0,
            "tutor_options": [],
        "available_slots": [],
        "booking_workflow": None,
        "booking_result": None,
        "approval_required": False,
        "session_plan": None,
        "concept_explanation": None,
        "exercise_set": None,
    }
    assert "private" not in repr(parsed)
    assert "secret-value" not in repr(parsed)


def test_new_chat_preserves_previous_thread_entries() -> None:
    session = {
        "thread_id": "thread-1",
        "messages": [{"role": "user", "content": "Explain CNNs."}],
        "chat_threads": [
            {"thread_id": "thread-1", "title": "Explain CNNs."}
        ],
    }

    start_new_chat(session)

    assert session["thread_id"] is None
    assert session["messages"] == []
    assert session["chat_threads"] == [
        {"thread_id": "thread-1", "title": "Explain CNNs."}
    ]


def test_pending_booking_ui_state_is_safe_per_thread_and_survives_new_chat() -> None:
    session: dict[str, object] = {
        "thread_id": "booking-thread",
        "messages": [],
        "chat_threads": [],
    }
    response = _chat_result(
        status="approval_required",
        approval_required=True,
    )
    response["raw_interrupt"] = {"provider_event_id": "must-not-leak"}

    pending = remember_pending_booking_approval(session, response=response)
    start_new_chat(session)

    assert pending == {
        "thread_id": "booking-thread",
        "action": "booking_confirmation",
        "summary": _booking_workflow(),
        "state": "pending",
    }
    assert "raw_interrupt" not in repr(session)
    assert pending_booking_approval_for_thread(
        session,
        thread_id="booking-thread",
    ) == pending
    assert session["thread_id"] is None


def test_resolved_booking_ui_state_no_longer_renders_as_pending() -> None:
    session: dict[str, object] = {}
    remember_pending_booking_approval(
        session,
        response=_chat_result(
            status="approval_required",
            approval_required=True,
        ),
    )

    resolve_pending_booking_approval(session, thread_id="booking-thread")

    assert pending_booking_approval_for_thread(
        session,
        thread_id="booking-thread",
    ) is None


def test_restoring_thread_reactivates_its_session_pending_controls() -> None:
    session: dict[str, object] = {
        "thread_id": "other-thread",
        "messages": [],
    }
    remember_pending_booking_approval(
        session,
        response=_chat_result(
            status="approval_required",
            approval_required=True,
        ),
    )

    restore_chat_thread(
        session,
        thread_id="booking-thread",
        messages=[{"role": "assistant", "content": "Review booking."}],
    )

    assert pending_booking_approval_for_thread(
        session,
        thread_id=session["thread_id"],  # type: ignore[arg-type]
    ) is not None


@pytest.mark.parametrize("decision", ["confirm", "cancel"])
def test_streamlit_conversational_approval_survives_rerun_and_resumes_once(
    monkeypatch: pytest.MonkeyPatch,
    decision: str,
) -> None:
    app, calls = _booking_app(monkeypatch)

    app.chat_input[0].set_value("Book the selected tutor slot").run()
    app.run()  # the ordinary production rerun that previously lost controls

    button_labels = {button.label for button in app.button}
    assert len(app.exception) == 0
    assert "Confirm booking" not in button_labels
    assert "Cancel booking" not in button_labels
    assert app.chat_input[0].disabled is False
    assert app.chat_input[0].placeholder == "Type confirm or cancel"

    app.chat_input[0].set_value(decision).run()

    labels = {button.label for button in app.button}
    assert len(app.exception) == 0
    assert "Confirm booking" not in labels
    assert "Cancel booking" not in labels
    assert app.chat_input[0].disabled is False
    assert app.chat_input[0].placeholder == "Ask CoursePilot a question"
    assert calls["resume"] == [
        {"thread_id": "booking-thread", "decision": decision}
    ]
    assert len(calls["chat"]) == 1
    assert any(
        message.get("role") == "user" and message.get("content") == decision
        for message in app.session_state["messages"]
    )


def test_streamlit_safe_resume_failure_keeps_conversational_retry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, calls = _booking_app(monkeypatch, resume_failure_count=1)
    app.chat_input[0].set_value("Book the selected tutor slot").run()
    app.run()

    app.chat_input[0].set_value("cancel").run()

    labels = {button.label for button in app.button}
    assert len(app.exception) == 0
    assert "Confirm booking" not in labels
    assert "Cancel booking" not in labels
    assert app.chat_input[0].disabled is False
    assert app.chat_input[0].placeholder == "Type confirm or cancel"
    assert calls["resume"] == [
        {"thread_id": "booking-thread", "decision": "cancel"}
    ]

    app.chat_input[0].set_value("cancel").run()

    labels = {button.label for button in app.button}
    assert "Confirm booking" not in labels
    assert "Cancel booking" not in labels
    assert app.chat_input[0].disabled is False
    assert calls["resume"] == [
        {"thread_id": "booking-thread", "decision": "cancel"},
        {"thread_id": "booking-thread", "decision": "cancel"},
    ]


def test_streamlit_ambiguous_approval_never_resumes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, calls = _booking_app(monkeypatch)
    app.chat_input[0].set_value("Book the selected tutor slot").run()
    app.run()

    app.chat_input[0].set_value("yes, but change the time").run()

    assert len(app.exception) == 0
    assert calls["resume"] == []
    assert len(calls["chat"]) == 1
    assert app.chat_input[0].placeholder == "Type confirm or cancel"
    assert any(
        "I did not change the booking" in item.value
        for item in app.markdown
    )


def test_streamlit_academic_interruption_uses_chat_and_preserves_approval(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    app, calls = _booking_app(monkeypatch)
    app.chat_input[0].set_value("Book the selected tutor slot").run()
    app.run()

    app.chat_input[0].set_value("What does pooling do?").run()
    app.run()

    assert len(app.exception) == 0
    assert calls["resume"] == []
    assert len(calls["chat"]) == 2
    assert calls["chat"][1] == {
        "message": "What does pooling do?",
        "thread_id": "booking-thread",
        "course": "Deep Learning",
    }
    assert app.chat_input[0].disabled is False
    assert app.chat_input[0].placeholder == "Type confirm or cancel"
    assert app.session_state["pending_booking_approvals"]["booking-thread"][
        "state"
    ] == "pending"


def test_previous_chats_are_loaded_from_safe_backend_metadata() -> None:
    def thread_response(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "threads": [
                    {
                        "thread_id": "thread-2",
                        "title": "Explain pooling",
                        "created_at": "2026-08-08T10:00:00+00:00",
                        "updated_at": "2026-08-08T11:00:00+00:00",
                        "checkpoint": "must not reach the UI",
                    }
                ],
                "mongodb_uri": "must not reach the UI",
            },
        )

    with httpx.Client(transport=httpx.MockTransport(thread_response)) as client:
        threads = fetch_chat_threads(
            client,
            api_url="http://127.0.0.1:8000",
        )

    assert threads == [
        {
            "thread_id": "thread-2",
            "title": "Explain pooling",
            "created_at": "2026-08-08T10:00:00+00:00",
            "updated_at": "2026-08-08T11:00:00+00:00",
        }
    ]
    assert "checkpoint" not in repr(threads)
    assert "mongodb" not in repr(threads).casefold()


def test_previous_chat_list_failure_is_safe() -> None:
    with httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(503))
    ) as client:
        with pytest.raises(ThreadListUnavailable, match="previous chats"):
            fetch_chat_threads(
                client,
                api_url="http://127.0.0.1:8000",
            )


def test_selecting_previous_chat_loads_and_restores_backend_history() -> None:
    requested_urls: list[str] = []

    def history_response(request: httpx.Request) -> httpx.Response:
        requested_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "thread_id": "thread-1",
                "messages": [
                    {"role": "user", "content": "Explain CNNs."},
                    {"role": "assistant", "content": "CNN answer [S1]."},
                ],
            },
        )

    session = {
        "thread_id": None,
        "messages": [],
        "chat_threads": [
            {"thread_id": "thread-1", "title": "Explain CNNs."}
        ],
    }
    with httpx.Client(transport=httpx.MockTransport(history_response)) as client:
        messages = fetch_thread_history(
            client,
            api_url="http://127.0.0.1:8000",
            thread_id="thread-1",
        )
    restore_chat_thread(session, thread_id="thread-1", messages=messages)

    assert requested_urls == [
        "http://127.0.0.1:8000/threads/thread-1/messages"
    ]
    assert session["thread_id"] == "thread-1"
    assert session["messages"] == [
        {"role": "user", "content": "Explain CNNs."},
        {"role": "assistant", "content": "CNN answer [S1]."},
    ]


def test_subsequent_request_uses_the_restored_thread_id() -> None:
    session = {"thread_id": None, "messages": []}
    restore_chat_thread(
        session,
        thread_id="thread-1",
        messages=[{"role": "user", "content": "Explain CNNs."}],
    )

    payload = build_chat_payload(
        "How does pooling help?",
        thread_id=session["thread_id"],
        course="Deep Learning",
    )

    assert payload == {
        "message": "How does pooling help?",
        "thread_id": "thread-1",
        "course": "Deep Learning",
    }


def test_missing_backend_thread_fails_gracefully_without_losing_ui() -> None:
    def missing(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"detail": "not found"})

    session = {
        "thread_id": "current-thread",
        "messages": [{"role": "user", "content": "Current chat"}],
        "chat_threads": [
            {"thread_id": "expired-thread", "title": "Old chat"}
        ],
    }
    with httpx.Client(transport=httpx.MockTransport(missing)) as client:
        with pytest.raises(
            ThreadHistoryUnavailable,
            match="expired after the CoursePilot backend restarted",
        ):
            fetch_thread_history(
                client,
                api_url="http://127.0.0.1:8000",
                thread_id="expired-thread",
            )

    assert session["thread_id"] == "current-thread"
    assert session["messages"] == [
        {"role": "user", "content": "Current chat"}
    ]
    assert session["chat_threads"] == [
        {"thread_id": "expired-thread", "title": "Old chat"}
    ]


def test_first_message_title_is_truncated_without_llm() -> None:
    session = {"chat_threads": []}
    remember_chat_thread(
        session,
        thread_id="thread-1",
        first_message=(
            "Explain the relationship between convolution, pooling, and "
            "feature maps in a neural network."
        ),
    )

    assert session["chat_threads"] == [
        {
            "thread_id": "thread-1",
            "title": "Explain the relationship between convolution...",
        }
    ]


def test_recorded_wav_is_sent_as_multipart_and_safe_response_is_parsed() -> None:
    audio = b"RIFF-safe-recording"
    requests: list[httpx.Request] = []

    def transcribed(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert request.headers["content-type"].startswith("multipart/form-data;")
        assert b'name="language_hint"' in request.content
        assert b"auto" in request.content
        assert b'name="audio"' in request.content
        assert b'filename="coursepilot-voice.wav"' in request.content
        assert audio in request.content
        return httpx.Response(
            200,
            json={
                "transcript": "  How   does pooling work? ",
                "language": "en",
                "provider_path": "C:/private/model",
                "raw_result": "private",
            },
        )

    with httpx.Client(transport=httpx.MockTransport(transcribed)) as client:
        result = transcribe_wav_audio(
            client,
            api_url="http://127.0.0.1:8000",
            wav_audio=audio,
        )

    assert len(requests) == 1
    assert str(requests[0].url) == (
        "http://127.0.0.1:8000/speech/transcribe"
    )
    assert result == {
        "transcript": "How does pooling work?",
        "language": "en",
    }
    assert "private" not in repr(result)


@pytest.mark.parametrize("language_hint", ["en", "ar"])
def test_selected_speech_language_is_sent_only_to_transcription(
    language_hint: str,
) -> None:
    requests: list[httpx.Request] = []

    def transcribed(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        assert b'name="language_hint"' in request.content
        assert language_hint.encode() in request.content
        return httpx.Response(
            200,
            json={"transcript": "Safe transcript", "language": language_hint},
        )

    with httpx.Client(transport=httpx.MockTransport(transcribed)) as client:
        result = transcribe_wav_audio(
            client,
            api_url="http://127.0.0.1:8000",
            wav_audio=b"RIFF-safe-recording",
            language_hint=language_hint,
        )

    assert len(requests) == 1
    assert result == {
        "transcript": "Safe transcript",
        "language": language_hint,
    }


def test_invalid_speech_language_never_reaches_http_client() -> None:
    requests: list[httpx.Request] = []

    def unexpected(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(500)

    with httpx.Client(transport=httpx.MockTransport(unexpected)) as client:
        with pytest.raises(
            SpeechTranscriptionUnavailable,
            match="language selection is unsupported",
        ):
            transcribe_wav_audio(
                client,
                api_url="http://127.0.0.1:8000",
                wav_audio=b"RIFF-safe-recording",
                language_hint="fr",
            )

    assert requests == []


def test_voice_transcript_uses_existing_thread_course_and_chat_registration() -> None:
    session = {
        "thread_id": "thread-voice",
        "messages": [],
        "chat_threads": [],
    }
    transcript = "How does pooling work?"

    payload = build_chat_payload(
        transcript,
        thread_id=session["thread_id"],
        course="Deep Learning",
    )
    remember_chat_thread(
        session,
        thread_id=session["thread_id"],
        first_message=transcript,
    )

    assert payload == {
        "message": transcript,
        "thread_id": "thread-voice",
        "course": "Deep Learning",
    }
    assert session["chat_threads"] == [
        {"thread_id": "thread-voice", "title": transcript}
    ]


def test_voice_failure_does_not_create_a_fake_conversation() -> None:
    session = {"thread_id": None, "messages": [], "chat_threads": []}

    def failure(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            503,
            json={"detail": "provider-private-error"},
        )

    with httpx.Client(transport=httpx.MockTransport(failure)) as client:
        with pytest.raises(
            SpeechTranscriptionUnavailable,
            match="could not transcribe",
        ) as raised:
            transcribe_wav_audio(
                client,
                api_url="http://127.0.0.1:8000",
                wav_audio=b"RIFF-safe-recording",
            )

    assert "provider-private-error" not in str(raised.value)
    assert session == {"thread_id": None, "messages": [], "chat_threads": []}


def test_voice_submission_requires_explicit_click_on_each_rerun() -> None:
    assert voice_submission_requested(
        has_recording=True,
        send_clicked=True,
    )
    assert not voice_submission_requested(
        has_recording=True,
        send_clicked=False,
    )
    assert not voice_submission_requested(
        has_recording=False,
        send_clicked=True,
    )


def test_activity_formatter_handles_only_the_safe_event_structure() -> None:
    events = sanitize_activity(
        [
            {"type": "agent", "name": "input_guard", "prompt": "hidden"},
            {
                "type": "agent",
                "name": "supervisor",
                "destination": "retrieval_specialist",
                "reasoning": "hidden",
            },
            {
                "type": "tool",
                "name": "retrieve_course_evidence",
                "status": "completed",
                "result_count": 5,
                "raw_result": "hidden",
            },
            {"type": "agent", "name": "answer_specialist"},
            {"type": "agent", "name": "output_guard"},
            {"type": "agent", "name": "unknown_internal_node"},
        ]
    )
    assert [format_activity_event(event) for event in events] == [
        "✓ Input guard",
        "→ Supervisor → retrieval specialist",
        (
            "🔧 MCP tool: retrieve_course_evidence — retrieved 5 evidence "
            "source(s)"
        ),
        "→ Answer specialist",
        "✓ Output guard",
    ]
    create_course_thread,
    fetch_course_catalog,
