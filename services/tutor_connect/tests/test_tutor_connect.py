from __future__ import annotations

import asyncio
import inspect
from uuid import uuid4

import httpx
from a2a.client import ClientConfig, create_client
from a2a.types import Message, Part, Role, SendMessageRequest, TaskState
from fastapi.testclient import TestClient
from google.adk.agents import BaseAgent

import app.tutor_connect_client as system_a_client_module
from app.tutor_connect_client import (
    TutorConnectA2AClient,
    TutorConnectRequest,
)
from services.tutor_connect.app.agent import (
    TUTOR_CONNECT_INSTRUCTION,
    TutorConnectAdkRuntime,
)
from services.tutor_connect.app.course_catalog import CANONICAL_COURSES
from services.tutor_connect.app.directory import (
    DEMO_TUTORS,
    DeterministicTutorMatcher,
)
from services.tutor_connect.app.main import build_app


def _request(**overrides) -> TutorConnectRequest:
    data = {
        "student_session_id": "student-session-demo",
        "course": "Deep Learning",
        "topic": "convolutional neural networks and pooling",
        "grounded_learning_objectives": [
            "Explain how pooling reduces spatial dimensions.",
            "Compare max pooling with average pooling.",
        ],
        "duration_minutes": 45,
        "timezone": "Asia/Beirut",
        "scheduling_preferences": {
            "preferred_days": ["Monday"],
            "preferred_time_windows": ["18:00-20:00"],
        },
    }
    data.update(overrides)
    return TutorConnectRequest.model_validate(data)


def test_agent_card_declares_current_a2a_skill():
    with TestClient(build_app()) as client:
        response = client.get("/.well-known/agent-card.json")
    assert response.status_code == 200
    card = response.json()
    assert card["name"] == "TutorConnect"
    assert card["supportedInterfaces"][0]["protocolBinding"] == "JSONRPC"
    assert card["supportedInterfaces"][0]["protocolVersion"] == "1.0"
    assert [skill["id"] for skill in card["skills"]] == [
        "find_tutoring_options"
    ]


def test_real_a2a_artifact_and_context_are_preserved():
    async def scenario():
        service = build_app(public_base_url="http://tutor-connect.test")
        transport = httpx.ASGITransport(app=service)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://tutor-connect.test"
        ) as http_client:
            client = TutorConnectA2AClient("http://tutor-connect.test")
            first = await client.find_tutoring_options(
                _request(), http_client=http_client
            )
            second = await client.find_tutoring_options(
                _request(topic="CNN pooling review"),
                context_id=first.context_id,
                http_client=http_client,
            )
        return first, second

    first, second = asyncio.run(scenario())
    assert first.task_state == "TASK_STATE_COMPLETED"
    assert first.artifact.task_id == first.task_id
    assert first.artifact.artifact_status == "completed"
    assert first.artifact.context_request_index == 1
    assert 1 <= len(first.artifact.candidate_options) <= 3
    assert all(
        candidate.synthetic_identity is True
        for candidate in first.artifact.candidate_options
    )
    assert second.context_id == first.context_id
    assert second.task_id != first.task_id
    assert second.artifact.context_request_index == 2


def test_signals_z_transform_returns_completed_synthetic_candidate():
    async def scenario():
        service = build_app(public_base_url="http://tutor-connect.test")
        transport = httpx.ASGITransport(app=service)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://tutor-connect.test",
        ) as http_client:
            return await TutorConnectA2AClient(
                "http://tutor-connect.test"
            ).find_tutoring_options(
                _request(
                    course="Signals and Systems",
                    topic="Z-transform",
                    grounded_learning_objectives=[
                        "Receive tutoring support for Z-transform."
                    ],
                    duration_minutes=60,
                ),
                http_client=http_client,
            )

    result = asyncio.run(scenario())
    assert result.task_state == "TASK_STATE_COMPLETED"
    assert result.artifact.artifact_status == "completed"
    assert len(result.artifact.candidate_options) == 1
    candidate = result.artifact.candidate_options[0]
    assert candidate.synthetic_identity is True
    assert candidate.tutor_display_name == "Tutor Kappa"
    assert "synthetic" not in candidate.tutor_display_name.casefold()
    assert candidate.supported_course == "Signals and Systems"
    assert candidate.supported_topic == "Z-transform"
    assert candidate.availability_status == "placeholder_unconfirmed"
    assert "z-transform" in " ".join(candidate.match_reasons).casefold()


def test_every_canonical_course_has_a_deterministic_candidate():
    matcher = DeterministicTutorMatcher()
    for index, course in enumerate(CANONICAL_COURSES, start=1):
        request = _request(
            student_session_id=f"canonical-{index}",
            course=course,
            topic="course foundations",
            grounded_learning_objectives=[
                f"Receive tutoring support for {course}."
            ],
        )
        result = matcher.find_options(request, context_request_index=1)
        assert result.candidate_options, course
        assert all(
            candidate.supported_course == course
            and candidate.synthetic_identity is True
            and candidate.availability_status == "placeholder_unconfirmed"
            for candidate in result.candidate_options
        )


def test_signals_directory_declares_required_transform_topics():
    signals = next(
        tutor for tutor in DEMO_TUTORS
        if tutor.courses == ("Signals and Systems",)
    )
    assert set(signals.topic_terms) >= {
        "z-transform",
        "fourier transform",
        "laplace transform",
        "convolution",
        "sampling",
    }


def test_unsupported_course_is_a_completed_zero_candidate_artifact():
    async def scenario():
        service = build_app(public_base_url="http://tutor-connect.test")
        transport = httpx.ASGITransport(app=service)
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://tutor-connect.test",
        ) as http_client:
            return await TutorConnectA2AClient(
                "http://tutor-connect.test"
            ).find_tutoring_options(
                _request(course="Unsupported Studies", topic="pooling"),
                http_client=http_client,
            )

    result = asyncio.run(scenario())
    assert result.task_state == "TASK_STATE_COMPLETED"
    assert result.artifact.artifact_status == "completed"
    assert result.artifact.candidate_options == []
    assert any(
        "no synthetic directory entry matched" in item.casefold()
        for item in result.artifact.limitations
    )


def test_only_explicit_course_aliases_are_normalized():
    assert _request(course="Database").course == "Database Systems"
    assert _request(course="LLMs").course == "Large Language Models"
    assert _request(course="Signal Systems").course == "Signal Systems"


def test_runtime_failure_becomes_safe_failed_a2a_artifact():
    class FailingRuntime:
        async def invoke(self, request, *, context_id):
            del request, context_id
            raise RuntimeError("private internal detail")

        async def close(self):
            return None

    async def scenario():
        service = build_app(
            runtime=FailingRuntime(),
            public_base_url="http://tutor-connect.test",
        )
        transport = httpx.ASGITransport(app=service)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://tutor-connect.test"
        ) as http_client:
            return await TutorConnectA2AClient(
                "http://tutor-connect.test"
            ).find_tutoring_options(_request(), http_client=http_client)

    result = asyncio.run(scenario())
    assert result.task_state == "TASK_STATE_FAILED"
    assert result.artifact.artifact_status == "failed"
    serialized = str(result.model_dump())
    assert "private internal detail" not in serialized
    assert result.artifact.candidate_options == []


def test_adk_agent_is_narrow_and_has_no_teaching_role():
    runtime = TutorConnectAdkRuntime()
    assert isinstance(runtime.agent, BaseAgent)
    instruction = TUTOR_CONNECT_INSTRUCTION.casefold()
    assert "do not teach" in instruction
    assert "do not" in instruction and "schedule real appointments" in instruction


def test_unstructured_academic_question_fails_safely_instead_of_teaching():
    async def scenario():
        service = build_app(public_base_url="http://tutor-connect.test")
        transport = httpx.ASGITransport(app=service)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://tutor-connect.test"
        ) as http_client:
            client = await create_client(
                "http://tutor-connect.test",
                client_config=ClientConfig(
                    streaming=False,
                    httpx_client=http_client,
                    supported_protocol_bindings=["JSONRPC"],
                ),
            )
            task = None
            async for response in client.send_message(
                SendMessageRequest(
                    message=Message(
                        message_id=uuid4().hex,
                        role=Role.ROLE_USER,
                        parts=[Part(text="Explain pooling to me")],
                    )
                )
            ):
                if response.HasField("task"):
                    task = response.task
            return task

    task = asyncio.run(scenario())
    assert task is not None
    assert TaskState.Name(task.status.state) == "TASK_STATE_FAILED"
    assert "pooling" not in task.status.message.parts[0].text.casefold()


def test_systems_share_only_the_a2a_network_contract():
    source = inspect.getsource(system_a_client_module)
    assert "services.tutor_connect" not in source
    service_sources = "\n".join(
        inspect.getsource(module)
        for module in [
            __import__(
                "services.tutor_connect.app.agent", fromlist=["ignored"]
            ),
            __import__(
                "services.tutor_connect.app.a2a_executor",
                fromlist=["ignored"],
            ),
            __import__(
                "services.tutor_connect.app.main", fromlist=["ignored"]
            ),
        ]
    )
    assert "from app." not in service_sources
    assert "import app." not in service_sources
