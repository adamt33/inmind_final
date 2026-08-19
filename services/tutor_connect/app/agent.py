"""Narrow deterministic Google ADK agent used by TutorConnect."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncGenerator

from google.adk.agents import BaseAgent
from google.adk.agents.invocation_context import InvocationContext
from google.adk.events import Event, EventActions
from google.adk.runners import InMemoryRunner
from google.genai import types

from services.tutor_connect.app.contracts import (
    FindTutoringOptionsInput,
    TutorMatchResult,
)
from services.tutor_connect.app.directory import DeterministicTutorMatcher


TUTOR_CONNECT_INSTRUCTION = (
    "You are TutorConnect. Perform only the find_tutoring_options skill from "
    "a validated structured request. Match synthetic tutor/session options. "
    "Do not teach, answer academic questions, schedule real appointments, "
    "send messages, or claim that placeholder availability is confirmed."
)


class TutorConnectAgent(BaseAgent):
    """Google ADK agent constrained to deterministic tutor-option matching."""

    instruction: str = TUTOR_CONNECT_INSTRUCTION
    matcher: DeterministicTutorMatcher

    async def _run_async_impl(
        self, ctx: InvocationContext
    ) -> AsyncGenerator[Event, None]:
        text_parts = [
            part.text
            for part in (ctx.user_content.parts if ctx.user_content else [])
            if isinstance(part.text, str) and part.text
        ]
        if len(text_parts) != 1:
            raise ValueError("TutorConnect requires one structured request")
        request = FindTutoringOptionsInput.model_validate_json(text_parts[0])
        request_index = int(
            ctx.session.state.get("tutor_connect_request_count", 0)
        ) + 1
        result = self.matcher.find_options(
            request, context_request_index=request_index
        )
        yield Event(
            author=self.name,
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=result.model_dump_json())],
            ),
            actions=EventActions(
                state_delta={"tutor_connect_request_count": request_index}
            ),
        )


class TutorConnectAdkRuntime:
    """Own one ADK runner and preserve sessions by A2A context ID."""

    def __init__(self, agent: TutorConnectAgent | None = None):
        self.agent = agent or TutorConnectAgent(
            name="tutor_connect",
            description=(
                "Matches grounded learning objectives to synthetic tutoring options; "
                "does not provide academic teaching."
            ),
            matcher=DeterministicTutorMatcher(),
        )
        self.runner = InMemoryRunner(
            agent=self.agent, app_name="tutor_connect"
        )
        self._session_locks: dict[str, asyncio.Lock] = {}
        self._locks_guard = asyncio.Lock()

    async def _lock_for(self, context_id: str) -> asyncio.Lock:
        async with self._locks_guard:
            return self._session_locks.setdefault(context_id, asyncio.Lock())

    async def invoke(
        self, request: FindTutoringOptionsInput, *, context_id: str
    ) -> TutorMatchResult:
        lock = await self._lock_for(context_id)
        async with lock:
            session = await self.runner.session_service.get_session(
                app_name="tutor_connect",
                user_id=request.student_session_id,
                session_id=context_id,
            )
            if session is None:
                await self.runner.session_service.create_session(
                    app_name="tutor_connect",
                    user_id=request.student_session_id,
                    session_id=context_id,
                )
            result: TutorMatchResult | None = None
            async for event in self.runner.run_async(
                user_id=request.student_session_id,
                session_id=context_id,
                new_message=types.Content(
                    role="user",
                    parts=[
                        types.Part.from_text(text=request.model_dump_json())
                    ],
                ),
            ):
                for part in event.content.parts if event.content else []:
                    if isinstance(part.text, str) and part.text:
                        try:
                            result = TutorMatchResult.model_validate(
                                json.loads(part.text)
                            )
                        except (json.JSONDecodeError, ValueError):
                            continue
            if result is None:
                raise RuntimeError("TutorConnect ADK result was unavailable")
            return result

    async def close(self) -> None:
        await self.runner.close()
