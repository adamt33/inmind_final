"""A2A task executor bridging protocol messages to the ADK runtime."""

from __future__ import annotations

import json
import logging
from typing import Any

from a2a.helpers import new_task_from_user_message
from a2a.server.agent_execution import AgentExecutor, RequestContext
from a2a.server.events import EventQueue
from a2a.server.tasks import TaskUpdater
from a2a.types import Part
from google.protobuf.json_format import MessageToDict, ParseDict
from google.protobuf.struct_pb2 import Value
from pydantic import ValidationError

from services.tutor_connect.app.agent import TutorConnectAdkRuntime
from services.tutor_connect.app.contracts import (
    FindTutoringOptionsInput,
    TutorOptionsArtifact,
)

logger = logging.getLogger(__name__)


def structured_message_payload(context: RequestContext) -> dict[str, Any]:
    """Read one JSON object from an A2A data part or JSON text part."""
    message = context.message
    if message is None:
        raise ValueError("Missing A2A message")
    payloads: list[dict[str, Any]] = []
    for part in message.parts:
        if part.HasField("data"):
            value = MessageToDict(part.data)
            if isinstance(value, dict):
                payloads.append(value)
        elif part.text:
            value = json.loads(part.text)
            if isinstance(value, dict):
                payloads.append(value)
    if len(payloads) != 1:
        raise ValueError("Expected one structured TutorConnect payload")
    return payloads[0]


def artifact_part(artifact: TutorOptionsArtifact) -> Part:
    """Encode the safe structured result as an A2A data part."""
    return Part(data=ParseDict(artifact.model_dump(mode="json"), Value()))


class TutorConnectA2AExecutor(AgentExecutor):
    """Execute a complete, safely failed, task-first A2A lifecycle."""

    def __init__(self, runtime: TutorConnectAdkRuntime):
        self.runtime = runtime

    async def execute(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        if context.message is None:
            raise ValueError("A2A request message is required")
        task = context.current_task or new_task_from_user_message(
            context.message
        )
        await event_queue.enqueue_event(task)
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.start_work()
        request: FindTutoringOptionsInput | None = None
        try:
            request = FindTutoringOptionsInput.model_validate(
                structured_message_payload(context)
            )
            result = await self.runtime.invoke(
                request, context_id=task.context_id
            )
            artifact = TutorOptionsArtifact(
                task_id=task.id,
                context_id=task.context_id,
                student_session_id=result.student_session_id,
                artifact_status="completed",
                candidate_options=result.candidate_options,
                assumptions=result.assumptions,
                limitations=result.limitations,
                context_request_index=result.context_request_index,
            )
            await updater.add_artifact(
                parts=[artifact_part(artifact)],
                artifact_id=f"{task.id}-tutor-options",
                name="tutor_session_options",
                last_chunk=True,
            )
            await updater.complete(
                updater.new_agent_message(
                    parts=[
                        Part(
                            text=(
                                "TutorConnect completed synthetic tutor-option matching."
                            )
                        )
                    ]
                )
            )
        except (ValidationError, ValueError, json.JSONDecodeError):
            await self._fail_safely(
                updater=updater,
                task_id=task.id,
                context_id=task.context_id,
                student_session_id=(
                    request.student_session_id if request else None
                ),
                limitation="TutorConnect rejected an invalid structured request.",
            )
        except Exception:
            logger.exception("TutorConnect task execution failed safely")
            await self._fail_safely(
                updater=updater,
                task_id=task.id,
                context_id=task.context_id,
                student_session_id=(
                    request.student_session_id if request else None
                ),
                limitation="TutorConnect could not complete this task safely.",
            )

    async def _fail_safely(
        self,
        *,
        updater: TaskUpdater,
        task_id: str,
        context_id: str,
        student_session_id: str | None,
        limitation: str,
    ) -> None:
        artifact = TutorOptionsArtifact(
            task_id=task_id,
            context_id=context_id,
            student_session_id=student_session_id,
            artifact_status="failed",
            candidate_options=[],
            assumptions=[],
            limitations=[limitation],
            context_request_index=0,
        )
        await updater.add_artifact(
            parts=[artifact_part(artifact)],
            artifact_id=f"{task_id}-tutor-options-failed",
            name="tutor_session_options",
            last_chunk=True,
        )
        await updater.failed(
            updater.new_agent_message(
                parts=[Part(text="TutorConnect could not complete the task safely.")]
            )
        )

    async def cancel(
        self, context: RequestContext, event_queue: EventQueue
    ) -> None:
        task = context.current_task
        if task is None:
            raise ValueError("No TutorConnect task is available to cancel")
        updater = TaskUpdater(event_queue, task.id, task.context_id)
        await updater.cancel(
            updater.new_agent_message(
                parts=[Part(text="TutorConnect task canceled.")]
            )
        )
