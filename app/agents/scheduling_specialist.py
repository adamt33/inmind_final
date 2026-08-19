"""Narrow scheduling specialist using only approved booking MCP tools."""

from __future__ import annotations

import inspect
import hashlib
import re
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Mapping, Protocol, Sequence
from uuid import NAMESPACE_URL, uuid5

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig
from langchain_mcp_adapters.client import MultiServerMCPClient

from app.agents.retrieval_specialist import (
    MCPTool,
    _structured_tool_result,
    build_coursepilot_mcp_connection,
)
from app.agents.state import CoursePilotAgentState
from app.agents.scheduling_state import (
    normalize_scheduling_intent,
    scheduling_lifecycle,
)
from app.scheduling import (
    BookingRepository,
    InMemoryBookingRepository,
    TutoringSlot,
    new_booking_workflow,
)
from app.session_plan_context import booking_plan_context
from app.agents.tutor_connect_specialist import tutor_student_session_id
from app.observability import observe_current
from app.scheduling_presentation import format_mapping_time_range

SCHEDULING_SPECIALIST_PROMPT = (
    "Handle tutoring availability and confirmed booking transactions only. "
    "Never answer academic questions, perform retrieval, or call unrelated "
    "tools. Never cause a side effect before native LangGraph approval."
)
SCHEDULING_TOOL_NAMES = {
    "list_tutoring_slots",
    "create_tutoring_booking",
    "update_tutoring_booking",
    "cancel_tutoring_booking",
    "send_booking_confirmation",
}
_AVAILABILITY = re.compile(r"(?i)\b(?:availability|available|time slots?|show slots?)\b")
_SELECTION = re.compile(r"(?i)\b(?:slot|option)\s*#?\s*([1-5])\b")
_EMAIL = re.compile(r"\b[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_CANCEL = re.compile(r"(?i)\b(?:cancel|delete)\b.{0,80}\b(?:booking|session|tutor)\b")
_UPDATE = re.compile(r"(?i)\b(?:update|change|reschedule)\b.{0,80}\b(?:booking|session|slot|time)\b")
_RESEND = re.compile(r"(?i)\b(?:resend|retry)\b.{0,80}\b(?:email|confirmation)\b")
_RETRY_BOOKING = re.compile(
    r"(?i)\b(?:retry|try again)\b.{0,80}\b(?:booking|calendar|session)\b"
)

SchedulingToolLoader = Callable[
    [], Sequence[MCPTool] | Awaitable[Sequence[MCPTool]]
]


class _ObservedSchedulingTool:
    """Record a real approved tool call without retaining its arguments/result."""

    def __init__(self, tool: MCPTool) -> None:
        self._tool = tool
        self.name = tool.name

    async def ainvoke(self, arguments: dict[str, Any]) -> Any:
        side_effect = self.name in {
            "create_tutoring_booking",
            "update_tutoring_booking",
            "cancel_tutoring_booking",
            "send_booking_confirmation",
        }
        with observe_current(
            self.name,
            as_type="tool",
            metadata={
                "tool_name": self.name,
                "operation_category": "scheduling",
                "side_effect_type": self.name if side_effect else None,
            },
        ) as observation:
            try:
                result = await self._tool.ainvoke(arguments)
                observation.update(
                    {
                        "tool_status": "completed",
                        "side_effect_count": 1 if side_effect else 0,
                    }
                )
                return result
            except BaseException as error:
                observation.record_error(error)
                raise


class SchedulingMCPToolProvider:
    def __init__(self, loader: SchedulingToolLoader) -> None:
        self._loader = loader
        self._tools: dict[str, MCPTool] | None = None

    async def get_tools(self) -> dict[str, MCPTool]:
        if self._tools is None:
            loaded = self._loader()
            tools = await loaded if inspect.isawaitable(loaded) else loaded
            self._tools = {
                tool.name: _ObservedSchedulingTool(tool)
                for tool in tools
                if tool.name in SCHEDULING_TOOL_NAMES
            }
            if set(self._tools) != SCHEDULING_TOOL_NAMES:
                raise RuntimeError("Approved scheduling MCP tools are unavailable")
        return self._tools


async def load_scheduling_mcp_tools() -> Sequence[MCPTool]:
    client = MultiServerMCPClient(
        {"coursepilot": build_coursepilot_mcp_connection()}
    )
    loaded = await client.get_tools(server_name="coursepilot")
    return [tool for tool in loaded if tool.name in SCHEDULING_TOOL_NAMES]


def is_scheduling_request(
    question: str,
    *,
    has_context: bool,
    awaiting_email: bool = False,
) -> bool:
    return bool(
        has_context
        and (
            any(
                pattern.search(question)
                for pattern in (
                    _AVAILABILITY,
                    _SELECTION,
                    _CANCEL,
                    _UPDATE,
                    _RESEND,
                    _RETRY_BOOKING,
                )
            )
            or (awaiting_email and "@" in question)
        )
    )


def _thread_id(config: Mapping[str, Any]) -> str | None:
    configurable = config.get("configurable")
    value = configurable.get("thread_id") if isinstance(configurable, Mapping) else None
    return value if isinstance(value, str) and value else None


def _safe_workflow(workflow: Any) -> dict[str, Any]:
    safe = {
        "workflow_id": workflow.workflow_id,
        "tutor_display_name": workflow.tutor_display_name,
        "course": workflow.course,
        "topic": workflow.topic,
        "start_time": workflow.start_time.isoformat(),
        "end_time": workflow.end_time.isoformat(),
        "timezone": workflow.timezone,
        "confirmation_email": str(workflow.confirmation_email),
        "status": workflow.status,
        "email_delivery_status": workflow.email_delivery_status,
    }
    if workflow.session_plan is not None:
        safe["session_plan"] = workflow.session_plan.model_dump(mode="json")
    return safe


def _format_slots(slots: list[dict[str, Any]]) -> str:
    """Format newly retrieved slots once with the shared time renderer."""

    if not slots:
        return "No available tutoring slots were found. No booking was created."
    lines = ["**Available tutoring slots**"]
    for index, slot in enumerate(slots, 1):
        lines.append(
            f"- Slot {index}: {format_mapping_time_range(slot)}"
        )
    lines.append("Reply with a slot number. You may include the confirmation email.")
    return "\n".join(lines)


def _format_booking_proposal(workflow: Any) -> str:
    displayed_time = format_mapping_time_range(
        _safe_workflow(workflow),
        long_date=True,
    )
    plan_lines = ""
    if workflow.session_plan is not None:
        plan_lines = (
            f"- Plan: {workflow.session_plan.title}\n"
            f"- Plan duration: {workflow.session_plan.duration_minutes} minutes\n"
        )
    return (
        "**Booking proposal**\n"
        f"- Tutor: {workflow.tutor_display_name}\n"
        f"- Course: {workflow.course}\n"
        f"- Topic: {workflow.topic}\n"
        f"{plan_lines}"
        f"- Time: {displayed_time}\n"
        f"- Confirmation email: {workflow.confirmation_email}\n\n"
        "Type confirm to book this session, or cancel to stop."
    )


def _format_completed_booking(workflow: Any, *, email_status: str) -> str:
    displayed_time = format_mapping_time_range(
        _safe_workflow(workflow),
        long_date=True,
    )
    if email_status == "sent":
        email_sentence = (
            " A confirmation email was sent to "
            f"{workflow.confirmation_email}."
        )
    else:
        email_sentence = (
            " The session is booked, but the confirmation email is pending."
        )
    agenda_sentence = (
        " The confirmation email includes your grounded session agenda."
        if workflow.session_plan is not None
        else ""
    )
    return f"Booked: {displayed_time}.{email_sentence}{agenda_sentence}"


def _create_workflow_from_context(
    *,
    state: CoursePilotAgentState,
    config: RunnableConfig,
    repository: BookingRepository,
    slot: TutoringSlot,
    email: str,
) -> Any:
    tutor_options = list(state.get("tutor_options") or [])
    tutor_request = state.get("tutor_request") or {}
    if not tutor_options or not isinstance(tutor_request, dict):
        raise ValueError("Tutor context is unavailable")
    thread_id = _thread_id(config)
    if not thread_id:
        raise ValueError("Thread context is unavailable")
    option = tutor_options[0]
    plan_context = None
    request_plan_id = str(state.get("tutor_request_plan_id") or "").strip()
    if request_plan_id:
        if str(tutor_request.get("student_session_id") or "") != (
            tutor_student_session_id(thread_id)
        ):
            raise ValueError("Tutor context belongs to a different conversation")
        raw_plan = state.get("session_plan")
        if not isinstance(raw_plan, dict):
            raise ValueError("The associated session plan is unavailable")
        plan_context = booking_plan_context(raw_plan)
        if plan_context.plan_id != request_plan_id:
            raise ValueError("The session plan changed after tutor discovery")
        if str(state.get("session_plan_id") or request_plan_id) != request_plan_id:
            raise ValueError("The session plan identity is stale")
        if (
            tutor_request.get("course") != plan_context.course
            or tutor_request.get("topic") != plan_context.topic
            or int(tutor_request.get("duration_minutes") or 0)
            != plan_context.duration_minutes
            or list(tutor_request.get("grounded_learning_objectives") or [])
            != plan_context.objectives
        ):
            raise ValueError("Tutor discovery does not match the session plan")
        slot_minutes = int(
            (slot.end_time - slot.start_time).total_seconds() // 60
        )
        if slot_minutes != plan_context.duration_minutes:
            raise ValueError("The selected slot duration does not match the plan")
    return repository.create_or_get(
        new_booking_workflow(
            student_id=str(tutor_request.get("student_session_id")),
            thread_id=thread_id,
            tutor_id=str(option.get("tutor_id")),
            tutor_display_name=str(option.get("tutor_display_name")),
            course=str(tutor_request.get("course")),
            topic=str(tutor_request.get("topic")),
            objectives=list(
                tutor_request.get("grounded_learning_objectives") or []
            ),
            session_plan=plan_context,
            slot=slot,
            confirmation_email=email,
        )
    )


def _fresh_reopened_workflow(
    *,
    previous: Any,
    thread_id: str,
    generation: int,
) -> Any:
    """Create one new idempotent proposal from a same-thread prior workflow."""

    proposal_id = str(
        uuid5(
            NAMESPACE_URL,
            (
                "coursepilot:reopen-booking:"
                f"{thread_id}:{previous.workflow_id}:{generation}"
            ),
        )
    )
    slot = TutoringSlot(
        slot_id=f"reopen-{proposal_id[:16]}",
        start_time=previous.start_time,
        end_time=previous.end_time,
        timezone=previous.timezone,
    )
    fresh = new_booking_workflow(
        student_id=previous.student_id,
        thread_id=thread_id,
        tutor_id=previous.tutor_id,
        tutor_display_name=previous.tutor_display_name,
        course=previous.course,
        topic=previous.topic,
        objectives=list(previous.objectives),
        session_plan=previous.session_plan,
        slot=slot,
        confirmation_email=str(previous.confirmation_email),
    )
    idempotency_key = hashlib.sha256(
        f"{proposal_id}:{previous.idempotency_key}".encode("utf-8")
    ).hexdigest()
    return fresh.model_copy(
        update={
            "workflow_id": proposal_id,
            "idempotency_key": idempotency_key,
        }
    )


def make_scheduling_specialist(
    tool_loader: SchedulingToolLoader | SchedulingMCPToolProvider = load_scheduling_mcp_tools,
    *,
    booking_repository: BookingRepository | None = None,
) -> Callable[[CoursePilotAgentState, RunnableConfig], Any]:
    provider = (
        tool_loader
        if isinstance(tool_loader, SchedulingMCPToolProvider)
        else SchedulingMCPToolProvider(tool_loader)
    )
    repository = booking_repository or InMemoryBookingRepository()

    async def scheduling_specialist(
        state: CoursePilotAgentState,
        config: RunnableConfig,
    ) -> CoursePilotAgentState:
        activity = [
            *list(state.get("activity") or []),
            {"type": "agent", "name": "scheduling_specialist"},
        ]
        question = str(state.get("question") or "")
        workflow_data = state.get("booking_workflow")
        workflow_id = (
            workflow_data.get("workflow_id")
            if isinstance(workflow_data, dict)
            else None
        )
        workflow = repository.get(workflow_id) if workflow_id else None
        booking_draft = state.get("booking_draft")
        intent = normalize_scheduling_intent(state.get("scheduling_intent"))
        lifecycle = scheduling_lifecycle(state)
        active_tool_name: str | None = None
        try:
            tools = await provider.get_tools()
            if state.get("booking_approval_status") == "approved" and workflow:
                operation = str(state.get("booking_operation") or "create")
                tool_name = {
                    "create": "create_tutoring_booking",
                    "update": "update_tutoring_booking",
                    "cancel": "cancel_tutoring_booking",
                }.get(operation, "create_tutoring_booking")
                active_tool_name = tool_name
                raw = await tools[tool_name].ainvoke(
                    {
                        "workflow_id": workflow.workflow_id,
                        "idempotency_key": workflow.idempotency_key,
                        "confirmed": True,
                    }
                )
                result = _structured_tool_result(raw)
                tool_activity = {
                    "type": "tool",
                    "name": tool_name,
                    "status": "completed",
                }
                if operation == "create":
                    active_tool_name = "send_booking_confirmation"
                    email_raw = await tools["send_booking_confirmation"].ainvoke(
                        {
                            "workflow_id": workflow.workflow_id,
                            "idempotency_key": workflow.idempotency_key,
                            "confirmed": True,
                        }
                    )
                    email_result = _structured_tool_result(email_raw)
                    activity.extend(
                        [
                            tool_activity,
                            {
                                "type": "tool",
                                "name": "send_booking_confirmation",
                                "status": "completed",
                            },
                        ]
                    )
                    result = {
                        **result,
                        **{
                            key: value
                            for key, value in email_result.items()
                            if value is not None
                        },
                    }
                else:
                    activity.append(tool_activity)
                saved = repository.get(workflow.workflow_id) or workflow
                if operation == "create":
                    answer = _format_completed_booking(
                        saved,
                        email_status=str(result.get("email_status") or "pending"),
                    )
                elif operation == "update":
                    answer = (
                        "Updated: "
                        f"{format_mapping_time_range(_safe_workflow(saved), long_date=True)}."
                    )
                else:
                    answer = "The tutoring session was cancelled."
                return {
                    "booking_draft": None,
                    "scheduling_state": (
                        "cancelled" if operation == "cancel" else "booked"
                    ),
                    "booking_workflow": _safe_workflow(saved),
                    "booking_result": result,
                    "booking_approval_status": None,
                    "answer": answer,
                    "status": "answered",
                    "activity": activity,
                }

            if intent == "clarify":
                return {
                    "answer": (
                        "I am not sure which scheduling step you want. Please "
                        "ask to view slots, choose a slot, change a booking, "
                        "cancel a booked session, or ask an academic question."
                    ),
                    "status": "scheduling_clarification_required",
                    "activity": activity,
                }

            if intent == "reopen_cancelled":
                thread_id = _thread_id(config)
                if (
                    lifecycle != "cancelled"
                    or workflow is None
                    or not thread_id
                    or workflow.thread_id != thread_id
                ):
                    return {
                        "answer": (
                            "I cannot find a cancelled proposal in this "
                            "conversation. Please choose a tutor and slot first."
                        ),
                        "status": "scheduling_clarification_required",
                        "activity": activity,
                    }
                generation = int(
                    state.get("booking_proposal_generation") or 0
                ) + 1
                fresh = repository.create_or_get(
                    _fresh_reopened_workflow(
                        previous=workflow,
                        thread_id=thread_id,
                        generation=generation,
                    )
                )
                return {
                    "booking_proposal_generation": generation,
                    "booking_draft": None,
                    "booking_workflow": _safe_workflow(fresh),
                    "booking_operation": "create",
                    "booking_approval_required": True,
                    "scheduling_state": "approval_pending",
                    "answer": _format_booking_proposal(fresh),
                    "messages": [
                        AIMessage(content=_format_booking_proposal(fresh))
                    ],
                    "status": "booking_approval_required",
                    "activity": [
                        *activity,
                        {
                            "type": "approval",
                            "name": "booking_confirmation",
                            "status": "waiting",
                        },
                    ],
                }

            if _RESEND.search(question) and workflow and workflow.calendar_event_id:
                active_tool_name = "send_booking_confirmation"
                raw = await tools["send_booking_confirmation"].ainvoke(
                    {
                        "workflow_id": workflow.workflow_id,
                        "idempotency_key": workflow.idempotency_key,
                        "confirmed": True,
                    }
                )
                result = _structured_tool_result(raw)
                return {
                    "booking_result": result,
                    "answer": f"Confirmation email status: {result.get('email_status', 'pending')}.",
                    "status": "answered",
                    "activity": [
                        *activity,
                        {"type": "tool", "name": "send_booking_confirmation", "status": "completed"},
                    ],
                }

            if (
                _RETRY_BOOKING.search(question)
                and workflow
                and workflow.status == "calendar_failed"
            ):
                pending = repository.save(
                    workflow.model_copy(
                        update={
                            "status": "pending_confirmation",
                            "updated_at": datetime.now(timezone.utc),
                        }
                    )
                )
                return {
                    "booking_workflow": _safe_workflow(pending),
                    "booking_operation": "create",
                    "booking_approval_required": True,
                    "answer": "Please confirm retrying this Calendar booking.",
                    "messages": [
                        AIMessage(
                            content="Please confirm retrying this Calendar booking."
                        )
                    ],
                    "status": "booking_approval_required",
                    "activity": [
                        *activity,
                        {"type": "approval", "name": "booking_confirmation", "status": "waiting"},
                    ],
                }

            if (
                intent == "cancel_existing_booking" or _CANCEL.search(question)
            ) and workflow and workflow.status == "booked":
                pending = repository.save(
                    workflow.model_copy(
                        update={
                            "status": "cancel_pending_confirmation",
                            "updated_at": datetime.now(timezone.utc),
                        }
                    )
                )
                return {
                    "booking_workflow": _safe_workflow(pending),
                    "booking_operation": "cancel",
                    "booking_approval_required": True,
                    "scheduling_state": "approval_pending",
                    "answer": (
                        "Cancel this booked tutoring session? Type confirm to "
                        "cancel it, or cancel to keep it."
                    ),
                    "messages": [
                        AIMessage(
                            content=(
                                "Cancel this booked tutoring session? Type confirm "
                                "to cancel it, or cancel to keep it."
                            )
                        )
                    ],
                    "status": "booking_approval_required",
                    "activity": [
                        *activity,
                        {"type": "approval", "name": "booking_confirmation", "status": "waiting"},
                    ],
                }

            if (
                intent == "modify_booking" or _UPDATE.search(question)
            ) and workflow and workflow.status == "booked":
                active_tool_name = "list_tutoring_slots"
                raw = await tools["list_tutoring_slots"].ainvoke(
                    {
                        "timezone": workflow.timezone,
                        "duration_minutes": int(
                            (workflow.end_time - workflow.start_time).total_seconds()
                            // 60
                        ),
                    }
                )
                result = _structured_tool_result(raw)
                slots = [
                    TutoringSlot.model_validate(item).model_dump(mode="json")
                    for item in result.get("slots", [])[:5]
                ]
                return {
                    "available_slots": slots,
                    "booking_operation": "update",
                    "scheduling_state": "slots_offered",
                    "answer": _format_slots(slots),
                    "status": "answered",
                    "activity": [
                        *activity,
                        {
                            "type": "tool",
                            "name": "list_tutoring_slots",
                            "status": "completed",
                            "result_count": len(slots),
                        },
                    ],
                }

            email = _EMAIL.search(question)
            if (
                isinstance(booking_draft, dict)
                and email
                and intent in {None, "provide_email", "propose_booking"}
            ):
                slot_data = booking_draft.get("slot")
                if not isinstance(slot_data, dict):
                    raise ValueError("Selected slot is unavailable")
                workflow = _create_workflow_from_context(
                    state=state,
                    config=config,
                    repository=repository,
                    slot=TutoringSlot.model_validate(slot_data),
                    email=email.group(0),
                )
                return {
                    "booking_draft": None,
                    "scheduling_state": "approval_pending",
                    "booking_workflow": _safe_workflow(workflow),
                    "booking_operation": "create",
                    "booking_approval_required": True,
                    "answer": _format_booking_proposal(workflow),
                    "messages": [
                        AIMessage(content=_format_booking_proposal(workflow))
                    ],
                    "status": "booking_approval_required",
                    "activity": [
                        *activity,
                        {
                            "type": "approval",
                            "name": "booking_confirmation",
                            "status": "waiting",
                        },
                    ],
                }

            if isinstance(booking_draft, dict) and (
                "@" in question
                or intent in {"provide_email", "propose_booking"}
            ):
                return {
                    "answer": "Please provide a valid confirmation email address.",
                    "status": "booking_email_required",
                    "activity": activity,
                }

            selection = _SELECTION.search(question)
            interpreted_slot_number = state.get("interpreted_slot_number")
            if not isinstance(interpreted_slot_number, int) or not 1 <= interpreted_slot_number <= 5:
                interpreted_slot_number = None
            slots = list(state.get("available_slots") or [])
            if (
                selection
                or interpreted_slot_number is not None
                or intent in {"select_slot", "propose_booking"}
            ) and slots:
                if selection is None and interpreted_slot_number is None:
                    return {
                        "answer": "Please identify the slot by its displayed number.",
                        "status": "scheduling_clarification_required",
                        "activity": activity,
                    }
                email = _EMAIL.search(question)
                index = (
                    int(selection.group(1))
                    if selection is not None
                    else interpreted_slot_number
                ) - 1
                if index >= len(slots):
                    return {"answer": "That slot number is unavailable.", "status": "unsupported", "activity": activity}
                slot = TutoringSlot.model_validate(slots[index])
                if workflow and workflow.status == "booked":
                    pending = repository.save(
                        workflow.model_copy(
                            update={
                                "start_time": slot.start_time,
                                "end_time": slot.end_time,
                                "timezone": slot.timezone,
                                "status": "update_pending_confirmation",
                                "updated_at": datetime.now(timezone.utc),
                            }
                        )
                    )
                    return {
                        "booking_draft": None,
                        "scheduling_state": "approval_pending",
                        "booking_workflow": _safe_workflow(pending),
                        "booking_operation": "update",
                        "booking_approval_required": True,
                        "answer": (
                            "Review the proposed new time: "
                            f"{format_mapping_time_range(_safe_workflow(pending), long_date=True)}. "
                            "Type confirm to change the booking, or cancel to keep the current time."
                        ),
                        "messages": [
                            AIMessage(
                                content=(
                                    "Review the proposed new time: "
                                    f"{format_mapping_time_range(_safe_workflow(pending), long_date=True)}. "
                                    "Type confirm to change the booking, or cancel to keep the current time."
                                )
                            )
                        ],
                        "status": "booking_approval_required",
                        "activity": [
                            *activity,
                            {"type": "approval", "name": "booking_confirmation", "status": "waiting"},
                        ],
                    }
                if email is None:
                    return {
                        "booking_draft": {
                            "slot_number": index + 1,
                            "slot": slot.model_dump(mode="json"),
                        },
                        "scheduling_state": "awaiting_email",
                        "answer": "What email address should receive the confirmation?",
                        "status": "booking_email_required",
                        "activity": activity,
                    }
                workflow = _create_workflow_from_context(
                    state=state,
                    config=config,
                    repository=repository,
                    slot=slot,
                    email=email.group(0),
                )
                return {
                    "booking_draft": None,
                    "scheduling_state": "approval_pending",
                    "booking_workflow": _safe_workflow(workflow),
                    "booking_operation": "create",
                    "booking_approval_required": True,
                    "answer": _format_booking_proposal(workflow),
                    "messages": [
                        AIMessage(content=_format_booking_proposal(workflow))
                    ],
                    "status": "booking_approval_required",
                    "activity": [
                        *activity,
                        {"type": "approval", "name": "booking_confirmation", "status": "waiting"},
                    ],
                }

            tutor_request = state.get("tutor_request") or {}
            if (
                intent == "list_slots" or _AVAILABILITY.search(question)
            ) and isinstance(tutor_request, dict):
                active_tool_name = "list_tutoring_slots"
                raw = await tools["list_tutoring_slots"].ainvoke(
                    {
                        "timezone": tutor_request.get("timezone", "UTC"),
                        "duration_minutes": tutor_request.get("duration_minutes", 60),
                    }
                )
                result = _structured_tool_result(raw)
                slots = [
                    TutoringSlot.model_validate(item).model_dump(mode="json")
                    for item in result.get("slots", [])[:5]
                ]
                return {
                    "available_slots": slots,
                    "scheduling_state": "slots_offered",
                    "answer": _format_slots(slots),
                    "status": "answered",
                    "activity": [
                        *activity,
                        {"type": "tool", "name": "list_tutoring_slots", "status": "completed", "result_count": len(slots)},
                    ],
                }
            if intent in {
                "list_slots",
                "select_slot",
                "provide_email",
                "propose_booking",
                "modify_booking",
                "cancel_existing_booking",
            }:
                return {
                    "answer": (
                        "I do not have enough scheduling context for that "
                        "step. Please choose a tutor and request available "
                        "slots first."
                    ),
                    "status": "scheduling_clarification_required",
                    "activity": activity,
                }
            return {"answer": "No safe scheduling action was identified.", "status": "unsupported", "activity": activity}
        except Exception:
            failed_activity = list(activity)
            if active_tool_name:
                failed_activity.append(
                    {
                        "type": "tool",
                        "name": active_tool_name,
                        "status": "failed",
                    }
                )
            try:
                latest = repository.get(workflow_id) if workflow_id else None
            except Exception:
                latest = None
            return {
                "answer": "The tutoring scheduling service is temporarily unavailable.",
                "status": "scheduling_error",
                "booking_workflow": _safe_workflow(latest) if latest else workflow_data,
                "booking_approval_required": False,
                "booking_approval_status": None,
                "errors": [*list(state.get("errors") or []), "scheduling_specialist_failed"],
                "activity": failed_activity,
            }

    return scheduling_specialist
