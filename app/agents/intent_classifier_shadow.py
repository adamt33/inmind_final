"""Feature-flagged MCP advisory call at the existing supervisor boundary."""

from __future__ import annotations

import inspect
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Protocol

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.agents.retrieval_specialist import build_coursepilot_mcp_connection
from app.intent_classifier import IntentClassification
from app.observability import observe_current


class ClassifierMCPTool(Protocol):
    name: str

    def ainvoke(self, arguments: dict[str, Any]) -> Awaitable[Any]: ...


ClassifierToolLoader = Callable[
    [], Sequence[ClassifierMCPTool] | Awaitable[Sequence[ClassifierMCPTool]]
]


async def load_intent_classifier_mcp_tool() -> Sequence[ClassifierMCPTool]:
    client = MultiServerMCPClient(
        {"coursepilot": build_coursepilot_mcp_connection()}
    )
    tools = await client.get_tools(server_name="coursepilot")
    selected = [
        tool for tool in tools if tool.name == "classify_coursepilot_intent"
    ]
    if len(selected) != 1:
        raise RuntimeError("CoursePilot intent-classifier MCP tool is unavailable")
    return selected


def _structured_result(value: Any) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return value
    if isinstance(value, str):
        parsed = json.loads(value)
        if isinstance(parsed, Mapping):
            return parsed
    if isinstance(value, list):
        for block in value:
            if isinstance(block, Mapping) and block.get("type") == "text":
                parsed = json.loads(str(block.get("text") or ""))
                if isinstance(parsed, Mapping):
                    return parsed
    raise ValueError("classifier MCP result is invalid")


class ShadowIntentClassifier:
    """Call exactly one classifier MCP tool and validate its safe envelope."""

    def __init__(self, loader: ClassifierToolLoader) -> None:
        self.loader = loader
        self._tool: ClassifierMCPTool | None = None

    async def __call__(self, state: Mapping[str, Any]) -> IntentClassification:
        if self._tool is None:
            loaded = self.loader()
            tools = await loaded if inspect.isawaitable(loaded) else loaded
            selected = [
                tool
                for tool in tools
                if tool.name == "classify_coursepilot_intent"
            ]
            if len(selected) != 1:
                raise RuntimeError("classifier MCP tool set is invalid")
            self._tool = selected[0]
        with observe_current(
            "classify_coursepilot_intent",
            as_type="tool",
            metadata={
                "tool_name": "classify_coursepilot_intent",
                "operation_category": "intent_advisory",
            },
        ) as observation:
            raw = await self._tool.ainvoke(
                {
                    "message": str(state.get("question") or ""),
                    "has_course_context": bool(
                        state.get("course") or state.get("last_academic_course")
                    ),
                    "has_tutor_context": bool(
                        state.get("tutor_request") or state.get("tutor_options")
                    ),
                    "has_pending_booking": bool(
                        state.get("booking_approval_required")
                    ),
                    "has_prior_academic_context": bool(
                        state.get("last_academic_topic")
                        or state.get("concept_explanation")
                        or state.get("exercise_set")
                        or state.get("session_plan")
                    ),
                }
            )
            result = IntentClassification.model_validate(_structured_result(raw))
            observation.update(
                {
                    "tool_status": "completed",
                    "validated_intent": result.predicted_intent,
                }
            )
            return result


def classifier_activity(result: IntentClassification) -> dict[str, Any]:
    """Project only documented, rounded advisory metadata."""

    return {
        "type": "classifier",
        "name": "classify_coursepilot_intent",
        "predicted_intent": result.predicted_intent,
        "confidence": round(result.confidence, 3),
        "low_confidence": result.low_confidence,
        "model_version": result.model_version,
        "inference_latency_ms": round(result.inference_latency_ms, 1),
    }


def should_bypass_classifier(state: Mapping[str, Any]) -> bool:
    """Never classify deterministic approval decisions or graph resumptions."""

    normalized = " ".join(str(state.get("question") or "").casefold().split())
    return bool(
        state.get("booking_approval_required")
        and normalized in {"confirm", "cancel"}
    )
