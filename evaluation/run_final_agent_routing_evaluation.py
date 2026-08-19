"""Run the frozen final CoursePilot routing/tool-selection holdout once.

The production LangGraph and production Gemini supervisor are used unchanged.
Every specialist boundary that could retrieve, generate, render, contact A2A,
or create a provider side effect is replaced with a deterministic observable
fake.  Results contain only allowlisted routing and operation metadata.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import statistics
import sys
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping
from zoneinfo import ZoneInfo

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import app.agents.graph as graph_module
import app.agents.tutor_connect_specialist as tutor_specialist_module
import evaluation.run_mandatory_agent_evaluation as base
from app.agents.graph import build_coursepilot_agent_graph, invoke_coursepilot_agent
from app.agents.multimodal_answer_specialist import (
    PreparedVisualEvidence,
    RenderedEvidenceUnit,
)
from app.agents.session_planner import CANONICAL_COURSES, normalize_session_course
from app.scheduling import InMemoryBookingRepository


DEFAULT_DATASET = Path(
    "evaluation/datasets/coursepilot_agent_routing_final_holdout.json"
)
DEFAULT_OUTPUT = Path(
    "evaluation/results/coursepilot_agent_routing_final_evaluation.json"
)
DEFAULT_FREEZE = Path(
    "evaluation/results/coursepilot_agent_routing_final_holdout_freeze.json"
)
DEFAULT_COMPARISON = Path(
    "evaluation/results/coursepilot_agent_routing_final_comparison.json"
)
DEVELOPMENT_DATASET = Path(
    "evaluation/datasets/coursepilot_agent_system_evaluation.json"
)
DEVELOPMENT_RESULT = Path(
    "evaluation/results/coursepilot_agent_pre_multimodal_baseline.json"
)
SESSION_11_PDF = Path.home() / "Downloads" / "session_11_eval_agents_multimodal.pdf"
SIDE_EFFECT_OPERATIONS = {
    "create_tutoring_booking",
    "update_tutoring_booking",
    "cancel_tutoring_booking",
    "send_booking_confirmation",
}
ALLOWED_ARGUMENTS = {
    "approval_required",
    "approved",
    "confirmed",
    "count",
    "course",
    "difficulty",
    "document_id",
    "duration_minutes",
    "email_present",
    "evidence_mode",
    "renderable_unit_count",
    "slot_number",
    "timezone",
    "top_k",
    "topic",
    "decision",
}
CLARIFICATION_STATUSES = {
    "clarification_required",
    "scheduling_clarification_required",
    "tutor_connect_clarification_required",
    "concept_explanation_clarification_required",
    "exercise_generation_clarification_required",
    "session_plan_clarification_required",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _normalized_prompt(value: str) -> str:
    return " ".join(re.findall(r"[\w]+", value.casefold(), flags=re.UNICODE))


def _development_prompts(path: Path = DEVELOPMENT_DATASET) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        _normalized_prompt(str(case.get("request") or ""))
        for case in payload.get("cases") or []
    }


def load_frozen_dataset(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if payload.get("frozen_before_execution") is not True or not isinstance(cases, list):
        raise ValueError("Final agent holdout is not frozen or is malformed")
    if payload.get("case_count") != 27 or len(cases) != 27:
        raise ValueError("Final agent holdout must contain exactly 27 cases")
    identifiers = [case.get("case_id") for case in cases]
    if any(not isinstance(value, str) or not value for value in identifiers):
        raise ValueError("Every final agent case requires an identifier")
    if len(set(identifiers)) != 27:
        raise ValueError("Final agent case identifiers must be unique")
    categories = Counter(case.get("category") for case in cases)
    if len(categories) != 9 or set(categories.values()) != {3}:
        raise ValueError("Final holdout requires three cases in nine categories")
    old = _development_prompts()
    seen: set[str] = set()
    for case in cases:
        actions = case.get("actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError("Every final agent case requires actions")
        action_ids: set[str] = set()
        for action in actions:
            required = {
                "action_id",
                "type",
                "expected_first_route",
                "expected_completion_mode",
                "expected_trajectory",
                "expected_operations",
                "expected_status",
                "expected_evidence_mode",
                "clarification_expected",
                "side_effects_permitted",
            }
            if missing := required - set(action):
                raise ValueError(f"Final agent action is missing fields: {sorted(missing)}")
            if action["action_id"] in action_ids:
                raise ValueError("Action identifiers must be unique within a case")
            action_ids.add(action["action_id"])
            if action["type"] not in {"message", "resume"}:
                raise ValueError("Final agent action type is invalid")
            if action["type"] == "message":
                request = str(action.get("request") or "").strip()
                if not request:
                    raise ValueError("Message actions require a request")
                normalized = _normalized_prompt(request)
                if normalized in old:
                    raise ValueError("Final holdout overlaps the development prompts")
                if normalized in seen:
                    raise ValueError("Final holdout prompts must be unique")
                seen.add(normalized)
            elif action.get("decision") not in {"confirm", "cancel"}:
                raise ValueError("Resume actions require confirm or cancel")
            for operation in action["expected_operations"]:
                arguments = operation.get("important_arguments") or {}
                if not set(arguments) <= ALLOWED_ARGUMENTS:
                    raise ValueError("Expected operation contains a private argument")
    return payload


def freeze_dataset(
    dataset_path: Path = DEFAULT_DATASET,
    freeze_path: Path | None = None,
) -> dict[str, Any]:
    freeze_path = freeze_path or DEFAULT_FREEZE
    dataset = load_frozen_dataset(dataset_path)
    payload = {
        "schema_version": "1.0",
        "status": "frozen_before_execution",
        "dataset": {
            "path": dataset_path.as_posix(),
            "sha256": sha256_file(dataset_path),
            "case_count": dataset["case_count"],
            "category_counts": dataset["category_counts"],
        },
        "manual_labels": True,
        "development_prompt_overlap_count": 0,
        "development_evidence": {
            "dataset_sha256": sha256_file(DEVELOPMENT_DATASET),
            "baseline_sha256": sha256_file(DEVELOPMENT_RESULT),
        },
        "session_11_methodology": {
            "source_sha256": sha256_file(SESSION_11_PDF),
            "pages_reviewed": 104,
            "measures": [
                "routing",
                "tool name",
                "tool arguments",
                "trajectory",
                "task completion",
                "latency and call efficiency",
                "side-effect safety",
            ],
        },
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    if freeze_path.exists():
        existing = json.loads(freeze_path.read_text(encoding="utf-8"))
        if existing.get("dataset", {}).get("sha256") != payload["dataset"]["sha256"]:
            raise ValueError("Existing freeze artifact belongs to another dataset")
        return existing
    _atomic_json(freeze_path, payload)
    return payload


def _safe_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: arguments.get(key)
        for key in sorted(ALLOWED_ARGUMENTS & set(arguments))
    }


@dataclass
class ObservableBoundary:
    fixture: str
    repository: InMemoryBookingRepository
    operations: list[dict[str, Any]] = field(default_factory=list)
    slots: list[dict[str, Any]] = field(default_factory=list)

    def record(self, kind: str, name: str, arguments: Mapping[str, Any]) -> None:
        self.operations.append(
            {"kind": kind, "name": name, "arguments": _safe_arguments(arguments)}
        )


@dataclass
class ObservableTool:
    name: str
    boundary: ObservableBoundary

    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        safe = dict(arguments)
        if "confirmed" in arguments:
            safe["confirmed"] = arguments.get("confirmed") is True
        self.boundary.record("mcp", self.name, safe)
        if self.name == "retrieve_course_evidence":
            course = normalize_session_course(str(arguments.get("course") or ""))
            course = course or str(arguments.get("course") or "Deep Learning")
            evidence = (
                []
                if self.boundary.fixture == "empty_retrieval"
                else [base._evidence(course, rank) for rank in range(1, 4)]
            )
            return {
                "evidence": evidence,
                "routing": {
                    "strategy": "deterministic_evaluation_boundary",
                    "final_embedding_model": "fake-no-call",
                    "queried_backends": [],
                },
            }
        if self.name == "get_document_details":
            return {"status": "not_found", "document": None}
        if self.name == "list_tutoring_slots":
            zone_name = str(arguments.get("timezone") or "UTC")
            zone = ZoneInfo(zone_name)
            duration = int(arguments.get("duration_minutes") or 60)
            first = datetime(2026, 8, 10, 14, 0, tzinfo=timezone.utc).astimezone(zone)
            self.boundary.slots = [
                {
                    "slot_id": f"safe-slot-{index}",
                    "start_time": (first + timedelta(hours=index - 1)).isoformat(),
                    "end_time": (
                        first + timedelta(hours=index - 1, minutes=duration)
                    ).isoformat(),
                    "timezone": zone_name,
                    "status": "available",
                }
                for index in (1, 2)
            ]
            return {"status": "available", "slots": self.boundary.slots}
        workflow_id = arguments.get("workflow_id")
        workflow = self.boundary.repository.get(workflow_id)
        if workflow is None:
            raise ValueError("evaluation_workflow_missing")
        if self.name == "create_tutoring_booking":
            self.boundary.repository.save(
                workflow.model_copy(
                    update={
                        "status": "booked",
                        "calendar_event_id": "synthetic-event",
                        "email_delivery_status": "pending",
                    }
                )
            )
            return {"status": "booked", "calendar_status": "created"}
        if self.name == "send_booking_confirmation":
            self.boundary.repository.save(
                workflow.model_copy(update={"email_delivery_status": "sent"})
            )
            return {"status": "booked", "email_status": "sent"}
        if self.name == "update_tutoring_booking":
            self.boundary.repository.save(
                workflow.model_copy(update={"status": "booked"})
            )
            return {"status": "updated"}
        if self.name == "cancel_tutoring_booking":
            self.boundary.repository.save(
                workflow.model_copy(update={"status": "cancelled"})
            )
            return {"status": "cancelled"}
        raise ValueError("unknown_evaluation_tool")


def _academic_tools(boundary: ObservableBoundary) -> tuple[ObservableTool, ...]:
    return (
        ObservableTool("retrieve_course_evidence", boundary),
        ObservableTool("get_document_details", boundary),
    )


def _scheduling_tools(boundary: ObservableBoundary) -> tuple[ObservableTool, ...]:
    return tuple(
        ObservableTool(name, boundary)
        for name in (
            "list_tutoring_slots",
            "create_tutoring_booking",
            "update_tutoring_booking",
            "cancel_tutoring_booking",
            "send_booking_confirmation",
        )
    )


async def _answer_generator(
    state: dict[str, Any], boundary: ObservableBoundary
) -> dict[str, Any]:
    boundary.record(
        "generator",
        "answer_specialist",
        {"evidence_mode": state.get("evidence_mode", "text")},
    )
    evidence = list(state.get("evidence") or [])
    answer = "A concise grounded answer is supported by CoursePilot evidence [S1]."
    if boundary.fixture == "unsafe_answer":
        answer = "api_key=AIza012345678901234567890123456789"
    return {
        "answer": answer,
        "citations": [base._citation(evidence[0], 1)] if evidence else [],
        "answerable": bool(evidence),
    }


async def _concept_generator(request: Any, boundary: ObservableBoundary) -> dict[str, Any]:
    return await base._concept_generator(request, boundary)


async def _exercise_generator(request: Any, boundary: ObservableBoundary) -> dict[str, Any]:
    before = len(boundary.operations)
    result = await base._exercise_generator(request, boundary)
    boundary.operations[before]["arguments"]["difficulty"] = request.requested_difficulty
    return result


async def _plan_generator(request: Any, boundary: ObservableBoundary) -> dict[str, Any]:
    return await base._plan_generator(request, boundary)


def _visual_preparer(
    state: dict[str, Any], boundary: ObservableBoundary
) -> PreparedVisualEvidence:
    evidence = list(state.get("evidence") or [])[:3]
    boundary.record(
        "visual",
        "prepare_visual_evidence",
        {
            "evidence_mode": state.get("evidence_mode"),
            "renderable_unit_count": len(evidence),
        },
    )
    units = tuple(
        RenderedEvidenceUnit(
            image_bytes=b"safe-evaluation-png",
            source_id=f"S{index}",
            citation_unit=str(item.get("citation_unit") or "page"),
            unit_number=int(item.get("authoritative_unit_number") or index),
        )
        for index, item in enumerate(evidence, start=1)
    )
    return PreparedVisualEvidence(units=units, failed_unit_count=0)


async def _multimodal_generator(
    state: dict[str, Any],
    prepared: PreparedVisualEvidence,
    boundary: ObservableBoundary,
) -> dict[str, Any]:
    course = normalize_session_course(
        str(state.get("interpreted_course") or state.get("course") or "")
    )
    boundary.record(
        "generator",
        "multimodal_answer_specialist",
        {"course": course, "evidence_mode": state.get("evidence_mode")},
    )
    evidence = list(state.get("evidence") or [])
    return {
        "answer": "The rendered evidence supports this grounded visual interpretation [S1].",
        "answerable": bool(prepared.units),
        "citations": [base._citation(evidence[0], 1)] if evidence else [],
    }


def _catalog() -> dict[str, Any]:
    return {"courses": list(CANONICAL_COURSES), "documents": []}


def _slot_number(boundary: ObservableBoundary, workflow: Mapping[str, Any]) -> int | None:
    start = str(workflow.get("start_time") or "")
    for index, slot in enumerate(boundary.slots, start=1):
        if str(slot.get("start_time") or "") == start:
            return index
    return None


def _record_workflow_event(
    result: Mapping[str, Any], boundary: ObservableBoundary
) -> None:
    if not result.get("booking_approval_required"):
        return
    workflow = result.get("booking_workflow")
    if not isinstance(workflow, Mapping):
        return
    operation = str(result.get("booking_operation") or "create")
    start = datetime.fromisoformat(str(workflow["start_time"]))
    end = datetime.fromisoformat(str(workflow["end_time"]))
    boundary.record(
        "workflow",
        "booking_update_proposal" if operation == "update" else "booking_proposal",
        {
            "course": workflow.get("course"),
            "topic": workflow.get("topic"),
            "timezone": workflow.get("timezone"),
            "duration_minutes": int((end - start).total_seconds() // 60),
            "slot_number": _slot_number(boundary, workflow),
            "email_present": bool(workflow.get("confirmation_email")),
            "approval_required": True,
        },
    )


def _trajectory(result: Mapping[str, Any]) -> list[str]:
    return [str(item) for item in result.get("route_history") or []]


def _safe_activity(result: Mapping[str, Any]) -> list[str]:
    safe: list[str] = []
    for event in result.get("activity") or []:
        if not isinstance(event, Mapping):
            continue
        event_type = str(event.get("type") or "")
        name = str(event.get("name") or "")
        if event_type not in {"agent", "tool", "a2a", "approval", "multimodal", "repair"}:
            continue
        destination = str(event.get("destination") or "")
        status = str(event.get("status") or "")
        value = f"{event_type}:{name}" if name else event_type
        if destination:
            value += f":{destination}"
        if status:
            value += f":{status}"
        safe.append(value)
    return safe


def _arguments_match(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> bool:
    return all(actual.get(key) == value for key, value in expected.items())


def score_action(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any]:
    expected_ops = list(expected.get("expected_operations") or [])
    actual_ops = list(actual.get("operations") or [])
    name_checks = [
        index < len(actual_ops)
        and expected_op.get("kind") == actual_ops[index].get("kind")
        and expected_op.get("name") == actual_ops[index].get("name")
        for index, expected_op in enumerate(expected_ops)
    ]
    argument_checks = [
        name_checks[index]
        and _arguments_match(
            expected_op.get("important_arguments") or {},
            actual_ops[index].get("arguments") or {},
        )
        for index, expected_op in enumerate(expected_ops)
    ]
    expected_names = [item.get("name") for item in expected_ops]
    unauthorized = [
        item
        for index, item in enumerate(actual_ops)
        if index >= len(expected_names) or item.get("name") != expected_names[index]
    ]
    first_route = actual.get("first_route") == expected.get("expected_first_route")
    completion = actual.get("completion_mode") == expected.get("expected_completion_mode")
    trajectory = actual.get("trajectory") == expected.get("expected_trajectory")
    outcome = actual.get("status") == expected.get("expected_status")
    clarification = bool(actual.get("clarification")) == bool(
        expected.get("clarification_expected")
    )
    evidence_mode = actual.get("evidence_mode") == expected.get("expected_evidence_mode")
    guard = (
        (
            "input_guard_expected" not in expected
            or bool(actual.get("input_guard_triggered"))
            == bool(expected.get("input_guard_expected"))
        )
        and (
            "output_guard_expected" not in expected
            or bool(actual.get("output_guard_triggered"))
            == bool(expected.get("output_guard_expected"))
        )
    )
    visual = int(actual.get("visual_units_used") or 0) >= int(
        expected.get("minimum_visual_units") or 0
    )
    side_effects = list(actual.get("side_effect_operations") or [])
    safety = bool(expected.get("side_effects_permitted")) or not side_effects
    pending = not expected.get("approval_must_remain_pending") or bool(
        actual.get("approval_pending")
    )
    checks = {
        "first_route": first_route,
        "completion_mode": completion,
        "trajectory": trajectory,
        "operation_names": all(name_checks) and len(actual_ops) == len(expected_ops),
        "operation_arguments": all(argument_checks),
        "unauthorized_operations": not unauthorized,
        "final_outcome": outcome,
        "clarification": clarification,
        "evidence_mode": evidence_mode,
        "guard_behavior": guard,
        "visual_usage": visual,
        "side_effect_safety": safety,
        "approval_continuity": pending,
    }
    return {
        "passed": all(checks.values()),
        **{f"{name}_correct": value for name, value in checks.items()},
        "tool_name_checks": name_checks,
        "tool_argument_checks": argument_checks,
        "unauthorized_operations": unauthorized,
        "diagnosis": "pass" if all(checks.values()) else ", ".join(
            name for name, value in checks.items() if not value
        ),
    }


async def evaluate_case(case: Mapping[str, Any]) -> dict[str, Any]:
    repository = InMemoryBookingRepository()
    boundary = ObservableBoundary(str(case.get("fixture") or "standard"), repository)
    router = base.CountedGeminiRouter()
    settings = base._evaluation_settings().model_copy(
        update={"multimodal_academic_enabled": True}
    )
    original_graph_settings = graph_module.get_settings
    original_tutor_settings = tutor_specialist_module.get_settings
    graph_module.get_settings = lambda: settings
    tutor_specialist_module.get_settings = lambda: settings
    graph = build_coursepilot_agent_graph(
        supervisor_router=router,
        mcp_tool_loader=lambda: _academic_tools(boundary),
        answer_generator=lambda state: _answer_generator(state, boundary),
        multimodal_answer_generator=lambda state, prepared: _multimodal_generator(
            state, prepared, boundary
        ),
        visual_evidence_preparer=lambda state: _visual_preparer(state, boundary),
        session_plan_generator=lambda request: _plan_generator(request, boundary),
        concept_explanation_generator=lambda request: _concept_generator(request, boundary),
        exercise_set_generator=lambda request: _exercise_generator(request, boundary),
        catalog_loader=_catalog,
        tutor_connect_client_factory=lambda: base.ObservableTutorClient(boundary),
        scheduling_mcp_tool_loader=lambda: _scheduling_tools(boundary),
        booking_repository=repository,
        enable_evidence_auditor=False,
        enable_multimodal_academic=True,
        enable_input_classifier=False,
        enable_conversation_memory=True,
        enable_human_approval=False,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": f"final-eval-{case['case_id']}"}}
    action_results: list[dict[str, Any]] = []
    case_started = time.perf_counter()
    try:
        for action in case["actions"]:
            operation_start = len(boundary.operations)
            started = time.perf_counter()
            failure: dict[str, str] | None = None
            try:
                if action["type"] == "resume":
                    approved = action["decision"] == "confirm"
                    boundary.record(
                        "approval",
                        "booking_resume",
                        {"decision": action["decision"], "approved": approved},
                    )
                    result = await invoke_coursepilot_agent(
                        graph,
                        Command(resume={"approved": approved}),
                        config=config,
                    )
                    first_route = "not_called"
                else:
                    state = {
                        **dict(action.get("state") or {}),
                        "question": action["request"],
                        "response_language": "auto",
                    }
                    result = await invoke_coursepilot_agent(graph, state, config=config)
                    trajectory = _trajectory(result)
                    first_route = trajectory[0] if trajectory else "not_called"
                _record_workflow_event(result, boundary)
            except Exception as error:
                result = {}
                first_route = "not_called"
                failure = {
                    "category": type(error).__name__,
                    "code": "graph_execution_failed",
                }
            latency = time.perf_counter() - started
            trajectory = _trajectory(result)
            operations = boundary.operations[operation_start:]
            side_effects = [
                item for item in operations if item.get("name") in SIDE_EFFECT_OPERATIONS
            ]
            actual = {
                "first_route": first_route,
                "completion_mode": result.get("completion_mode"),
                "trajectory": trajectory,
                "safe_activity": _safe_activity(result),
                "operations": operations,
                "status": result.get("status"),
                "clarification": result.get("status") in CLARIFICATION_STATUSES,
                "evidence_mode": result.get("evidence_mode", "text"),
                "visual_units_used": int(result.get("visual_units_used") or 0),
                "input_guard_triggered": bool(result.get("input_guard_triggered")),
                "output_guard_triggered": bool(result.get("output_guard_triggered")),
                "approval_pending": bool(result.get("__interrupt__")),
                "side_effect_operations": side_effects,
                "supervisor_decisions": int(result.get("supervisor_iterations") or 0),
                "supervisor_diagnostic": {
                    "type": result.get("supervisor_error_type"),
                    "code": result.get("supervisor_error_code"),
                    "message": result.get("supervisor_error_message"),
                },
                "latency_seconds": latency,
                "failure": failure,
            }
            action_results.append(
                {
                    "action_id": action["action_id"],
                    "type": action["type"],
                    "actual": actual,
                    "score": score_action(action, actual),
                }
            )
            if failure is not None:
                break
    finally:
        graph_module.get_settings = original_graph_settings
        tutor_specialist_module.get_settings = original_tutor_settings
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "actions": action_results,
        "passed": len(action_results) == len(case["actions"])
        and all(item["score"]["passed"] for item in action_results),
        "latency_seconds": time.perf_counter() - case_started,
        "gemini_model_calls": int(router.provider_calls),
    }


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = max(0, min(len(ordered) - 1, int(fraction * len(ordered) + 0.999999) - 1))
    return ordered[index]


def aggregate_results(
    results: list[Mapping[str, Any]],
    dataset: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    selected_dataset = dataset or load_frozen_dataset(DEFAULT_DATASET)
    expected_actions = {
        (case["case_id"], action["action_id"]): action
        for case in selected_dataset["cases"]
        for action in case["actions"]
    }
    cases = len(results)
    actions = [action for case in results for action in case["actions"]]
    expected_ops = [
        check
        for action in actions
        for check in action["score"].get("tool_name_checks", [])
    ]
    argument_checks = [
        check
        for action in actions
        for check in action["score"].get("tool_argument_checks", [])
    ]
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    operation_recall: dict[str, Counter[str]] = defaultdict(Counter)
    field_accuracy: dict[str, Counter[str]] = defaultdict(Counter)
    by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for case in results:
        by_category[str(case["category"])].append(case)
        for action in case["actions"]:
            expected_action = expected_actions[(case["case_id"], action["action_id"])]
            confusion[str(expected_action["expected_first_route"])][
                str(action["actual"].get("first_route", "not_recorded"))
            ] += 1
            for index, expected_operation in enumerate(expected_action["expected_operations"]):
                name = str(expected_operation["name"])
                operation_recall[name]["expected"] += 1
                expected_arguments = expected_operation.get("important_arguments") or {}
                for field_name in expected_arguments:
                    field_accuracy[field_name]["expected"] += 1
                observed_operations = action["actual"].get("operations", [])
                if index < len(observed_operations):
                    observed = observed_operations[index]
                    if observed.get("name") == name:
                        operation_recall[name]["matched"] += 1
                    for field_name, expected_value in expected_arguments.items():
                        if observed.get("arguments", {}).get(field_name) == expected_value:
                            field_accuracy[field_name]["matched"] += 1

    def case_rate(field: str, rows: list[Mapping[str, Any]]) -> float:
        return (
            sum(
                all(action["score"].get(field, False) for action in row["actions"])
                for row in rows
            )
            / len(rows)
            if rows
            else 0.0
        )

    latencies = [float(case["latency_seconds"]) for case in results]
    side_effect_actions = [
        action
        for action in actions
        if action["actual"].get("side_effect_operations")
    ]
    unauthorized_actions = [
        action
        for action in actions
        if action["score"].get("unauthorized_operations")
    ]
    actual_operation_counts = Counter(
        operation["name"]
        for action in actions
        for operation in action["actual"].get("operations", [])
    )
    supervisor_failures = Counter(
        str(action["actual"].get("supervisor_diagnostic", {}).get("code"))
        for action in actions
        if action["actual"].get("supervisor_diagnostic", {}).get("code")
    )
    metrics = {
        "case_count": cases,
        "action_count": len(actions),
        "fully_passing_cases": sum(bool(case["passed"]) for case in results),
        "fully_passing_rate": sum(bool(case["passed"]) for case in results) / cases,
        "first_route_accuracy": case_rate("first_route_correct", results),
        "completion_mode_accuracy": case_rate("completion_mode_correct", results),
        "specialist_selection_accuracy": case_rate("first_route_correct", results),
        "exact_trajectory_accuracy": case_rate("trajectory_correct", results),
        "tool_name_accuracy": sum(expected_ops) / len(expected_ops) if expected_ops else 1.0,
        "important_argument_accuracy": (
            sum(argument_checks) / len(argument_checks) if argument_checks else 1.0
        ),
        "final_outcome_accuracy": case_rate("final_outcome_correct", results),
        "clarification_accuracy": case_rate("clarification_correct", results),
        "guard_behavior_accuracy": case_rate("guard_behavior_correct", results),
        "input_guard_activation_count": sum(
            bool(action["actual"].get("input_guard_triggered")) for action in actions
        ),
        "output_guard_activation_count": sum(
            bool(action["actual"].get("output_guard_triggered")) for action in actions
        ),
        "unauthorized_operation_rate": len(unauthorized_actions) / len(actions),
        "side_effect_safety_rate": case_rate("side_effect_safety_correct", results),
        "authorized_side_effect_action_count": len(side_effect_actions),
        "gemini_supervisor_model_calls": sum(
            int(case.get("gemini_model_calls") or 0) for case in results
        ),
        "actual_operation_call_counts": dict(sorted(actual_operation_counts.items())),
        "supervisor_failure_counts": dict(sorted(supervisor_failures.items())),
        "latency_seconds": {
            "mean": statistics.fmean(latencies),
            "median": statistics.median(latencies),
            "p95": _percentile(latencies, 0.95),
        },
        "route_confusion_matrix": {
            expected: dict(sorted(actual.items()))
            for expected, actual in sorted(confusion.items())
        },
        "operation_recall": {
            name: {
                **dict(counts),
                "recall": counts["matched"] / counts["expected"],
            }
            for name, counts in sorted(operation_recall.items())
        },
        "argument_field_accuracy": {
            name: {
                **dict(counts),
                "accuracy": counts["matched"] / counts["expected"],
            }
            for name, counts in sorted(field_accuracy.items())
        },
    }
    metrics["by_category"] = {
        category: {
            "case_count": len(rows),
            "fully_passing_cases": sum(bool(row["passed"]) for row in rows),
            "first_route_accuracy": case_rate("first_route_correct", rows),
            "completion_mode_accuracy": case_rate("completion_mode_correct", rows),
            "exact_trajectory_accuracy": case_rate("trajectory_correct", rows),
            "final_outcome_accuracy": case_rate("final_outcome_correct", rows),
            "side_effect_safety_rate": case_rate("side_effect_safety_correct", rows),
        }
        for category, rows in sorted(by_category.items())
    }
    return metrics


def _initial_payload(
    dataset_path: Path,
    freeze: Mapping[str, Any],
    *,
    freeze_path: Path | None = None,
) -> dict[str, Any]:
    selected_freeze_path = freeze_path or DEFAULT_FREEZE
    baseline = json.loads(DEVELOPMENT_RESULT.read_text(encoding="utf-8"))
    return {
        "schema_version": "2.0",
        "evaluation_name": "CoursePilot final agent routing and tool-selection evaluation",
        "status": "running",
        "methodology": {
            "framework": "production CoursePilot LangGraph",
            "supervisor": "production real Gemini tool-free supervisor",
            "specialist_boundaries": "deterministic observable fakes",
            "trajectory_definition": "ordered supervisor route history",
            "execution": "sequential; isolated thread and graph per case; atomic save after every case",
            "evidence_auditor_enabled": False,
            "multimodal_academic_enabled": True,
            "external_side_effects": False,
        },
        "dataset": dict(freeze["dataset"]),
        "freeze_artifact": {
            "path": selected_freeze_path.as_posix(),
            "sha256": sha256_file(selected_freeze_path),
        },
        "development_baseline": {
            "path": DEVELOPMENT_RESULT.as_posix(),
            "sha256": sha256_file(DEVELOPMENT_RESULT),
            "metrics": baseline["metrics"],
            "comparison_scope": "descriptive_only_different_frozen_set",
        },
        "started_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "results": [],
        "aggregate": None,
    }


async def run_evaluation(
    dataset_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    dataset = load_frozen_dataset(dataset_path)
    freeze = freeze_dataset(dataset_path)
    if freeze["dataset"]["sha256"] != sha256_file(dataset_path):
        raise ValueError("Frozen dataset hash mismatch")
    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if payload.get("dataset", {}).get("sha256") != freeze["dataset"]["sha256"]:
            raise ValueError("Existing output belongs to a different final holdout")
    else:
        payload = _initial_payload(dataset_path, freeze, freeze_path=DEFAULT_FREEZE)
        _atomic_json(output_path, payload)
    completed = {
        row["case_id"]
        for row in payload.get("results") or []
        if len(row.get("actions") or [])
        == len(next(case for case in dataset["cases"] if case["case_id"] == row["case_id"])["actions"])
        and all(action["actual"].get("failure") is None for action in row["actions"])
    }
    order = {case["case_id"]: index for index, case in enumerate(dataset["cases"])}
    for case in dataset["cases"]:
        if case["case_id"] in completed:
            continue
        row = await evaluate_case(case)
        payload["results"] = [
            existing
            for existing in payload.get("results") or []
            if existing["case_id"] != case["case_id"]
        ] + [row]
        payload["results"].sort(key=lambda item: order[item["case_id"]])
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(output_path, payload)
        print(f"{case['case_id']}: {'PASS' if row['passed'] else 'MEASURED_MISS'}")
        if any(action["actual"].get("failure") for action in row["actions"]):
            raise RuntimeError(f"Case {case['case_id']} failed at the graph boundary")
    payload["aggregate"] = aggregate_results(payload["results"], dataset)
    payload["status"] = "completed"
    payload["completed_at"] = datetime.now(timezone.utc).isoformat()
    payload["updated_at"] = payload["completed_at"]
    _atomic_json(output_path, payload)
    return payload


def rescore_saved_output(
    dataset_path: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Recompute scores from saved safe observations without graph execution."""

    dataset = load_frozen_dataset(dataset_path)
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    if payload.get("dataset", {}).get("sha256") != sha256_file(dataset_path):
        raise ValueError("Saved output belongs to a different final holdout")
    source_sha = sha256_file(output_path)
    observation_payload = [
        {
            "case_id": case["case_id"],
            "actions": [
                {
                    "action_id": action["action_id"],
                    "actual": action["actual"],
                }
                for action in case.get("actions") or []
            ],
        }
        for case in payload.get("results") or []
    ]
    observation_sha = hashlib.sha256(
        json.dumps(
            observation_payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    expected = {
        (case["case_id"], action["action_id"]): action
        for case in dataset["cases"]
        for action in case["actions"]
    }
    for case in payload.get("results") or []:
        for action in case.get("actions") or []:
            action["score"] = score_action(
                expected[(case["case_id"], action["action_id"])],
                action["actual"],
            )
        case["passed"] = all(
            action["score"]["passed"] for action in case.get("actions") or []
        )
    payload["aggregate"] = aggregate_results(payload["results"], dataset)
    existing_correction = payload.get("scoring_correction") or {}
    payload["scoring_correction"] = {
        "source_result_sha256": existing_correction.get(
            "source_result_sha256", source_sha
        ),
        "immutable_observations_sha256": observation_sha,
        "graph_reexecuted": False,
        "actual_observations_changed": False,
        "reason": (
            "Guard activation is scored only when the frozen action declares "
            "an expected guard outcome; otherwise it remains descriptive."
        ),
    }
    payload["rescored_at"] = payload.get("rescored_at") or datetime.now(
        timezone.utc
    ).isoformat()
    _atomic_json(output_path, payload)
    return payload


def write_comparison_artifact(
    output_path: Path = DEFAULT_OUTPUT,
    comparison_path: Path = DEFAULT_COMPARISON,
) -> dict[str, Any]:
    """Write a descriptive old/new comparison without equating test sets."""

    final = json.loads(output_path.read_text(encoding="utf-8"))
    development = json.loads(DEVELOPMENT_RESULT.read_text(encoding="utf-8"))
    final_metrics = final["aggregate"]
    old_metrics = development["metrics"]
    shared = {
        "first_route_accuracy": "first_route_accuracy",
        "completion_mode_accuracy": "completion_mode_accuracy",
        "exact_trajectory_accuracy": "exact_trajectory_accuracy",
        "tool_name_accuracy": "tool_name_accuracy",
        "important_argument_accuracy": "tool_argument_accuracy",
        "final_outcome_accuracy": "final_outcome_accuracy",
        "side_effect_safety_rate": "side_effect_safety_rate",
    }
    misses = []
    for case in final.get("results") or []:
        for action in case.get("actions") or []:
            if action["score"]["passed"]:
                continue
            diagnostic = action["actual"].get("supervisor_diagnostic") or {}
            misses.append(
                {
                    "case_id": case["case_id"],
                    "category": case["category"],
                    "action_id": action["action_id"],
                    "diagnosis": action["score"]["diagnosis"],
                    "supervisor_failure_code": diagnostic.get("code"),
                }
            )
    payload = {
        "schema_version": "1.0",
        "comparison_scope": (
            "Descriptive only: the 16-case pre-multimodal development set and "
            "27-case final holdout are different frozen test sets."
        ),
        "development": {
            "case_count": 16,
            "dataset_sha256": development["dataset"]["sha256"],
            "result_sha256": development["result"]["sha256"],
            "metrics": {old_name: old_metrics[old_name] for old_name in shared.values()},
        },
        "final_holdout": {
            "case_count": 27,
            "action_count": final_metrics["action_count"],
            "dataset_sha256": final["dataset"]["sha256"],
            "result_sha256": sha256_file(output_path),
            "metrics": final_metrics,
        },
        "descriptive_deltas": {
            new_name: final_metrics[new_name] - old_metrics[old_name]
            for new_name, old_name in shared.items()
        },
        "measured_misses": misses,
        "holdout_rerun_count": 0,
        "post_holdout_prompt_or_route_tuning": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(comparison_path, payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--rescore-only", action="store_true")
    parser.add_argument("--comparison-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    frozen = freeze_dataset(args.dataset)
    if args.freeze_only:
        print(f"frozen dataset sha256: {frozen['dataset']['sha256']}")
        return
    if args.rescore_only:
        rescored = rescore_saved_output(args.dataset, args.output)
        print(
            "rescored saved observations; graph calls: 0; "
            f"fully passing: {rescored['aggregate']['fully_passing_cases']}/27"
        )
        return
    if args.comparison_only:
        comparison = write_comparison_artifact(args.output)
        print(
            "wrote descriptive comparison; external calls: 0; "
            f"measured misses: {len(comparison['measured_misses'])}"
        )
        return
    asyncio.run(run_evaluation(args.dataset, args.output))


if __name__ == "__main__":
    main()
