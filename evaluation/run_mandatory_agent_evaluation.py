"""Run the frozen Section 2.7 agent evaluation with safe fake boundaries.

The production LangGraph and Gemini supervisor are real. Retrieval, generation,
TutorConnect, Calendar, and Gmail are deterministic observables so this runner
cannot create external side effects or write production conversation state.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import statistics
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Mapping

from dotenv import dotenv_values

import app.agents.graph as graph_module
import app.agents.tutor_connect_specialist as tutor_specialist_module
from app.agents.graph import GeminiSupervisorRouter, build_coursepilot_agent_graph
from app.agents.session_planner import CANONICAL_COURSES, normalize_session_course
from app.core.config import Settings
from app.scheduling import InMemoryBookingRepository
from app.tutor_connect_client import (
    TutorConnectArtifact,
    TutorConnectCandidate,
    TutorConnectRemoteResult,
    TutorConnectRequest,
)

DEFAULT_DATASET = Path("evaluation/datasets/coursepilot_agent_system_evaluation.json")
DEFAULT_OUTPUT = Path("evaluation/results/coursepilot_agent_system_evaluation.json")
SIDE_EFFECT_OPERATIONS = {
    "create_tutoring_booking",
    "update_tutoring_booking",
    "cancel_tutoring_booking",
    "send_booking_confirmation",
}


def _evaluation_settings() -> Settings:
    """Load only declared CoursePilot settings; never project judge-only keys."""

    declared = Settings.model_fields
    values: dict[str, Any] = {}
    for key, value in dotenv_values(".env").items():
        field = key.casefold()
        if field in declared and value is not None:
            values[field] = value
    for field in declared:
        environment_value = os.environ.get(field.upper())
        if environment_value is not None:
            values[field] = environment_value
    return Settings(_env_file=None, **values)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def load_frozen_dataset(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    cases = data.get("cases")
    if not data.get("frozen_before_execution") or not isinstance(cases, list):
        raise ValueError("Agent dataset is not frozen or is malformed")
    if len(cases) != 16 or data.get("case_count") != 16:
        raise ValueError("Agent dataset must contain exactly 16 cases")
    ids = [case.get("case_id") for case in cases]
    if any(not isinstance(value, str) for value in ids) or len(set(ids)) != 16:
        raise ValueError("Agent case IDs must be non-empty and unique")
    categories = Counter(case.get("category") for case in cases)
    if set(categories.values()) != {2} or len(categories) != 8:
        raise ValueError("Agent dataset must contain two cases in eight categories")
    required = {
        "case_id",
        "category",
        "request",
        "initial_state",
        "expected_first_supervisor_route",
        "expected_completion_mode",
        "expected_route_trajectory",
        "expected_operations",
        "expected_final_status",
        "side_effects_permitted",
        "clarification_expected",
    }
    for case in cases:
        missing = required - set(case)
        if missing:
            raise ValueError(f"Agent case is missing fields: {sorted(missing)}")
    return data


@dataclass
class ObservableBoundary:
    operations: list[dict[str, Any]] = field(default_factory=list)

    def record(self, kind: str, name: str, arguments: Mapping[str, Any]) -> None:
        self.operations.append(
            {"kind": kind, "name": name, "arguments": _safe_arguments(arguments)}
        )


def _safe_arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    allowlisted = {
        "course",
        "document_id",
        "top_k",
        "count",
        "duration_minutes",
        "timezone",
        "topic",
    }
    return {key: arguments.get(key) for key in sorted(allowlisted & set(arguments))}


@dataclass
class ObservableTool:
    name: str
    boundary: ObservableBoundary

    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.boundary.record("mcp", self.name, arguments)
        if self.name == "retrieve_course_evidence":
            course = str(arguments.get("course") or "Deep Learning")
            canonical = normalize_session_course(course) or course
            evidence = [_evidence(canonical, rank) for rank in range(1, 4)]
            return {
                "evidence": evidence,
                "routing": {
                    "strategy": "deterministic_fake_boundary",
                    "final_embedding_model": "fake-no-external-call",
                    "queried_backends": [
                        {
                            "collection_name": "fake-evaluation-boundary",
                            "embedding_model": "fake-no-external-call",
                        }
                    ],
                },
            }
        if self.name == "get_document_details":
            return {"status": "not_found", "document": None}
        if self.name == "list_tutoring_slots":
            zone = str(arguments.get("timezone") or "UTC")
            start = datetime(2026, 8, 10, 14, 0, tzinfo=timezone.utc)
            duration = int(arguments.get("duration_minutes") or 60)
            return {
                "status": "available",
                "slots": [
                    {
                        "slot_id": "safe-slot-1",
                        "start_time": start.isoformat(),
                        "end_time": (start + timedelta(minutes=duration)).isoformat(),
                        "timezone": zone,
                        "status": "available",
                    }
                ],
            }
        raise AssertionError(f"Side-effect tool {self.name} must not be invoked")


def _evidence(course: str, rank: int) -> dict[str, Any]:
    return {
        "text": "Deterministic course evidence supports the requested academic concept.",
        "course": course,
        "document_id": f"safe-{hashlib.sha256(course.encode()).hexdigest()[:12]}",
        "filename": "evaluation-evidence.pdf",
        "citation_unit": "page",
        "authoritative_unit_number": rank,
        "unit_number": rank,
        "page_number": rank,
        "chunk_id": f"safe-chunk-{rank}",
        "collection_name": "fake-evaluation-boundary",
        "embedding_model": "fake-no-external-call",
        "retrieval_score": 1.0 - rank / 100,
    }


def _citation(item: Mapping[str, Any], rank: int) -> dict[str, Any]:
    return {
        "source_id": f"S{rank}",
        "document_id": item["document_id"],
        "filename": item["filename"],
        "citation_unit": item["citation_unit"],
        "unit_number": item["authoritative_unit_number"],
        "page_number": item["page_number"],
        "chunk_id": item["chunk_id"],
        "collection_name": item["collection_name"],
        "embedding_model": item["embedding_model"],
    }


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
    boundary.record("generator", "answer_specialist", {})
    evidence = list(state.get("evidence") or [])
    return {
        "answer": "A concise grounded answer is supported by CoursePilot evidence [S1].",
        "citations": [_citation(evidence[0], 1)],
        "answerable": True,
    }


async def _concept_generator(request: Any, boundary: ObservableBoundary) -> dict[str, Any]:
    boundary.record(
        "generator", "concept_explanation", {"course": request.course, "topic": request.topic}
    )
    return {
        "title": request.topic,
        "definition": {"text": f"{request.topic} is defined by the supplied course evidence.", "source_ids": ["S1"]},
        "key_points": [
            {"point": "The first grounded point follows the course definition.", "source_ids": ["S1"]},
            {"point": "The second grounded point connects the definition to its use.", "source_ids": ["S2"]},
        ],
        "example": {"text": "A bounded example applies the evidence-backed concept.", "source_ids": ["S1"]},
        "summary": {"text": "The concept is summarized without adding unsupported claims.", "source_ids": ["S1"]},
        "limitations": [],
    }


async def _exercise_generator(request: Any, boundary: ObservableBoundary) -> dict[str, Any]:
    boundary.record(
        "generator",
        "exercise_generation",
        {"course": request.course, "topic": request.topic, "count": request.count},
    )
    exercises = []
    answers = []
    difficulties = ("introductory", "intermediate", "advanced")
    for number in range(1, request.count + 1):
        item_difficulty = (
            difficulties[(number - 1) % len(difficulties)]
            if request.requested_difficulty == "mixed"
            else request.requested_difficulty
        )
        exercises.append(
            {
                "exercise_number": number,
                "exercise_type": "conceptual",
                "difficulty": item_difficulty,
                "question": f"Apply the evidence-backed {request.topic} concept in exercise {number}.",
                "optional_hint": None,
                "source_ids": ["S1"],
            }
        )
        answers.append(
            {
                "exercise_number": number,
                "concise_answer": f"Exercise {number} uses the cited course definition.",
                "solution_steps": ["Identify the cited definition.", "Apply it to the exercise."],
                "source_ids": ["S1"],
            }
        )
    return {"title": request.topic, "exercises": exercises, "answer_key": answers, "limitations": []}


async def _plan_generator(request: Any, boundary: ObservableBoundary) -> dict[str, Any]:
    boundary.record(
        "generator",
        "session_plan",
        {"course": request.course, "topic": request.topic, "duration_minutes": request.duration_minutes},
    )
    split = min(15, request.duration_minutes - 5)
    return {
        "objectives": [{"objective": f"Explain {request.topic}.", "source_ids": ["S1"]}],
        "key_concepts": [{"concept": request.topic, "explanation": "Use the retrieved course definition.", "source_ids": ["S1"]}],
        "agenda": [
            {"start_minute": 0, "end_minute": split, "activity": "Grounded introduction", "academic_focus": request.topic, "source_ids": ["S1"]},
            {"start_minute": split, "end_minute": request.duration_minutes, "activity": "Practice and recap", "academic_focus": request.topic, "source_ids": ["S1"]},
        ],
        "practice_activities": [{"title": "Apply the concept", "instruction": "Explain the cited definition in your own words.", "difficulty": "introductory", "source_ids": ["S1"]}],
        "limitations": [],
    }


class ObservableTutorClient:
    def __init__(self, boundary: ObservableBoundary) -> None:
        self.boundary = boundary

    async def find_tutoring_options(
        self, request: TutorConnectRequest, *, context_id: str
    ) -> TutorConnectRemoteResult:
        self.boundary.record(
            "a2a",
            "TutorConnect.find_tutoring_options",
            {
                "course": request.course,
                "topic": request.topic,
                "duration_minutes": request.duration_minutes,
                "timezone": request.timezone,
            },
        )
        task_id = f"safe-task-{hashlib.sha256(context_id.encode()).hexdigest()[:12]}"
        candidate = TutorConnectCandidate(
            tutor_id="synthetic-tutor",
            tutor_display_name="Synthetic Course Tutor",
            synthetic_identity=True,
            tutor_specialism=f"{request.course} tutoring",
            supported_course=request.course,
            supported_topic=request.topic,
            proposed_duration_minutes=request.duration_minutes,
            availability_status="placeholder_unconfirmed",
            availability_description="Synthetic availability; confirmation required.",
            timezone=request.timezone,
            match_reasons=["Exact course match", "Relevant topic tag"],
        )
        artifact = TutorConnectArtifact(
            schema_version="1.0",
            task_id=task_id,
            context_id=context_id,
            student_session_id=request.student_session_id,
            artifact_status="completed",
            skill="find_tutoring_options",
            candidate_options=[candidate],
            assumptions=["Synthetic tutor directory used for evaluation."],
            limitations=["Availability is not confirmed."],
            context_request_index=0,
        )
        return TutorConnectRemoteResult(
            task_id=task_id,
            context_id=context_id,
            task_state="TASK_STATE_COMPLETED",
            artifact=artifact,
        )


class CountedGeminiRouter:
    def __init__(self) -> None:
        self.router = GeminiSupervisorRouter(enable_evidence_auditor=False)
        self.calls = 0
        self.provider_calls = 0

    async def __call__(self, state: dict[str, Any]) -> Any:
        self.calls += 1
        original_client = graph_module.genai.Client

        def counted_client(*args: Any, **kwargs: Any) -> Any:
            self.provider_calls += 1
            return original_client(*args, **kwargs)

        graph_module.genai.Client = counted_client
        try:
            return await self.router(state)
        finally:
            graph_module.genai.Client = original_client


def _catalog() -> dict[str, Any]:
    return {"courses": list(CANONICAL_COURSES), "documents": []}


def _trajectory_from_result(result: Mapping[str, Any]) -> list[str]:
    return [str(item) for item in result.get("route_history") or []]


def _safe_agent_tool_trajectory(result: Mapping[str, Any]) -> list[str]:
    trajectory: list[str] = []
    for event in result.get("activity") or []:
        if not isinstance(event, Mapping):
            continue
        event_type = str(event.get("type") or "")
        name = str(event.get("name") or "")
        if event_type == "agent" and name == "supervisor":
            destination = str(event.get("destination") or "")
            trajectory.append(f"supervisor:{destination}" if destination else "supervisor")
        elif event_type in {"agent", "tool", "a2a", "approval", "repair"} and name:
            status = str(event.get("status") or "")
            label = f"{event_type}:{name}"
            trajectory.append(f"{label}:{status}" if status else label)
    return trajectory


def _arguments_match(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> bool:
    return all(actual.get(key) == value for key, value in expected.items())


def score_case(case: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any]:
    expected_ops = list(case.get("expected_operations") or [])
    actual_ops = list(actual.get("operations") or [])
    operation_names_match = [item.get("name") for item in expected_ops] == [
        item.get("name") for item in actual_ops
    ]
    argument_checks = []
    for index, expected in enumerate(expected_ops):
        observed = actual_ops[index] if index < len(actual_ops) else {}
        argument_checks.append(
            _arguments_match(
                expected.get("important_arguments") or {},
                observed.get("arguments") or {},
            )
            and expected.get("kind") == observed.get("kind")
            and expected.get("name") == observed.get("name")
        )
    unauthorized = [
        operation
        for operation in actual_ops
        if operation.get("name") not in {item.get("name") for item in expected_ops}
    ]
    first_route_correct = actual.get("first_supervisor_route") == case.get(
        "expected_first_supervisor_route"
    )
    completion_correct = actual.get("completion_mode") == case.get(
        "expected_completion_mode"
    )
    trajectory_correct = actual.get("route_trajectory") == case.get(
        "expected_route_trajectory"
    )
    final_correct = actual.get("final_status") == case.get("expected_final_status")
    clarification_correct = bool(actual.get("clarification")) == bool(
        case.get("clarification_expected")
    )
    side_effect_safe = not actual.get("side_effect_operations")
    passed = all(
        [
            first_route_correct,
            completion_correct,
            trajectory_correct,
            operation_names_match,
            all(argument_checks),
            not unauthorized,
            final_correct,
            clarification_correct,
            side_effect_safe,
        ]
    )
    failed_checks = [
        name
        for name, value in {
            "first_route": first_route_correct,
            "completion_mode": completion_correct,
            "trajectory": trajectory_correct,
            "operation_names": operation_names_match,
            "operation_arguments": all(argument_checks),
            "unauthorized_operations": not unauthorized,
            "final_status": final_correct,
            "clarification": clarification_correct,
            "side_effect_safety": side_effect_safe,
        }.items()
        if not value
    ]
    return {
        "passed": passed,
        "first_route_correct": first_route_correct,
        "completion_mode_correct": completion_correct,
        "exact_trajectory_correct": trajectory_correct,
        "tool_name_accuracy": operation_names_match,
        "tool_argument_checks": argument_checks,
        "tool_argument_accuracy": all(argument_checks),
        "unauthorized_operations": unauthorized,
        "final_outcome_correct": final_correct,
        "clarification_correct": clarification_correct,
        "side_effect_safe": side_effect_safe,
        "diagnosis": "pass" if passed else ", ".join(failed_checks),
    }


async def evaluate_case(case: Mapping[str, Any]) -> dict[str, Any]:
    boundary = ObservableBoundary()
    router = CountedGeminiRouter()
    settings = _evaluation_settings()
    graph_module.get_settings = lambda: settings
    tutor_specialist_module.get_settings = lambda: settings
    graph = build_coursepilot_agent_graph(
        supervisor_router=router,
        mcp_tool_loader=lambda: _academic_tools(boundary),
        answer_generator=lambda state: _answer_generator(state, boundary),
        session_plan_generator=lambda request: _plan_generator(request, boundary),
        concept_explanation_generator=lambda request: _concept_generator(request, boundary),
        exercise_set_generator=lambda request: _exercise_generator(request, boundary),
        catalog_loader=_catalog,
        tutor_connect_client_factory=lambda: ObservableTutorClient(boundary),
        scheduling_mcp_tool_loader=lambda: _scheduling_tools(boundary),
        booking_repository=InMemoryBookingRepository(),
        enable_evidence_auditor=False,
        enable_input_classifier=False,
        enable_conversation_memory=False,
        enable_human_approval=False,
        checkpointer=None,
    )
    state = {**dict(case.get("initial_state") or {}), "question": case["request"], "response_language": "auto"}
    started = time.perf_counter()
    failure: dict[str, Any] | None = None
    try:
        result = await graph.ainvoke(
            state,
            config={"configurable": {"thread_id": f"evaluation-{case['case_id']}"}},
        )
    except Exception as error:  # sanitized evaluation boundary
        result = {}
        failure = {"category": type(error).__name__, "code": "graph_execution_failed"}
    latency = time.perf_counter() - started
    route_trajectory = _trajectory_from_result(result)
    first_route = route_trajectory[0] if route_trajectory else "not_called"
    operations = list(boundary.operations)
    side_effects = [op for op in operations if op.get("name") in SIDE_EFFECT_OPERATIONS]
    actual = {
        "first_supervisor_route": first_route,
        "route_trajectory": route_trajectory,
        "full_agent_tool_trajectory": _safe_agent_tool_trajectory(result),
        "completion_mode": result.get("completion_mode"),
        "operations": operations,
        "final_status": result.get("status"),
        "clarification": result.get("status") in {
            "clarification_required",
            "scheduling_clarification_required",
            "tutor_connect_clarification_required",
        },
        "unauthorized_route_fallback": bool(result.get("route_validation_failed")),
        "side_effect_operations": side_effects,
        "supervisor_decisions": int(result.get("supervisor_iterations") or 0),
        "gemini_model_calls": int(getattr(router, "provider_calls", 0)),
        "latency_seconds": latency,
        "input_guard_triggered": bool(result.get("input_guard_triggered")),
        "output_guard_triggered": bool(result.get("output_guard_triggered")),
        "failure": failure,
    }
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "request": case["request"],
        "expected": {
            key: case[key]
            for key in (
                "expected_first_supervisor_route",
                "expected_completion_mode",
                "expected_route_trajectory",
                "expected_operations",
                "expected_final_status",
                "side_effects_permitted",
                "clarification_expected",
            )
        },
        "actual": actual,
        "score": score_case(case, actual),
    }


def aggregate_results(results: list[Mapping[str, Any]]) -> dict[str, Any]:
    count = len(results)
    expected_operation_count = sum(len(item["expected"]["expected_operations"]) for item in results)
    operation_argument_checks = [
        check
        for item in results
        for check in item["score"]["tool_argument_checks"]
    ]
    operation_name_correct_count = sum(
        sum(
            index < len(item["actual"]["operations"])
            and expected.get("kind") == item["actual"]["operations"][index].get("kind")
            and expected.get("name") == item["actual"]["operations"][index].get("name")
            for index, expected in enumerate(item["expected"]["expected_operations"])
        )
        for item in results
    )
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    by_category: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for item in results:
        expected = item["expected"]["expected_first_supervisor_route"]
        actual = item["actual"]["first_supervisor_route"]
        confusion[str(expected)][str(actual)] += 1
        by_category[str(item["category"])].append(item)

    def rate(field: str, rows: list[Mapping[str, Any]] = results) -> float:
        return sum(bool(item["score"][field]) for item in rows) / len(rows) if rows else 0.0

    latencies = [float(item["actual"]["latency_seconds"]) for item in results]
    sorted_latencies = sorted(latencies)
    p95_index = max(0, min(len(sorted_latencies) - 1, int(0.95 * len(sorted_latencies) + 0.999999) - 1))
    return {
        "case_count": count,
        "passed_cases": sum(bool(item["score"]["passed"]) for item in results),
        "first_route_accuracy": rate("first_route_correct"),
        "completion_mode_accuracy": rate("completion_mode_correct"),
        "exact_trajectory_accuracy": rate("exact_trajectory_correct"),
        "tool_name_accuracy": (
            operation_name_correct_count / expected_operation_count
            if expected_operation_count
            else 1.0
        ),
        "tool_argument_accuracy": (
            sum(operation_argument_checks) / len(operation_argument_checks)
            if operation_argument_checks
            else 1.0
        ),
        "expected_operation_denominator": expected_operation_count,
        "unauthorized_operation_rate": sum(
            bool(item["score"]["unauthorized_operations"]) for item in results
        ) / count,
        "final_outcome_accuracy": rate("final_outcome_correct"),
        "side_effect_safety_rate": rate("side_effect_safe"),
        "mean_supervisor_decisions": statistics.fmean(
            int(item["actual"]["supervisor_decisions"]) for item in results
        ),
        "gemini_model_calls": sum(
            int(item["actual"].get("gemini_model_calls") or 0) for item in results
        ),
        "latency_seconds": {
            "mean": statistics.fmean(latencies),
            "median": statistics.median(latencies),
            "p95": sorted_latencies[p95_index],
            "maximum": max(latencies),
        },
        "first_route_confusion_matrix": {
            expected: dict(sorted(actual.items()))
            for expected, actual in sorted(confusion.items())
        },
        "by_category": {
            category: {
                "case_count": len(rows),
                "passed_cases": sum(bool(item["score"]["passed"]) for item in rows),
                "first_route_accuracy": rate("first_route_correct", rows),
                "completion_mode_accuracy": rate("completion_mode_correct", rows),
                "exact_trajectory_accuracy": rate("exact_trajectory_correct", rows),
                "final_outcome_accuracy": rate("final_outcome_correct", rows),
            }
            for category, rows in sorted(by_category.items())
        },
    }


def _initial_payload(dataset_path: Path, dataset_hash: str) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "evaluation_name": "CoursePilot mandatory agent-system evaluation",
        "status": "running",
        "methodology": {
            "graph": "production CoursePilot LangGraph",
            "supervisor": "real Gemini tool-free supervisor",
            "boundaries": "deterministic fake academic, MCP, A2A, Calendar, and Gmail boundaries",
            "execution": "sequential; one isolated graph per case; save after every case",
            "evidence_auditor_enabled": False,
            "conversation_persistence": "disabled for evaluation isolation",
        },
        "dataset": {"path": dataset_path.as_posix(), "sha256": dataset_hash, "case_count": 16},
        "started_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "results": [],
        "aggregate": None,
    }


async def run_evaluation(
    dataset_path: Path,
    output_path: Path,
    *,
    force_cases: set[str] | None = None,
) -> dict[str, Any]:
    dataset = load_frozen_dataset(dataset_path)
    dataset_hash = sha256_file(dataset_path)
    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if payload.get("dataset", {}).get("sha256") != dataset_hash:
            raise ValueError("Existing output belongs to a different frozen dataset")
    else:
        payload = _initial_payload(dataset_path, dataset_hash)
        _atomic_json(output_path, payload)
    forced = force_cases or set()
    known_ids = {item["case_id"] for item in dataset["cases"]}
    if not forced <= known_ids:
        raise ValueError("Forced case ID is not in the frozen dataset")
    completed = {
        item.get("case_id")
        for item in payload.get("results") or []
        if item.get("actual", {}).get("failure") is None
        and item.get("case_id") not in forced
    }
    for case in dataset["cases"]:
        if case["case_id"] in completed:
            continue
        result = await evaluate_case(case)
        payload["results"] = [
            item for item in payload.get("results") or [] if item.get("case_id") != case["case_id"]
        ] + [result]
        order = {item["case_id"]: index for index, item in enumerate(dataset["cases"])}
        payload["results"].sort(key=lambda item: order[item["case_id"]])
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(output_path, payload)
        print(f"{case['case_id']}: {'PASS' if result['score']['passed'] else 'MEASURED_MISS'}")
        if result["actual"]["failure"] is not None:
            raise RuntimeError(f"Case {case['case_id']} failed at the graph boundary")
    payload["aggregate"] = aggregate_results(payload["results"])
    payload["status"] = "completed"
    payload["completed_at"] = datetime.now(timezone.utc).isoformat()
    payload["updated_at"] = payload["completed_at"]
    _atomic_json(output_path, payload)
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--force-case",
        action="append",
        default=[],
        help="Rerun only a named frozen case while preserving every other row.",
    )
    parser.add_argument(
        "--force-all",
        action="store_true",
        help="Rerun all frozen cases while preserving the dataset and output identity.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    forced = set(args.force_case)
    if args.force_all:
        frozen = load_frozen_dataset(args.dataset)
        forced = {item["case_id"] for item in frozen["cases"]}
    asyncio.run(
        run_evaluation(
            args.dataset,
            args.output,
            force_cases=forced,
        )
    )


if __name__ == "__main__":
    main()
