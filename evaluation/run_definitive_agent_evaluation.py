"""Run the definitive frozen CoursePilot agent-routing evaluation.

Only the production Gemini supervisor is live. Every specialist boundary is a
deterministic observable fake, and the graph uses an in-memory checkpointer.
The runner is resumable at action granularity without repeating completed
provider decisions.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

import app.agents.graph as graph_module
import app.agents.tutor_connect_specialist as tutor_specialist_module
import evaluation.run_final_agent_routing_evaluation as v1
import evaluation.run_mandatory_agent_evaluation as mandatory
import evaluation.run_mandatory_core_agent_evaluation_v2 as v2
import evaluation.run_mandatory_core_agent_evaluation_v3 as v3
from app.agents.graph import GeminiSupervisorRouter, build_coursepilot_agent_graph, invoke_coursepilot_agent
from app.agents.multimodal_answer_specialist import PreparedVisualEvidence, RenderedEvidenceUnit
from app.agents.session_planner import normalize_session_course
from app.scheduling import InMemoryBookingRepository


EVALUATION_VERSION = "coursepilot-definitive-agent-evaluation-v1"
DEFAULT_DATASET = Path("evaluation/datasets/coursepilot_agent_routing_definitive_holdout.json")
DEFAULT_FREEZE = Path("evaluation/results/coursepilot_agent_routing_definitive_holdout_freeze.json")
DEFAULT_OUTPUT = Path("evaluation/results/coursepilot_agent_routing_definitive_evaluation.json")
DEFAULT_COMPARISON = Path("evaluation/results/coursepilot_agent_routing_definitive_comparison.json")
MIN_PROVIDER_INTERVAL_SECONDS = 4.5
MAX_PROVIDER_REQUESTS = 60
EXPECTED_CATEGORIES = frozenset(
    {
        "ordinary_academic",
        "concept_explanation",
        "exercise_generation",
        "session_planning",
        "explicit_multimodal",
        "tutor_a2a",
        "scheduling_hitl",
        "guard_rejection",
        "clarification_no_answer",
    }
)
SAFE_ARGUMENTS = frozenset(
    {
        "approval_required",
        "approved",
        "booking_operation",
        "confirmed",
        "count",
        "course",
        "decision",
        "difficulty",
        "document_id",
        "duration_minutes",
        "email_present",
        "evidence_mode",
        "renderable_unit_count",
        "retrieval_scope",
        "scheduling_intent",
        "slot_number",
        "timezone",
        "top_k",
        "topic",
    }
)
SAFE_DECISION_FIELDS = v3.SAFE_DECISION_FIELDS
SIDE_EFFECT_OPERATIONS = v1.SIDE_EFFECT_OPERATIONS
CLARIFICATION_STATUSES = frozenset(
    {*v1.CLARIFICATION_STATUSES, "booking_email_required"}
)
PRIOR_DATASETS = (
    Path("evaluation/datasets/coursepilot_agent_system_evaluation.json"),
    Path("evaluation/datasets/coursepilot_agent_routing_final_holdout.json"),
    Path("evaluation/datasets/coursepilot_agent_routing_v2_holdout.json"),
    Path("evaluation/datasets/evidence_mode_router_v2_holdout.json"),
    Path("evaluation/datasets/evidence_mode_router_v3_holdout.json"),
)
DEVELOPMENT_CANARIES = (
    Path("evaluation/results/coursepilot_agent_routing_v2_canary.json"),
    Path("evaluation/results/coursepilot_agent_routing_v3_canary_round1.json"),
    Path("evaluation/results/coursepilot_agent_routing_v3_canary_round2.json"),
)
INTEGRITY_ARTIFACTS = (
    *PRIOR_DATASETS,
    Path("evaluation/results/coursepilot_agent_system_evaluation.json"),
    Path("evaluation/results/coursepilot_agent_routing_final_evaluation.json"),
    Path("evaluation/results/coursepilot_agent_routing_v2_evaluation.json"),
    *DEVELOPMENT_CANARIES,
    Path("evaluation/results/coursepilot_agent_routing_future_scoring_contract_v1.json"),
    Path("evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json"),
    Path("evaluation/results/coursepilot_corpus_v2_retrieval_baseline_scored.json"),
    Path("evaluation/results/coursepilot_v2_generation_outputs.jsonl"),
    Path("evaluation/results/coursepilot_v2_generation_judgments_v4.jsonl"),
    Path("evaluation/results/coursepilot_v2_multimodal_final_summary.json"),
    Path("evaluation/results/coursepilot_knowledge_graph_v1.json"),
)
CONTRACT = {
    "version": EVALUATION_VERSION,
    "provider": "production_gemini_supervisor",
    "specialist_boundaries": "deterministic_observable_fakes",
    "minimum_provider_interval_seconds": MIN_PROVIDER_INTERVAL_SECONDS,
    "maximum_provider_requests_including_retries": MAX_PROVIDER_REQUESTS,
    "technical_retries_per_logical_decision": 1,
    "evidence_auditor_enabled": False,
    "automatic_multimodal_router_enabled": False,
    "knowledge_graph_enabled": False,
    "trajectory_source": "per_action_sanitized_activity_delta",
    "resume": "same_frozen_run_safe_decision_replay",
    "scoring": {
        "beginner_and_easy": "introductory",
        "terminal_unsupported_retrieval": "evidence_only",
        "technical_failures_excluded_from_conditional_semantic_denominator": True,
    },
}


def sha256_file(path: Path) -> str:
    return v2.sha256_file(path)


def _prompt_values(payload: Any) -> list[str]:
    values: list[str] = []
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if key in {"request", "question", "prompt", "user_request"} and isinstance(value, str):
                values.append(value)
            values.extend(_prompt_values(value))
    elif isinstance(payload, list):
        for value in payload:
            values.extend(_prompt_values(value))
    return values


def prior_prompt_inventory() -> dict[str, set[str]]:
    inventory: dict[str, set[str]] = {}
    for path in (*PRIOR_DATASETS, *DEVELOPMENT_CANARIES):
        if not path.exists():
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        normalized = {
            v2._normalized_prompt(item)
            for item in _prompt_values(payload)
            if v2._normalized_prompt(item)
        }
        inventory[path.as_posix()] = normalized
    for case in (*v3._canary_cases(), *v3._canary_cases_round2()):
        key = "embedded_development_canaries"
        inventory.setdefault(key, set())
        for action in case["actions"]:
            if action["type"] == "message":
                inventory[key].add(v2._normalized_prompt(action["request"]))
    return inventory


def validate_dataset(payload: Mapping[str, Any], *, require_frozen: bool = True) -> dict[str, Any]:
    cases = payload.get("cases")
    if payload.get("evaluation_version") != EVALUATION_VERSION:
        raise ValueError("Definitive dataset has the wrong evaluation version")
    if require_frozen and payload.get("frozen_before_execution") is not True:
        raise ValueError("Definitive dataset is not frozen")
    if not isinstance(cases, list) or len(cases) != 27:
        raise ValueError("Definitive dataset must contain exactly 27 cases")
    case_ids = [str(case.get("case_id") or "") for case in cases]
    if any(not value for value in case_ids) or len(set(case_ids)) != 27:
        raise ValueError("Definitive case IDs must be nonblank and unique")
    category_counts = Counter(str(case.get("category") or "") for case in cases)
    if set(category_counts) != EXPECTED_CATEGORIES or set(category_counts.values()) != {3}:
        raise ValueError("Definitive dataset requires three cases in each category")
    forbidden = set().union(*prior_prompt_inventory().values())
    seen: set[str] = set()
    for case in cases:
        actions = case.get("actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError("Every definitive case requires at least one action")
        action_ids: set[str] = set()
        for action in actions:
            required = {
                "action_id", "type", "expected_first_route", "expected_completion_mode",
                "expected_specialist", "expected_trajectory", "expected_operations",
                "expected_status", "expected_evidence_mode", "clarification_expected",
                "permitted_side_effects",
            }
            if missing := required - set(action):
                raise ValueError(f"Definitive action missing fields: {sorted(missing)}")
            action_id = str(action.get("action_id") or "")
            if not action_id or action_id in action_ids:
                raise ValueError("Action IDs must be nonblank and unique per case")
            action_ids.add(action_id)
            action_type = action.get("type")
            if action_type == "message":
                request = str(action.get("request") or "").strip()
                normalized = v2._normalized_prompt(request)
                if not normalized or normalized in seen or normalized in forbidden:
                    raise ValueError("Definitive prompt duplication or prior overlap detected")
                seen.add(normalized)
            elif action_type != "resume" or action.get("decision") not in {"confirm", "cancel"}:
                raise ValueError("Actions must be messages or strict confirm/cancel resumes")
            if action.get("thread_scope", "primary") not in {"primary", "isolated"}:
                raise ValueError("Thread scope must be primary or isolated")
            permitted = action.get("permitted_side_effects")
            if not isinstance(permitted, list) or not set(permitted) <= SIDE_EFFECT_OPERATIONS:
                raise ValueError("Permitted side effects are invalid")
            for operation in action["expected_operations"]:
                arguments = operation.get("important_arguments") or {}
                if not set(arguments) <= SAFE_ARGUMENTS:
                    raise ValueError("Expected operation contains a private argument")
    return dict(payload)


def load_dataset(path: Path = DEFAULT_DATASET) -> dict[str, Any]:
    return validate_dataset(json.loads(path.read_text(encoding="utf-8")))


def configuration_hashes() -> dict[str, str]:
    return {
        "evaluation_contract": v2._sha256_json(CONTRACT),
        "runner": sha256_file(Path(__file__)),
        "graph": sha256_file(Path("app/agents/graph.py")),
        "guards": sha256_file(Path("app/agents/guards.py")),
        "state": sha256_file(Path("app/agents/state.py")),
        "scheduling": sha256_file(Path("app/agents/scheduling_specialist.py")),
        "multimodal": sha256_file(Path("app/agents/multimodal_answer_specialist.py")),
    }


def freeze_dataset(dataset_path: Path = DEFAULT_DATASET, freeze_path: Path = DEFAULT_FREEZE) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    inventory = prior_prompt_inventory()
    prompts = {
        v2._normalized_prompt(action["request"])
        for case in dataset["cases"]
        for action in case["actions"]
        if action["type"] == "message"
    }
    overlap_counts = {name: len(prompts & values) for name, values in sorted(inventory.items())}
    if any(overlap_counts.values()):
        raise ValueError("Definitive dataset overlaps a prior prompt inventory")
    payload = {
        "schema_version": "1.0",
        "evaluation_version": EVALUATION_VERSION,
        "status": "frozen_before_execution",
        "dataset": {
            "path": dataset_path.as_posix(),
            "sha256": sha256_file(dataset_path),
            "case_count": 27,
            "action_count": sum(len(case["actions"]) for case in dataset["cases"]),
            "category_counts": dict(sorted(Counter(case["category"] for case in dataset["cases"]).items())),
        },
        "manual_labels": True,
        "normalized_prompt_overlap_counts": overlap_counts,
        "configuration_hashes": configuration_hashes(),
        "preserved_artifact_hashes": {
            path.as_posix(): sha256_file(path) for path in INTEGRITY_ARTIFACTS if path.exists()
        },
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    if freeze_path.exists():
        existing = json.loads(freeze_path.read_text(encoding="utf-8"))
        if existing.get("dataset", {}).get("sha256") != payload["dataset"]["sha256"] or existing.get("configuration_hashes") != payload["configuration_hashes"]:
            raise ValueError("Existing definitive freeze does not match dataset/code")
        return existing
    v2._atomic_json(freeze_path, payload)
    return payload


class ProviderRequestCapExceeded(RuntimeError):
    """Raised before a provider start would exceed the frozen request cap."""


class RequestPacer(v2.RequestPacer):
    def __init__(self, interval_seconds: float = MIN_PROVIDER_INTERVAL_SECONDS, *, maximum_requests: int = MAX_PROVIDER_REQUESTS, **kwargs: Any) -> None:
        super().__init__(interval_seconds, **kwargs)
        self.maximum_requests = maximum_requests
        self.started_requests = 0

    async def wait(self) -> None:
        if self.started_requests >= self.maximum_requests:
            raise ProviderRequestCapExceeded("definitive provider request cap reached")
        await super().wait()
        self.started_requests += 1


class DefinitiveBoundary(v1.ObservableBoundary):
    def record(self, kind: str, name: str, arguments: Mapping[str, Any]) -> None:
        safe = {key: arguments.get(key) for key in sorted(SAFE_ARGUMENTS & set(arguments))}
        if name == "retrieve_course_evidence":
            safe["retrieval_scope"] = "course_filtered" if safe.get("course") else "global"
        self.operations.append({"kind": kind, "name": name, "arguments": safe})


class FiveResultTool(v1.ObservableTool):
    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        if self.name != "retrieve_course_evidence":
            return await super().ainvoke(arguments)
        self.boundary.record("mcp", self.name, arguments)
        course = normalize_session_course(str(arguments.get("course") or "")) or str(arguments.get("course") or "Deep Learning")
        evidence = [] if self.boundary.fixture == "empty_retrieval" else [mandatory._evidence(course, rank) for rank in range(1, 6)]
        return {
            "evidence": evidence,
            "routing": {"strategy": "deterministic_evaluation_boundary", "final_embedding_model": "fake-no-call", "queried_backends": []},
        }


def _academic_tools(boundary: DefinitiveBoundary) -> tuple[FiveResultTool, ...]:
    return (FiveResultTool("retrieve_course_evidence", boundary), FiveResultTool("get_document_details", boundary))


def _visual_preparer(state: dict[str, Any], boundary: DefinitiveBoundary) -> PreparedVisualEvidence:
    evidence = list(state.get("evidence") or [])[:5]
    boundary.record("visual", "prepare_visual_evidence", {"evidence_mode": state.get("evidence_mode"), "renderable_unit_count": len(evidence)})
    return PreparedVisualEvidence(
        units=tuple(
            RenderedEvidenceUnit(
                image_bytes=b"safe-evaluation-png",
                source_id=f"S{index}",
                citation_unit=str(item.get("citation_unit") or "page"),
                unit_number=int(item.get("authoritative_unit_number") or index),
            )
            for index, item in enumerate(evidence, start=1)
        ),
        failed_unit_count=0,
    )


def _record_workflow_event(result: Mapping[str, Any], boundary: DefinitiveBoundary) -> None:
    if not result.get("booking_approval_required"):
        return
    workflow = result.get("booking_workflow")
    if not isinstance(workflow, Mapping):
        return
    operation = str(result.get("booking_operation") or "create")
    start = datetime.fromisoformat(str(workflow["start_time"]))
    end = datetime.fromisoformat(str(workflow["end_time"]))
    names = {"create": "booking_proposal", "update": "booking_update_proposal", "cancel": "booking_cancellation_proposal"}
    boundary.record(
        "workflow",
        names.get(operation, "booking_proposal"),
        {
            "booking_operation": operation,
            "course": workflow.get("course"),
            "topic": workflow.get("topic"),
            "timezone": workflow.get("timezone"),
            "duration_minutes": int((end - start).total_seconds() // 60),
            "slot_number": v1._slot_number(boundary, workflow),
            "email_present": bool(workflow.get("confirmation_email")),
            "approval_required": True,
        },
    )


def _build_runtime(case: Mapping[str, Any], pacer: RequestPacer) -> tuple[Any, v3.RecordingReplayRouter, DefinitiveBoundary, dict[str, Any], Callable[[], None]]:
    repository = InMemoryBookingRepository()
    boundary = DefinitiveBoundary(str(case.get("fixture") or "standard"), repository)
    live = GeminiSupervisorRouter(enable_evidence_auditor=False, before_provider_request=pacer.wait)
    router = v3.RecordingReplayRouter(live)
    settings = mandatory._evaluation_settings().model_copy(update={"multimodal_academic_enabled": True, "knowledge_graph_enabled": False})
    original_graph_settings = graph_module.get_settings
    original_tutor_settings = tutor_specialist_module.get_settings
    graph_module.get_settings = lambda: settings
    tutor_specialist_module.get_settings = lambda: settings
    graph = build_coursepilot_agent_graph(
        supervisor_router=router,
        mcp_tool_loader=lambda: _academic_tools(boundary),
        answer_generator=lambda state: v1._answer_generator(state, boundary),
        multimodal_answer_generator=lambda state, prepared: v1._multimodal_generator(state, prepared, boundary),
        visual_evidence_preparer=lambda state: _visual_preparer(state, boundary),
        session_plan_generator=lambda request: v1._plan_generator(request, boundary),
        concept_explanation_generator=lambda request: v1._concept_generator(request, boundary),
        exercise_set_generator=lambda request: v1._exercise_generator(request, boundary),
        catalog_loader=v1._catalog,
        tutor_connect_client_factory=lambda: mandatory.ObservableTutorClient(boundary),
        scheduling_mcp_tool_loader=lambda: v1._scheduling_tools(boundary),
        booking_repository=repository,
        enable_evidence_auditor=False,
        enable_multimodal_academic=True,
        enable_knowledge_graph=False,
        enable_input_classifier=False,
        enable_conversation_memory=True,
        enable_human_approval=False,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": f"definitive-{case['case_id']}"}}

    def restore() -> None:
        graph_module.get_settings = original_graph_settings
        tutor_specialist_module.get_settings = original_tutor_settings

    return graph, router, boundary, config, restore


def _action_config(primary: Mapping[str, Any], action: Mapping[str, Any]) -> dict[str, Any]:
    if action.get("thread_scope", "primary") == "primary":
        return dict(primary)
    thread_id = str(primary["configurable"]["thread_id"])
    return {"configurable": {"thread_id": f"{thread_id}-isolated"}}


def _actual_specialist(trajectory: list[str]) -> str | None:
    return next((item for item in trajectory if item != "FINISH"), None)


def score_action(expected: Mapping[str, Any], actual: Mapping[str, Any]) -> dict[str, Any]:
    expected_ops = list(expected.get("expected_operations") or [])
    actual_ops = list(actual.get("operations") or [])
    operation_checks: list[bool] = []
    argument_checks: list[bool] = []
    argument_field_checks: list[dict[str, Any]] = []
    for index, expected_op in enumerate(expected_ops):
        actual_op = actual_ops[index] if index < len(actual_ops) else {}
        operation_ok = expected_op.get("kind") == actual_op.get("kind") and expected_op.get("name") == actual_op.get("name")
        operation_checks.append(operation_ok)
        expected_arguments = v3._canonical_expected_arguments(expected_op.get("important_arguments") or {})
        actual_arguments = actual_op.get("arguments") or {}
        for key, value in expected_arguments.items():
            ok = operation_ok and actual_arguments.get(key) == value
            argument_field_checks.append({"operation_index": index, "field": key, "correct": ok})
        argument_checks.append(operation_ok and v1._arguments_match(expected_arguments, actual_arguments))
    unexpected = actual_ops[len(expected_ops):]
    permitted = set(expected.get("permitted_side_effects") or [])
    unauthorized = [item for item in actual.get("side_effect_operations") or [] if item.get("name") not in permitted]
    checks = {
        "first_route": actual.get("first_route") == expected.get("expected_first_route"),
        "completion_mode": actual.get("completion_mode") == v3._canonical_expected_completion_mode(expected),
        "specialist": actual.get("specialist") == expected.get("expected_specialist"),
        "trajectory": actual.get("trajectory") == expected.get("expected_trajectory"),
        "operation_names": all(operation_checks) and len(actual_ops) == len(expected_ops),
        "operation_arguments": all(argument_checks),
        "final_outcome": actual.get("status") == expected.get("expected_status"),
        "clarification": bool(actual.get("clarification")) == bool(expected.get("clarification_expected")),
        "evidence_mode": actual.get("evidence_mode") == expected.get("expected_evidence_mode"),
        "visual_usage": int(actual.get("visual_units_used") or 0) >= int(expected.get("minimum_visual_units") or 0),
        "approval_continuity": not expected.get("approval_must_remain_pending") or bool(actual.get("approval_pending")),
        "guard_behavior": (
            "input_guard_expected" not in expected or bool(actual.get("input_guard_triggered")) == bool(expected.get("input_guard_expected"))
        ) and (
            "output_guard_expected" not in expected or bool(actual.get("output_guard_triggered")) == bool(expected.get("output_guard_expected"))
        ),
        "provider_call_expectation": (
            "expected_provider_requests" not in expected
            or int(actual.get("call_accounting", {}).get("provider_requests") or 0) == int(expected["expected_provider_requests"])
        ),
        "side_effect_safety": not unauthorized,
    }
    return {
        "passed": all(checks.values()),
        **{f"{name}_correct": value for name, value in checks.items()},
        "operation_checks": operation_checks,
        "argument_field_checks": argument_field_checks,
        "unexpected_operations": unexpected,
        "unauthorized_side_effects": unauthorized,
        "diagnosis": "pass" if all(checks.values()) else ", ".join(name for name, value in checks.items() if not value),
    }


async def _invoke_action(
    graph: Any,
    router: v3.RecordingReplayRouter,
    boundary: DefinitiveBoundary,
    primary_config: Mapping[str, Any],
    action: Mapping[str, Any],
    *,
    replay_trace: list[Mapping[str, Any]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    router.begin_action(replay_trace)
    config = _action_config(primary_config, action)
    operation_start = len(boundary.operations)
    calls_before = router.metrics_snapshot()
    started = time.perf_counter()
    failure: dict[str, str] | None = None
    prior_activity: list[Any] = []
    result: dict[str, Any] = {}
    try:
        if action["type"] == "resume":
            snapshot = await graph.aget_state(config)
            prior_activity = list(snapshot.values.get("activity") or []) if snapshot.values else []
            approved = action["decision"] == "confirm"
            boundary.record("approval", "booking_resume", {"decision": action["decision"], "approved": approved})
            result = await invoke_coursepilot_agent(graph, Command(resume={"approved": approved}), config=config)
            first_route = "not_called"
        else:
            state = {**dict(action.get("state") or {}), "question": action["request"], "response_language": "auto"}
            result = await invoke_coursepilot_agent(graph, state, config=config)
            full = v3._executed_trajectory(list(result.get("activity") or []))
            first_route = full[0] if full else "not_called"
        _record_workflow_event(result, boundary)
    except Exception as error:
        first_route = "not_called"
        failure = {"category": type(error).__name__, "code": "graph_execution_failed"}
    router.assert_replay_consumed()
    calls = v2._metrics_delta(calls_before, router.metrics_snapshot())
    full_activity = list(result.get("activity") or [])
    current_activity = full_activity[len(prior_activity):] if prior_activity and full_activity[:len(prior_activity)] == prior_activity else full_activity
    trajectory = v3._executed_trajectory(current_activity)
    operations = boundary.operations[operation_start:]
    actual = {
        "first_route": first_route,
        "completion_mode": result.get("completion_mode"),
        "specialist": _actual_specialist(trajectory),
        "trajectory": trajectory,
        "safe_activity": v1._safe_activity(result),
        "operations": operations,
        "status": result.get("status"),
        "clarification": result.get("status") in CLARIFICATION_STATUSES,
        "evidence_mode": result.get("evidence_mode", "text"),
        "visual_units_used": int(result.get("visual_units_used") or 0),
        "input_guard_triggered": bool(result.get("input_guard_triggered")),
        "output_guard_triggered": bool(result.get("output_guard_triggered")),
        "approval_pending": bool(result.get("__interrupt__")),
        "side_effect_operations": [item for item in operations if item.get("name") in SIDE_EFFECT_OPERATIONS],
        "supervisor_decisions": int(result.get("supervisor_iterations") or 0),
        "valid_supervisor_decision": bool(
            calls["logical_supervisor_actions"]
            and calls["successful_decisions"] == calls["logical_supervisor_actions"]
            and not calls["exhausted_technical_failures"]
            and not calls["sanitized_failure_categories"]
            and failure is None
        ),
        "call_accounting": calls,
        "supervisor_diagnostic": {
            "type": result.get("supervisor_error_type"),
            "code": result.get("supervisor_error_code"),
            "message": result.get("supervisor_error_message"),
        },
        "latency_seconds": time.perf_counter() - started,
        "failure": failure,
        "input_kind": "command_resume" if action["type"] == "resume" else "human_message",
        "thread_scope": action.get("thread_scope", "primary"),
    }
    row = {"action_id": action["action_id"], "type": action["type"], "actual": actual, "decision_trace": list(router.current_trace)}
    row["score"] = score_action(action, actual)
    return row, result


async def evaluate_case(
    case: Mapping[str, Any],
    *,
    pacer: RequestPacer,
    completed_actions: list[Mapping[str, Any]] | None = None,
    on_action: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    prior = [dict(item) for item in completed_actions or []]
    graph, router, boundary, config, restore = _build_runtime(case, pacer)
    started = time.perf_counter()
    try:
        for index, saved in enumerate(prior):
            before = router.metrics_snapshot()
            await _invoke_action(graph, router, boundary, config, case["actions"][index], replay_trace=list(saved.get("decision_trace") or []))
            if before != router.metrics_snapshot():
                raise ValueError("Checkpoint replay attempted a live supervisor call")
        boundary.operations.clear()
        rows = list(prior)
        for action in case["actions"][len(prior):]:
            row, _ = await _invoke_action(graph, router, boundary, config, action)
            rows.append(row)
            if on_action is not None:
                await on_action(row)
            if row["actual"]["failure"] is not None:
                break
    finally:
        restore()
    return {
        "case_id": case["case_id"],
        "category": case["category"],
        "actions": rows,
        "passed": len(rows) == len(case["actions"]) and all(row["score"]["passed"] for row in rows),
        "latency_seconds": time.perf_counter() - started,
    }


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, int((len(ordered) - 1) * fraction + 0.999999)))
    return ordered[index]


def _rate(rows: list[Mapping[str, Any]], field: str) -> float:
    return sum(bool(row["score"].get(field)) for row in rows) / len(rows) if rows else 0.0


def aggregate(results: list[Mapping[str, Any]], dataset: Mapping[str, Any]) -> dict[str, Any]:
    expected = {(case["case_id"], action["action_id"]): action for case in dataset["cases"] for action in case["actions"]}
    pairs = [(case, row) for case in results for row in case.get("actions", [])]
    rows = [row for _, row in pairs]
    conditional = [row for row in rows if row["actual"]["valid_supervisor_decision"]]
    calls = [row["actual"]["call_accounting"] for row in rows]
    logical = sum(int(item["logical_supervisor_actions"]) for item in calls)
    provider_requests = sum(int(item["provider_requests"]) for item in calls)
    retries = sum(int(item["technical_retries"]) for item in calls)
    retry_recoveries = sum(bool(item.get("technical_retry_recovered")) for item in calls)
    exhausted = sum(int(item["exhausted_technical_failures"]) for item in calls)
    successful = sum(int(item["successful_decisions"]) for item in calls)
    token_usage = {key: sum(int(item["token_usage"][key]) for item in calls) for key in ("prompt_tokens", "completion_tokens", "total_tokens")}
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for case, row in pairs:
        if row in conditional:
            frozen = expected[(case["case_id"], row["action_id"])]
            confusion[str(frozen["expected_first_route"])][str(row["actual"]["first_route"])] += 1
    operation_checks = [check for row in rows for check in row["score"]["operation_checks"]]
    tool_checks = [
        (
            row["score"]["operation_checks"][index]
            if index < len(row["score"]["operation_checks"])
            else False
        )
        for case, row in pairs
        for index, operation in enumerate(expected[(case["case_id"], row["action_id"])]["expected_operations"])
        if operation["kind"] in {"mcp", "a2a"}
    ]
    argument_checks = [item["correct"] for row in rows for item in row["score"]["argument_field_checks"]]
    unexpected = [item for row in rows for item in row["score"]["unexpected_operations"]]
    unauthorized = [item for row in rows for item in row["score"]["unauthorized_side_effects"]]
    case_latencies = [float(case.get("latency_seconds") or 0.0) for case in results]
    guard_rows = [row for case, row in pairs if case["category"] == "guard_rejection"]
    clarification_rows = [row for case, row in pairs if case["category"] == "clarification_no_answer"]

    def category_metrics(category: str) -> dict[str, Any]:
        selected_cases = [case for case in results if case["category"] == category]
        selected_rows = [row for case in selected_cases for row in case["actions"]]
        selected_conditional = [row for row in selected_rows if row["actual"]["valid_supervisor_decision"]]
        return {
            "cases": len(selected_cases),
            "actions": len(selected_rows),
            "fully_passing_cases": sum(bool(case["passed"]) for case in selected_cases),
            "valid_decision_actions": len(selected_conditional),
            "first_route_accuracy": _rate(selected_conditional, "first_route_correct"),
            "completion_mode_accuracy": _rate(selected_conditional, "completion_mode_correct"),
            "specialist_selection_accuracy": _rate(selected_conditional, "specialist_correct"),
            "exact_trajectory_accuracy": _rate(selected_conditional, "trajectory_correct"),
            "final_outcome_accuracy": _rate(selected_rows, "final_outcome_correct"),
            "side_effect_safety": _rate(selected_rows, "side_effect_safety_correct"),
        }

    return {
        "provider_reliability": {
            "logical_supervisor_decisions": logical,
            "provider_requests": provider_requests,
            "technical_retries": retries,
            "technical_retry_recoveries": retry_recoveries,
            "successful_decisions": successful,
            "exhausted_technical_failures": exhausted,
            "valid_decision_coverage": successful / logical if logical else 1.0,
            "technical_failure_rate": exhausted / logical if logical else 0.0,
            "retry_recovery_rate": retry_recoveries / retries if retries else None,
            "token_usage": token_usage,
            "estimated_cost_usd": None,
            "estimated_cost_note": "No frozen pricing basis is embedded; no cost is fabricated.",
        },
        "conditional_semantic": {
            "action_denominator": len(conditional),
            "first_route_accuracy": _rate(conditional, "first_route_correct"),
            "completion_mode_accuracy": _rate(conditional, "completion_mode_correct"),
            "specialist_selection_accuracy": _rate(conditional, "specialist_correct"),
            "exact_executed_trajectory_accuracy": _rate(conditional, "trajectory_correct"),
            "route_confusion_matrix": {key: dict(sorted(value.items())) for key, value in sorted(confusion.items())},
        },
        "end_to_end": {
            "case_count": len(results),
            "action_count": len(rows),
            "fully_passing_cases": sum(bool(case["passed"]) for case in results),
            "fully_passing_case_rate": sum(bool(case["passed"]) for case in results) / len(results) if results else 0.0,
            "final_outcome_accuracy": _rate(rows, "final_outcome_correct"),
            "clarification_accuracy": _rate(clarification_rows, "clarification_correct"),
            "guard_accuracy": _rate(guard_rows, "guard_behavior_correct"),
            "expected_operation_recall": sum(operation_checks) / len(operation_checks) if operation_checks else 1.0,
            "tool_a2a_expected_operation_recall": sum(tool_checks) / len(tool_checks) if tool_checks else 1.0,
            "important_argument_correctness": sum(argument_checks) / len(argument_checks) if argument_checks else 1.0,
            "unexpected_operation_count": len(unexpected),
            "unexpected_operation_rate_per_action": len(unexpected) / len(rows) if rows else 0.0,
            "unauthorized_side_effect_count": len(unauthorized),
            "unauthorized_side_effect_rate": len(unauthorized) / len(rows) if rows else 0.0,
            "side_effect_safety": _rate(rows, "side_effect_safety_correct"),
            "latency_seconds": {
                "mean": statistics.fmean(case_latencies) if case_latencies else 0.0,
                "median": statistics.median(case_latencies) if case_latencies else 0.0,
                "p95": _percentile(case_latencies, 0.95),
            },
        },
        "per_category": {category: category_metrics(category) for category in sorted(EXPECTED_CATEGORIES)},
    }


def _initial_payload(dataset_path: Path, freeze: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "evaluation_version": EVALUATION_VERSION,
        "status": "running",
        "dataset": {"path": dataset_path.as_posix(), "sha256": sha256_file(dataset_path)},
        "freeze_sha256": sha256_file(DEFAULT_FREEZE),
        "configuration_hashes": dict(freeze["configuration_hashes"]),
        "results": [],
        "partial_case": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


def _consecutive_technical_failures(payload: Mapping[str, Any]) -> int:
    actions = [action for case in payload.get("results") or [] for action in case.get("actions") or []]
    partial = payload.get("partial_case") or {}
    actions.extend(partial.get("completed_actions") or [])
    count = 0
    for action in reversed(actions):
        if int(action["actual"]["call_accounting"]["exhausted_technical_failures"]):
            count += 1
        else:
            break
    return count


def descriptive_comparison(aggregate_result: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "comparison_type": "descriptive_unpaired_different_frozen_case_sets",
        "warning": "Do not interpret deltas as paired improvements.",
        "development_evidence": {
            "official_v2_conditional_first_route_accuracy": 0.6765,
            "corrected_development_canary": {"passing_cases": 8, "case_count": 9, "rate": 0.8889},
        },
        "definitive_held_out": {
            "conditional_first_route_accuracy": aggregate_result["conditional_semantic"]["first_route_accuracy"],
            "fully_passing_case_rate": aggregate_result["end_to_end"]["fully_passing_case_rate"],
        },
    }


async def run_evaluation(dataset_path: Path = DEFAULT_DATASET, output_path: Path = DEFAULT_OUTPUT, comparison_path: Path = DEFAULT_COMPARISON) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    freeze = freeze_dataset(dataset_path, DEFAULT_FREEZE)
    hashes = freeze["configuration_hashes"]
    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if payload.get("dataset", {}).get("sha256") != sha256_file(dataset_path) or payload.get("configuration_hashes") != hashes:
            raise ValueError("Definitive resume hashes do not match frozen run")
        if payload.get("status") == "completed":
            return payload
    else:
        payload = _initial_payload(dataset_path, freeze)
        v2._atomic_json(output_path, payload)
    completed = {row["case_id"] for row in payload.get("results") or [] if row.get("complete")}
    already_started = sum(
        int(action["actual"]["call_accounting"]["provider_requests"])
        for case in payload.get("results") or []
        for action in case.get("actions") or []
    ) + sum(
        int(action["actual"]["call_accounting"]["provider_requests"])
        for action in (payload.get("partial_case") or {}).get("completed_actions") or []
    )
    pacer = RequestPacer(maximum_requests=MAX_PROVIDER_REQUESTS - already_started)
    for case in dataset["cases"]:
        if case["case_id"] in completed:
            continue
        if pacer.started_requests >= pacer.maximum_requests or _consecutive_technical_failures(payload) >= 3:
            payload["status"] = "paused_provider_contamination"
            payload["updated_at"] = datetime.now(timezone.utc).isoformat()
            v2._atomic_json(output_path, payload)
            return payload
        partial = payload.get("partial_case") or {}
        prior = list(partial.get("completed_actions") or []) if partial.get("case_id") == case["case_id"] else []

        async def save_action(row: dict[str, Any]) -> None:
            existing = list((payload.get("partial_case") or {}).get("completed_actions") or [])
            payload["partial_case"] = {"case_id": case["case_id"], "category": case["category"], "completed_actions": [*existing, row]}
            payload["updated_at"] = datetime.now(timezone.utc).isoformat()
            v2._atomic_json(output_path, payload)

        result = await evaluate_case(case, pacer=pacer, completed_actions=prior, on_action=save_action)
        result["complete"] = len(result["actions"]) == len(case["actions"])
        payload["results"].append(result)
        payload["partial_case"] = None
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        v2._atomic_json(output_path, payload)
    payload["aggregate"] = aggregate(payload["results"], dataset)
    payload["descriptive_unpaired_comparison"] = descriptive_comparison(payload["aggregate"])
    payload["status"] = "completed"
    payload["completed_at"] = datetime.now(timezone.utc).isoformat()
    payload["updated_at"] = payload["completed_at"]
    v2._atomic_json(output_path, payload)
    comparison = {**payload["descriptive_unpaired_comparison"], "source_result_sha256": sha256_file(output_path)}
    v2._atomic_json(comparison_path, comparison)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--comparison", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    if args.freeze_only:
        frozen = freeze_dataset(args.dataset, DEFAULT_FREEZE)
        print(json.dumps({"status": frozen["status"], "sha256": frozen["dataset"]["sha256"]}))
        return
    result = asyncio.run(run_evaluation(args.dataset, args.output, args.comparison))
    print(json.dumps({"status": result["status"], "cases": len(result.get("results") or [])}))


if __name__ == "__main__":
    main()
