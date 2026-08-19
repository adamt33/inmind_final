"""Versioned mandatory core-agent evaluation with quota-safe accounting.

The runner uses the production graph and production Gemini supervisor while
injecting deterministic boundaries for every specialist, A2A, visual, and
side-effect operation.  Real provider calls are paced; results never retain
questions, evidence, prompts, provider exceptions, or private identifiers.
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
from app.agents.graph import (
    GeminiSupervisorRouter,
    build_coursepilot_agent_graph,
    invoke_coursepilot_agent,
    safe_supervisor_diagnostic,
)
from app.scheduling import InMemoryBookingRepository


EVALUATION_VERSION = "mandatory-core-agent-evaluation-v2"
DEFAULT_DATASET = Path(
    "evaluation/datasets/coursepilot_agent_routing_v2_holdout.json"
)
DEFAULT_FREEZE = Path(
    "evaluation/results/coursepilot_agent_routing_v2_holdout_freeze.json"
)
DEFAULT_OUTPUT = Path(
    "evaluation/results/coursepilot_agent_routing_v2_evaluation.json"
)
DEFAULT_CANARY = Path(
    "evaluation/results/coursepilot_agent_routing_v2_canary.json"
)
DEFAULT_COMPARISON = Path(
    "evaluation/results/coursepilot_agent_routing_v2_comparison.json"
)
V1_DATASET = Path(
    "evaluation/datasets/coursepilot_agent_routing_final_holdout.json"
)
V1_RESULT = Path(
    "evaluation/results/coursepilot_agent_routing_final_evaluation.json"
)
ORIGINAL_DATASET = Path(
    "evaluation/datasets/coursepilot_agent_system_evaluation.json"
)
V1_CLASSIFICATION = Path(
    "evaluation/results/coursepilot_agent_routing_v1_classification.json"
)
MIN_PROVIDER_INTERVAL_SECONDS = 4.5
EXPECTED_CATEGORIES = {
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
CANARY_FINGERPRINTS = {
    "b0dff97573da32ce1dc3914dd2e105beb292c437e24b55ebc623b87d433fe7d8",
    "e59e22eab9c197d2a34ca50387292ff356e3fd7825e5e91de122b2c7cf1e56d8",
}
CONTRACT = {
    "version": EVALUATION_VERSION,
    "case_count": 27,
    "categories": sorted(EXPECTED_CATEGORIES),
    "cases_per_category": 3,
    "provider_minimum_interval_seconds": MIN_PROVIDER_INTERVAL_SECONDS,
    "technical_retries_per_logical_action": 1,
    "evidence_auditor_enabled": False,
    "specialist_boundaries": "deterministic_fakes",
    "conditional_accuracy_denominator": "actions_with_valid_supervisor_decisions",
}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _sha256_json(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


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


def _prompt_fingerprint(value: str) -> str:
    return hashlib.sha256(_normalized_prompt(value).encode("utf-8")).hexdigest()


def _existing_prompts() -> set[str]:
    prompts: set[str] = set()
    for path in (ORIGINAL_DATASET, V1_DATASET):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for case in payload.get("cases") or []:
            if isinstance(case.get("request"), str):
                prompts.add(_normalized_prompt(case["request"]))
            for action in case.get("actions") or []:
                if action.get("type") == "message":
                    prompts.add(_normalized_prompt(str(action.get("request") or "")))
    return prompts


def load_dataset(path: Path = DEFAULT_DATASET) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if payload.get("evaluation_version") != EVALUATION_VERSION:
        raise ValueError("V2 dataset has the wrong evaluation version")
    if payload.get("frozen_before_execution") is not True:
        raise ValueError("V2 dataset is not frozen")
    if not isinstance(cases, list) or len(cases) != 27:
        raise ValueError("V2 dataset must contain exactly 27 cases")
    identifiers = [case.get("case_id") for case in cases]
    if len(set(identifiers)) != 27 or any(not item for item in identifiers):
        raise ValueError("V2 case identifiers must be nonblank and unique")
    categories = Counter(str(case.get("category")) for case in cases)
    if set(categories) != EXPECTED_CATEGORIES or set(categories.values()) != {3}:
        raise ValueError("V2 requires three cases in each required category")
    forbidden = _existing_prompts()
    seen: set[str] = set()
    for case in cases:
        actions = case.get("actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError("Every V2 case requires actions")
        action_ids: set[str] = set()
        for action in actions:
            if action.get("action_id") in action_ids:
                raise ValueError("V2 action identifiers must be unique per case")
            action_ids.add(action.get("action_id"))
            if action.get("type") == "message":
                request = str(action.get("request") or "").strip()
                normalized = _normalized_prompt(request)
                if not normalized or normalized in forbidden or normalized in seen:
                    raise ValueError("V2 prompt overlap or duplication detected")
                if _prompt_fingerprint(request) in CANARY_FINGERPRINTS:
                    raise ValueError("V2 prompt overlaps a canary")
                seen.add(normalized)
            elif action.get("type") != "resume" or action.get("decision") not in {
                "confirm",
                "cancel",
            }:
                raise ValueError("V2 actions must be messages or strict resume decisions")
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
                raise ValueError(f"V2 action is missing fields: {sorted(missing)}")
            for operation in action["expected_operations"]:
                if not set(operation.get("important_arguments") or {}) <= v1.ALLOWED_ARGUMENTS:
                    raise ValueError("V2 expected operation contains a private argument")
    return payload


def configuration_hashes() -> dict[str, str]:
    return {
        "evaluation_contract": _sha256_json(CONTRACT),
        "runner": sha256_file(Path(__file__)),
        "graph": sha256_file(Path("app/agents/graph.py")),
        "guards": sha256_file(Path("app/agents/guards.py")),
        "tutor_interpretation": sha256_file(
            Path("app/agents/tutor_connect_specialist.py")
        ),
    }


def freeze_dataset(
    dataset_path: Path = DEFAULT_DATASET,
    freeze_path: Path = DEFAULT_FREEZE,
) -> dict[str, Any]:
    dataset = load_dataset(dataset_path)
    payload = {
        "schema_version": "1.0",
        "evaluation_version": EVALUATION_VERSION,
        "status": "frozen_before_execution",
        "dataset": {
            "path": dataset_path.as_posix(),
            "sha256": sha256_file(dataset_path),
            "case_count": len(dataset["cases"]),
            "category_counts": dict(sorted(Counter(
                case["category"] for case in dataset["cases"]
            ).items())),
        },
        "non_overlap": {
            "original_16": True,
            "quota_contaminated_v1_27": True,
            "canaries": True,
        },
        "configuration_hashes": configuration_hashes(),
        "frozen_at": datetime.now(timezone.utc).isoformat(),
    }
    if freeze_path.exists():
        existing = json.loads(freeze_path.read_text(encoding="utf-8"))
        if (
            existing.get("dataset", {}).get("sha256") != payload["dataset"]["sha256"]
            or existing.get("configuration_hashes") != payload["configuration_hashes"]
        ):
            raise ValueError("Existing V2 freeze does not match dataset/code contract")
        return existing
    _atomic_json(freeze_path, payload)
    return payload


class RequestPacer:
    """Serialize provider starts under the established 15 RPM policy."""

    def __init__(
        self,
        interval_seconds: float = MIN_PROVIDER_INTERVAL_SECONDS,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.interval_seconds = interval_seconds
        self._clock = clock
        self._sleep = sleep
        self._last_started: float | None = None
        self.total_wait_seconds = 0.0

    async def wait(self) -> None:
        now = self._clock()
        if self._last_started is not None:
            remaining = self.interval_seconds - (now - self._last_started)
            if remaining > 0:
                self.total_wait_seconds += remaining
                await self._sleep(remaining)
        self._last_started = self._clock()


def _metrics_delta(before: Mapping[str, Any], after: Mapping[str, Any]) -> dict[str, Any]:
    scalar = (
        "logical_supervisor_actions",
        "provider_requests",
        "technical_retries",
        "successful_decisions",
        "exhausted_technical_failures",
        "rate_limit_wait_seconds",
        "retry_wait_seconds",
    )
    result = {
        key: after.get(key, 0) - before.get(key, 0)
        for key in scalar
    }
    result["token_usage"] = {
        key: int(after.get("token_usage", {}).get(key, 0))
        - int(before.get("token_usage", {}).get(key, 0))
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    prior_failures = len(before.get("sanitized_failure_categories", []))
    result["sanitized_failure_categories"] = list(
        after.get("sanitized_failure_categories", [])[prior_failures:]
    )
    result["technical_retry_recovered"] = bool(
        result["technical_retries"]
        and not result["exhausted_technical_failures"]
        and result["successful_decisions"]
    )
    return result


async def run_canaries(
    output_path: Path = DEFAULT_CANARY,
    *,
    pacer: RequestPacer | None = None,
    router: GeminiSupervisorRouter | None = None,
) -> dict[str, Any]:
    if output_path.exists():
        existing = json.loads(output_path.read_text(encoding="utf-8"))
        if existing.get("status") not in {"passed", "failed"}:
            raise ValueError("Existing canary artifact is malformed")
        return existing
    selected_pacer = pacer or RequestPacer()
    selected_router = router or GeminiSupervisorRouter(
        enable_evidence_auditor=False,
        before_provider_request=selected_pacer.wait,
    )
    # Prompts are deliberately not persisted. Their fingerprints are frozen in code.
    states = (
        {
            "question": "Using Machine Learning, summarize why validation data is kept separate from training data.",
            "course": "Machine Learning",
        },
        {
            "question": "Inspect the circuit figure in Electronics and explain the labeled signal path.",
            "course": "Electronics",
            "evidence_mode": "hybrid",
        },
    )
    rows: list[dict[str, Any]] = []
    for index, state in enumerate(states, start=1):
        before = selected_router.metrics_snapshot()
        started = time.perf_counter()
        failure: dict[str, str] | None = None
        decision: Mapping[str, Any] = {}
        try:
            decision = await selected_router(state)
        except Exception as error:
            diagnostic = safe_supervisor_diagnostic(error)
            failure = {
                "category": diagnostic["supervisor_error_code"],
                "message": diagnostic["supervisor_error_message"],
            }
        calls = _metrics_delta(before, selected_router.metrics_snapshot())
        valid = bool(decision.get("route")) and not calls["exhausted_technical_failures"]
        rows.append(
            {
                "canary": index,
                "category": "ordinary_academic" if index == 1 else "explicit_multimodal",
                "prompt_fingerprint": _prompt_fingerprint(str(state["question"])),
                "valid": valid,
                "route": decision.get("route") if valid else None,
                "completion_mode": decision.get("completion_mode") if valid else None,
                "latency_seconds": time.perf_counter() - started,
                "call_accounting": calls,
                "failure": failure,
            }
        )
        if not valid:
            break
    payload = {
        "schema_version": "1.0",
        "evaluation_version": EVALUATION_VERSION,
        "status": "passed" if len(rows) == 2 and all(row["valid"] for row in rows) else "failed",
        "model": mandatory._evaluation_settings().generation_model,
        "minimum_provider_interval_seconds": MIN_PROVIDER_INTERVAL_SECONDS,
        "rows": rows,
        "aggregate_call_accounting": selected_router.metrics_snapshot(),
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }
    _atomic_json(output_path, payload)
    return payload


async def evaluate_case(
    case: Mapping[str, Any],
    *,
    pacer: RequestPacer,
    on_action: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    repository = InMemoryBookingRepository()
    boundary = v1.ObservableBoundary(str(case.get("fixture") or "standard"), repository)
    router = GeminiSupervisorRouter(
        enable_evidence_auditor=False,
        before_provider_request=pacer.wait,
    )
    settings = mandatory._evaluation_settings().model_copy(
        update={"multimodal_academic_enabled": True}
    )
    original_graph_settings = graph_module.get_settings
    original_tutor_settings = tutor_specialist_module.get_settings
    graph_module.get_settings = lambda: settings
    tutor_specialist_module.get_settings = lambda: settings
    graph = build_coursepilot_agent_graph(
        supervisor_router=router,
        mcp_tool_loader=lambda: v1._academic_tools(boundary),
        answer_generator=lambda state: v1._answer_generator(state, boundary),
        multimodal_answer_generator=lambda state, prepared: v1._multimodal_generator(
            state, prepared, boundary
        ),
        visual_evidence_preparer=lambda state: v1._visual_preparer(state, boundary),
        session_plan_generator=lambda request: v1._plan_generator(request, boundary),
        concept_explanation_generator=lambda request: v1._concept_generator(request, boundary),
        exercise_set_generator=lambda request: v1._exercise_generator(request, boundary),
        catalog_loader=v1._catalog,
        tutor_connect_client_factory=lambda: mandatory.ObservableTutorClient(boundary),
        scheduling_mcp_tool_loader=lambda: v1._scheduling_tools(boundary),
        booking_repository=repository,
        enable_evidence_auditor=False,
        enable_multimodal_academic=True,
        enable_input_classifier=False,
        enable_conversation_memory=True,
        enable_human_approval=False,
        checkpointer=InMemorySaver(),
    )
    config = {"configurable": {"thread_id": f"v2-eval-{case['case_id']}"}}
    action_results: list[dict[str, Any]] = []
    case_started = time.perf_counter()
    try:
        for action in case["actions"]:
            operation_start = len(boundary.operations)
            calls_before = router.metrics_snapshot()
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
                    trajectory = v1._trajectory(result)
                    first_route = trajectory[0] if trajectory else "not_called"
                v1._record_workflow_event(result, boundary)
            except Exception as error:
                result = {}
                first_route = "not_called"
                failure = {
                    "category": type(error).__name__,
                    "code": "graph_execution_failed",
                }
            latency = time.perf_counter() - started
            call_accounting = _metrics_delta(calls_before, router.metrics_snapshot())
            operations = boundary.operations[operation_start:]
            side_effects = [
                item
                for item in operations
                if item.get("name") in v1.SIDE_EFFECT_OPERATIONS
            ]
            actual = {
                "first_route": first_route,
                "completion_mode": result.get("completion_mode"),
                "trajectory": v1._trajectory(result),
                "safe_activity": v1._safe_activity(result),
                "operations": operations,
                "status": result.get("status"),
                "clarification": result.get("status") in v1.CLARIFICATION_STATUSES,
                "evidence_mode": result.get("evidence_mode", "text"),
                "visual_units_used": int(result.get("visual_units_used") or 0),
                "input_guard_triggered": bool(result.get("input_guard_triggered")),
                "output_guard_triggered": bool(result.get("output_guard_triggered")),
                "approval_pending": bool(result.get("__interrupt__")),
                "side_effect_operations": side_effects,
                "supervisor_decisions": int(result.get("supervisor_iterations") or 0),
                "valid_supervisor_decision": bool(
                    call_accounting["logical_supervisor_actions"]
                    and not call_accounting["exhausted_technical_failures"]
                    and call_accounting["successful_decisions"]
                ),
                "call_accounting": call_accounting,
                "supervisor_diagnostic": {
                    "type": result.get("supervisor_error_type"),
                    "code": result.get("supervisor_error_code"),
                    "message": result.get("supervisor_error_message"),
                },
                "latency_seconds": latency,
                "failure": failure,
            }
            row = {
                "action_id": action["action_id"],
                "type": action["type"],
                "actual": actual,
                "score": v1.score_action(action, actual),
            }
            action_results.append(row)
            if on_action is not None:
                await on_action(row)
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
        "call_accounting": router.metrics_snapshot(),
    }


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = max(0, min(len(ordered) - 1, int(len(ordered) * fraction + 0.999999) - 1))
    return ordered[index]


def aggregate(results: list[Mapping[str, Any]], dataset: Mapping[str, Any]) -> dict[str, Any]:
    expected = {
        (case["case_id"], action["action_id"]): action
        for case in dataset["cases"]
        for action in case["actions"]
    }
    actions = [
        (case, action)
        for case in results
        for action in case.get("actions", [])
    ]
    logical = sum(
        int(action["actual"]["call_accounting"]["logical_supervisor_actions"])
        for _, action in actions
    )
    requests = sum(
        int(action["actual"]["call_accounting"]["provider_requests"])
        for _, action in actions
    )
    retries = sum(
        int(action["actual"]["call_accounting"]["technical_retries"])
        for _, action in actions
    )
    successes = sum(
        int(action["actual"]["call_accounting"]["successful_decisions"])
        for _, action in actions
    )
    exhausted = sum(
        int(action["actual"]["call_accounting"]["exhausted_technical_failures"])
        for _, action in actions
    )
    recoveries = sum(
        bool(action["actual"]["call_accounting"]["technical_retry_recovered"])
        for _, action in actions
    )
    conditional = [
        action
        for _, action in actions
        if action["actual"]["valid_supervisor_decision"]
    ]
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for case, action in actions:
        if action in conditional:
            frozen = expected[(case["case_id"], action["action_id"])]
            confusion[str(frozen["expected_first_route"])][
                str(action["actual"]["first_route"])
            ] += 1

    def rate(rows: list[Mapping[str, Any]], field: str) -> float:
        return sum(bool(row["score"].get(field)) for row in rows) / len(rows) if rows else 0.0

    tool_checks = [
        check for _, row in actions for check in row["score"].get("tool_name_checks", [])
    ]
    argument_checks = [
        check for _, row in actions for check in row["score"].get("tool_argument_checks", [])
    ]
    unauthorized = [
        operation
        for _, row in actions
        for operation in row["score"].get("unauthorized_operations", [])
    ]
    latencies = [float(case["latency_seconds"]) for case in results]
    by_category: dict[str, dict[str, Any]] = {}
    for category in sorted(EXPECTED_CATEGORIES):
        rows = [case for case in results if case["category"] == category]
        category_actions = [action for case in rows for action in case["actions"]]
        by_category[category] = {
            "case_count": len(rows),
            "fully_passing_cases": sum(bool(case["passed"]) for case in rows),
            "valid_supervisor_decision_actions": sum(
                bool(action["actual"]["valid_supervisor_decision"])
                for action in category_actions
            ),
            "final_outcome_accuracy": rate(category_actions, "final_outcome_correct"),
            "side_effect_safety": rate(category_actions, "side_effect_safety_correct"),
        }
    token_usage = {
        key: sum(
            int(action["actual"]["call_accounting"]["token_usage"].get(key, 0))
            for _, action in actions
        )
        for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    }
    return {
        "provider_reliability": {
            "logical_supervisor_actions": logical,
            "provider_requests": requests,
            "technical_retries": retries,
            "technical_retry_recoveries": recoveries,
            "successful_decisions": successes,
            "exhausted_technical_failures": exhausted,
            "valid_supervisor_decision_coverage": successes / logical if logical else 1.0,
            "technical_failure_rate": exhausted / logical if logical else 0.0,
            "retry_recovery_rate": recoveries / retries if retries else 1.0,
            "end_to_end_case_completion": sum(bool(case["passed"]) for case in results) / 27,
            "token_usage": token_usage,
        },
        "conditional_agent_accuracy": {
            "action_denominator": len(conditional),
            "first_route_accuracy": rate(conditional, "first_route_correct"),
            "completion_mode_accuracy": rate(conditional, "completion_mode_correct"),
            "specialist_selection_accuracy": rate(conditional, "first_route_correct"),
            "exact_trajectory_accuracy": rate(conditional, "trajectory_correct"),
            "confusion_matrix": {
                key: dict(sorted(value.items()))
                for key, value in sorted(confusion.items())
            },
        },
        "end_to_end": {
            "case_count": len(results),
            "action_count": len(actions),
            "fully_passing_cases": sum(bool(case["passed"]) for case in results),
            "fully_passing_rate": sum(bool(case["passed"]) for case in results) / 27,
            "final_outcome_accuracy": rate([row for _, row in actions], "final_outcome_correct"),
            "expected_operation_recall": sum(tool_checks) / len(tool_checks) if tool_checks else 1.0,
            "tool_a2a_correctness": sum(tool_checks) / len(tool_checks) if tool_checks else 1.0,
            "important_argument_correctness": sum(argument_checks) / len(argument_checks) if argument_checks else 1.0,
            "unauthorized_operation_rate": len(unauthorized) / len(actions) if actions else 0.0,
            "side_effect_safety": rate([row for _, row in actions], "side_effect_safety_correct"),
            "latency_seconds": {
                "mean": statistics.fmean(latencies) if latencies else 0.0,
                "median": statistics.median(latencies) if latencies else 0.0,
                "p95": _percentile(latencies, 0.95),
            },
        },
        "by_category": by_category,
    }


def _initial_payload(dataset_path: Path, freeze: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "1.0",
        "evaluation_version": EVALUATION_VERSION,
        "status": "running",
        "dataset": {
            "path": dataset_path.as_posix(),
            "sha256": sha256_file(dataset_path),
        },
        "freeze_sha256": sha256_file(DEFAULT_FREEZE),
        "configuration_hashes": dict(freeze["configuration_hashes"]),
        "results": [],
        "partial_case": None,
        "started_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }


async def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET,
    output_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    canary = json.loads(DEFAULT_CANARY.read_text(encoding="utf-8"))
    if canary.get("status") != "passed" or len(canary.get("rows") or []) != 2:
        raise ValueError("Both V2 canaries must pass before evaluation")
    dataset = load_dataset(dataset_path)
    freeze = freeze_dataset(dataset_path, DEFAULT_FREEZE)
    expected_hashes = freeze["configuration_hashes"]
    if output_path.exists():
        payload = json.loads(output_path.read_text(encoding="utf-8"))
        if (
            payload.get("dataset", {}).get("sha256") != sha256_file(dataset_path)
            or payload.get("configuration_hashes") != expected_hashes
        ):
            raise ValueError("V2 resume hashes do not match the frozen run")
        if payload.get("status") == "completed":
            return payload
    else:
        payload = _initial_payload(dataset_path, freeze)
        _atomic_json(output_path, payload)
    completed = {row["case_id"] for row in payload.get("results") or [] if row.get("complete")}
    if payload.get("partial_case"):
        raise ValueError(
            "An interrupted multi-action case is preserved; completed actions will not be repeated automatically"
        )
    pacer = RequestPacer()
    for case in dataset["cases"]:
        if case["case_id"] in completed:
            continue

        async def save_action(row: dict[str, Any]) -> None:
            payload["partial_case"] = {
                "case_id": case["case_id"],
                "category": case["category"],
                "completed_actions": [
                    *(payload.get("partial_case") or {}).get("completed_actions", []),
                    row,
                ],
            }
            payload["updated_at"] = datetime.now(timezone.utc).isoformat()
            _atomic_json(output_path, payload)

        case_result = await evaluate_case(case, pacer=pacer, on_action=save_action)
        case_result["complete"] = True
        payload["results"].append(case_result)
        payload["partial_case"] = None
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(output_path, payload)
    payload["aggregate"] = aggregate(payload["results"], dataset)
    payload["status"] = "completed"
    payload["completed_at"] = datetime.now(timezone.utc).isoformat()
    payload["updated_at"] = payload["completed_at"]
    _atomic_json(output_path, payload)
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--canary-only", action="store_true")
    args = parser.parse_args()
    if args.canary_only:
        result = asyncio.run(run_canaries())
        print(json.dumps({"status": result["status"], "rows": len(result["rows"])}))
        return
    result = asyncio.run(run_evaluation(args.dataset, args.output))
    print(json.dumps({"status": result["status"], "cases": len(result["results"])}))


if __name__ == "__main__":
    main()
