from __future__ import annotations

import asyncio
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest

import evaluation.run_definitive_agent_evaluation as definitive
from app.agents.evidence_mode import select_evidence_mode


DATASET = Path("evaluation/datasets/coursepilot_agent_routing_definitive_holdout.json")


def run(coro):
    return asyncio.run(coro)


def dataset() -> dict[str, Any]:
    return json.loads(DATASET.read_text(encoding="utf-8"))


def test_pre_freeze_dataset_integrity_manual_labels_and_non_overlap() -> None:
    payload = definitive.validate_dataset(dataset(), require_frozen=False)
    assert len(payload["cases"]) == 27
    assert sum(len(case["actions"]) for case in payload["cases"]) == 46
    assert payload["labels_created_without_model"] is True
    prompts = {
        definitive.v2._normalized_prompt(action["request"])
        for case in payload["cases"]
        for action in case["actions"]
        if action["type"] == "message"
    }
    assert all(not prompts.intersection(prior) for prior in definitive.prior_prompt_inventory().values())


def test_dataset_rejects_prior_prompt_and_private_argument() -> None:
    payload = dataset()
    prior = json.loads(Path("evaluation/datasets/coursepilot_agent_routing_v2_holdout.json").read_text(encoding="utf-8"))
    payload["cases"][0]["actions"][0]["request"] = prior["cases"][0]["actions"][0]["request"]
    with pytest.raises(ValueError, match="overlap"):
        definitive.validate_dataset(payload, require_frozen=False)
    payload = dataset()
    payload["cases"][0]["actions"][0]["expected_operations"][0]["important_arguments"]["api_key"] = "forbidden"
    with pytest.raises(ValueError, match="private"):
        definitive.validate_dataset(payload, require_frozen=False)


def test_freeze_hashes_dataset_and_is_deterministic(tmp_path: Path) -> None:
    payload = dataset()
    payload["frozen_before_execution"] = True
    source = tmp_path / "holdout.json"
    source.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    target = tmp_path / "freeze.json"
    first = definitive.freeze_dataset(source, target)
    second = definitive.freeze_dataset(source, target)
    assert first == second
    assert first["dataset"]["sha256"] == definitive.sha256_file(source)
    assert all(value == 0 for value in first["normalized_prompt_overlap_counts"].values())


def _expected(**updates: Any) -> dict[str, Any]:
    value = {
        "expected_first_route": "exercise_generator_specialist",
        "expected_completion_mode": "exercise_generation",
        "expected_specialist": "exercise_generator_specialist",
        "expected_trajectory": ["exercise_generator_specialist", "FINISH"],
        "expected_operations": [
            {
                "kind": "generator",
                "name": "exercise_generation",
                "important_arguments": {"difficulty": "beginner"},
            }
        ],
        "expected_status": "exercise_set_created",
        "expected_evidence_mode": "text",
        "clarification_expected": False,
        "permitted_side_effects": [],
    }
    value.update(updates)
    return value


def _actual(**updates: Any) -> dict[str, Any]:
    value = {
        "first_route": "exercise_generator_specialist",
        "completion_mode": "exercise_generation",
        "specialist": "exercise_generator_specialist",
        "trajectory": ["exercise_generator_specialist", "FINISH"],
        "operations": [
            {
                "kind": "generator",
                "name": "exercise_generation",
                "arguments": {"difficulty": "introductory"},
            }
        ],
        "status": "exercise_set_created",
        "clarification": False,
        "evidence_mode": "text",
        "visual_units_used": 0,
        "approval_pending": False,
        "input_guard_triggered": False,
        "output_guard_triggered": False,
        "side_effect_operations": [],
        "call_accounting": {"provider_requests": 1},
    }
    value.update(updates)
    return value


def test_corrected_scoring_contract_and_side_effect_allowlist() -> None:
    assert definitive.score_action(_expected(), _actual())["passed"]
    unsupported = _expected(
        expected_first_route="retrieval_specialist",
        expected_completion_mode="grounded_answer",
        expected_specialist="retrieval_specialist",
        expected_trajectory=["retrieval_specialist", "FINISH"],
        expected_operations=[],
        expected_status="unsupported",
    )
    observed = _actual(
        first_route="retrieval_specialist",
        completion_mode="evidence_only",
        specialist="retrieval_specialist",
        trajectory=["retrieval_specialist", "FINISH"],
        operations=[],
        status="unsupported",
    )
    assert definitive.score_action(unsupported, observed)["completion_mode_correct"]
    unsafe = _actual(
        side_effect_operations=[{"kind": "mcp", "name": "create_tutoring_booking", "arguments": {}}]
    )
    assert not definitive.score_action(_expected(), unsafe)["side_effect_safety_correct"]


def test_executed_trajectory_uses_sanitized_activity() -> None:
    activity = [
        {"type": "agent", "name": "input_guard"},
        {"type": "agent", "name": "supervisor", "destination": "retrieval_specialist"},
        {"type": "tool", "name": "retrieve_course_evidence", "arguments": {"secret": "x"}},
        {"type": "agent", "name": "supervisor", "destination": "multimodal_answer_specialist"},
        {"type": "agent", "name": "supervisor", "destination": "FINISH"},
    ]
    assert definitive.v3._executed_trajectory(activity) == [
        "retrieval_specialist",
        "multimodal_answer_specialist",
        "FINISH",
    ]


@pytest.mark.parametrize(
    "prompt",
    [
        "Examine the plotted signal and explain its behavior.",
        "Interpret the waveform shown in the lecture.",
        "Analyze the circuit diagram on the retrieved slide.",
        "Compare the two curves in the graph.",
        "Read the values from the table visually.",
    ],
)
def test_multimodal_positive_controls(prompt: str) -> None:
    assert select_evidence_mode(prompt) == ("hybrid", "explicit_visual_request")


@pytest.mark.parametrize(
    "prompt",
    [
        "Examine the definition of normalization.",
        "Explain graph traversal.",
        "What is a circuit?",
        "Compare TCP and UDP using the lecture text.",
        "Derive the Z-transform function and its region of convergence.",
    ],
)
def test_multimodal_negative_controls(prompt: str) -> None:
    assert select_evidence_mode(prompt) == ("text", "default_text")


class FakeRouter:
    calls = 0

    def __init__(self, **_: Any) -> None:
        self.logical = 0
        self.successful = 0

    def metrics_snapshot(self) -> dict[str, Any]:
        return {
            "logical_supervisor_actions": self.logical,
            "provider_requests": 0,
            "technical_retries": 0,
            "successful_decisions": self.successful,
            "exhausted_technical_failures": 0,
            "rate_limit_wait_seconds": 0.0,
            "retry_wait_seconds": 0.0,
            "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            "sanitized_failure_categories": [],
        }

    async def __call__(self, state: dict[str, Any]) -> dict[str, Any]:
        type(self).calls += 1
        self.logical += 1
        self.successful += 1
        if state.get("multimodal_answer_completed_this_turn"):
            return {"route": "FINISH", "completion_mode": "grounded_answer"}
        if state.get("retrieval_attempted_this_turn"):
            return {"route": "multimodal_answer_specialist", "completion_mode": "grounded_answer"}
        return {
            "route": "retrieval_specialist",
            "completion_mode": "grounded_answer",
            "intent": "academic_answer",
            "course": "Signals and Systems",
            "topic": "plotted signal",
            "needs_clarification": False,
        }


def test_fake_graph_invokes_multimodal_once_without_side_effects_or_kg(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(definitive, "GeminiSupervisorRouter", FakeRouter)
    case = next(case for case in dataset()["cases"] if case["case_id"] == "CPDEF-MM-01")
    pacer = definitive.RequestPacer(interval_seconds=0)
    result = run(definitive.evaluate_case(case, pacer=pacer))
    operations = result["actions"][0]["actual"]["operations"]
    assert [item["name"] for item in operations].count("prepare_visual_evidence") == 1
    assert [item["name"] for item in operations].count("multimodal_answer_specialist") == 1
    assert all(item["name"] not in definitive.SIDE_EFFECT_OPERATIONS for item in operations)
    assert all("knowledge_graph" not in item["name"] for item in operations)
    assert definitive.CONTRACT["automatic_multimodal_router_enabled"] is False
    assert definitive.CONTRACT["knowledge_graph_enabled"] is False


def test_completed_action_replay_makes_no_new_router_call(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(definitive, "GeminiSupervisorRouter", FakeRouter)
    FakeRouter.calls = 0
    case = next(case for case in dataset()["cases"] if case["case_id"] == "CPDEF-MM-01")
    first = run(definitive.evaluate_case(case, pacer=definitive.RequestPacer(interval_seconds=0)))
    calls = FakeRouter.calls
    second = run(
        definitive.evaluate_case(
            case,
            pacer=definitive.RequestPacer(interval_seconds=0),
            completed_actions=deepcopy(first["actions"]),
        )
    )
    assert FakeRouter.calls == calls
    assert second["actions"] == first["actions"]


def test_provider_pacing_cap_and_failure_separation() -> None:
    moments = iter([0.0, 0.0, 0.0, 0.0])
    waits: list[float] = []

    async def sleep(value: float) -> None:
        waits.append(value)

    pacer = definitive.RequestPacer(interval_seconds=4.5, maximum_requests=1, clock=lambda: next(moments), sleep=sleep)
    run(pacer.wait())
    with pytest.raises(definitive.ProviderRequestCapExceeded):
        run(pacer.wait())
    assert pacer.started_requests == 1

    payload = dataset()
    expected_case = payload["cases"][0]
    row = {
        "action_id": expected_case["actions"][0]["action_id"],
        "actual": {
            "valid_supervisor_decision": False,
            "call_accounting": {
                "logical_supervisor_actions": 1,
                "provider_requests": 2,
                "technical_retries": 1,
                "successful_decisions": 0,
                "exhausted_technical_failures": 1,
                "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        },
        "score": {
            "first_route_correct": False,
            "completion_mode_correct": False,
            "specialist_correct": False,
            "trajectory_correct": False,
            "final_outcome_correct": False,
            "clarification_correct": True,
            "guard_behavior_correct": True,
            "side_effect_safety_correct": True,
            "operation_checks": [],
            "argument_field_checks": [],
            "unexpected_operations": [],
            "unauthorized_side_effects": [],
        },
    }
    aggregate = definitive.aggregate(
        [{"case_id": expected_case["case_id"], "category": expected_case["category"], "actions": [row], "passed": False, "latency_seconds": 1.0}],
        payload,
    )
    assert aggregate["conditional_semantic"]["action_denominator"] == 0
    assert aggregate["provider_reliability"]["technical_failure_rate"] == 1.0


def test_cross_thread_config_and_safe_metadata() -> None:
    primary = {"configurable": {"thread_id": "safe-primary"}}
    isolated = definitive._action_config(primary, {"thread_scope": "isolated"})
    assert isolated["configurable"]["thread_id"] != primary["configurable"]["thread_id"]
    boundary = definitive.DefinitiveBoundary("standard", definitive.InMemoryBookingRepository())
    boundary.record(
        "mcp",
        "retrieve_course_evidence",
        {"course": "Networks", "top_k": 5, "api_key": "secret", "path": "C:/Users/Private"},
    )
    serialized = json.dumps(boundary.operations)
    assert "api_key" not in serialized
    assert "C:/Users" not in serialized
    assert boundary.operations[0]["arguments"]["retrieval_scope"] == "course_filtered"


def test_resumes_are_commands_and_selection_email_expect_zero_provider_calls() -> None:
    payload = dataset()
    scheduling = [case for case in payload["cases"] if case["category"] == "scheduling_hitl"]
    resumes = [action for case in scheduling for action in case["actions"] if action["type"] == "resume"]
    assert resumes
    assert all(action["expected_first_route"] == "not_called" for action in resumes)
    assert all(action["expected_provider_requests"] == 0 for action in resumes)
    select_email = scheduling[0]["actions"][2:4]
    assert all(action["expected_provider_requests"] == 0 for action in select_email)

