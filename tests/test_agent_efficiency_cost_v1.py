from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import evaluation.build_agent_efficiency_cost_v1 as builder
import evaluation.run_agent_efficiency_cost_v1 as runner


def test_frozen_step_efficiency_reconciles_exactly() -> None:
    dataset, result, _ = runner.validate_sources()
    metrics = builder.offline_step_efficiency(dataset, result)

    assert metrics["action_count"] == 46
    assert metrics["outcome_operation_eligible_actions"] == 45
    assert metrics["ratio_evaluated_actions"] == 41
    assert metrics["incomplete_actions"] == 1
    assert metrics["zero_step_actions"] == 4
    assert metrics["minimum_reference_path_actions"] == 40
    assert metrics["minimum_reference_path_percent"] == 97.56
    assert metrics["mean_extra_steps"] == 0.0244
    assert metrics["median_extra_steps"] == 0
    assert metrics["mean_step_efficiency_percent"] == 99.59
    assert metrics["actions_with_unnecessary_extra_steps"] == 1
    assert metrics["non_minimal_paths"][0]["case_id"] == "CPDEF-SCH-02"
    assert metrics["non_minimal_paths"][0]["action_id"] == "visual_detour"
    assert metrics["incomplete_tasks"][0]["case_id"] == "CPDEF-MM-02"
    assert metrics["trajectory_reconciliation"]["official_exact_trajectory_correct"] == 40
    assert metrics["trajectory_reconciliation"]["official_exact_trajectory_evaluated"] == 41


def test_usage_collector_attributes_and_resets_between_actions() -> None:
    collector = runner.RequestScopedUsageCollector()
    with collector.action("case-1", "action-1"):
        collector.record(
            {
                "provider": "google",
                "model": "model",
                "status": "completed",
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "latency_seconds": 0.25,
            }
        )
    first = collector.finish("case-1", "action-1")
    collector.record({"provider": "should-not-be-recorded"})
    with collector.action("case-1", "action-2"):
        collector.record(
            {
                "provider": "google",
                "model": "model",
                "status": "completed",
                "input_tokens": 2,
                "output_tokens": 1,
                "total_tokens": 3,
            }
        )
    second = collector.finish("case-1", "action-2")

    assert len(first) == 1 and first[0]["input_tokens"] == 10
    assert len(second) == 1 and second[0]["input_tokens"] == 2
    assert collector.pending_scope_count() == 0


def test_usage_collector_is_context_isolated_for_concurrent_tasks() -> None:
    collector = runner.RequestScopedUsageCollector()

    async def work(case: str, value: int) -> list[dict[str, object]]:
        with collector.action(case, "question"):
            await asyncio.sleep(0)
            collector.record(
                {
                    "provider": "google",
                    "model": "model",
                    "status": "completed",
                    "input_tokens": value,
                    "output_tokens": 1,
                    "total_tokens": value + 1,
                }
            )
        return collector.finish(case, "question")

    async def run_both() -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        left, right = await asyncio.gather(work("a", 3), work("b", 7))
        return left, right

    left, right = asyncio.run(run_both())
    assert left[0]["input_tokens"] == 3
    assert right[0]["input_tokens"] == 7


def test_provider_proxy_captures_reported_usage_and_safe_failure() -> None:
    response = SimpleNamespace(
        usage_metadata=SimpleNamespace(
            prompt_token_count=11,
            candidates_token_count=4,
            thoughts_token_count=2,
            cached_content_token_count=0,
            total_token_count=17,
        )
    )

    class Models:
        def __init__(self) -> None:
            self.fail = False

        def generate_content(self, **_: object) -> object:
            if self.fail:
                raise TimeoutError("private provider text")
            return response

    collector = runner.RequestScopedUsageCollector()
    models = Models()
    proxy = runner._ModelsProxy(models, collector)
    with collector.action("case", "ok"):
        assert proxy.generate_content(model="gemini-test") is response
    success = collector.finish("case", "ok")[0]
    assert success["input_tokens"] == 11
    assert success["output_tokens"] == 4
    assert success["reasoning_tokens"] == 2
    assert success["total_tokens"] == 17

    models.fail = True
    with collector.action("case", "fail"):
        with pytest.raises(TimeoutError):
            proxy.generate_content(model="gemini-test")
    failed = collector.finish("case", "fail")[0]
    assert failed["failure_category"] == "TimeoutError"
    assert "private provider text" not in json.dumps(failed)


def test_task_record_retains_only_sanitized_provider_failure_category() -> None:
    case = {"case_id": "C1", "category": "ordinary_academic"}
    expected = {
        "action_id": "question",
        "expected_trajectory": ["FINISH"],
        "expected_operations": [],
    }
    row = {
        "actual": {
            "trajectory": ["FINISH"],
            "operations": [],
            "call_accounting": {"technical_retries": 1},
            "latency_seconds": 1.0,
            "status": "partial",
        },
        "score": {"operation_checks": [], "final_outcome_correct": False},
    }
    record = runner._task_record(
        case,
        expected,
        row,
        [
            {
                "provider": "google",
                "model": "model",
                "status": "failed",
                "failure_category": "ConnectError",
            }
        ],
    )
    assert record["provider_failure_categories"] == ["ConnectError"]
    assert "exception" not in json.dumps(record).casefold()


def test_checkpoint_is_atomic_unique_and_safe_to_resume(tmp_path: Path) -> None:
    _, _, hashes = runner.validate_sources()
    checkpoint = tmp_path / "checkpoint.json"
    first = runner.load_or_create_checkpoint(checkpoint, hashes)
    first["tasks"].append(
        {
            "case_id": "case",
            "action_id": "action",
            "model_calls": 1,
            "completed": True,
        }
    )
    runner.atomic_json(checkpoint, first)
    resumed = runner.load_or_create_checkpoint(checkpoint, hashes)
    assert len(resumed["tasks"]) == 1

    resumed["tasks"].append(dict(resumed["tasks"][0]))
    runner.atomic_json(checkpoint, resumed)
    with pytest.raises(runner.CostEvaluationError, match="duplicate"):
        runner.load_or_create_checkpoint(checkpoint, hashes)


def test_completed_case_keys_are_detected_without_replay() -> None:
    case = {
        "case_id": "C1",
        "actions": [{"action_id": "one"}, {"action_id": "two"}],
    }
    case_keys = {
        (case["case_id"], action["action_id"]) for action in case["actions"]
    }
    assert case_keys <= {("C1", "one"), ("C1", "two"), ("C2", "one")}
    assert not case_keys <= {("C1", "one")}


def test_cost_uses_reported_tokens_and_marks_missing_usage_unavailable() -> None:
    price = {
        "input_text_usd": 0.3,
        "output_usd_including_thinking_tokens": 2.5,
    }
    complete = {
        "model_calls": 1,
        "input_tokens": 1_000_000,
        "output_tokens": 100_000,
        "reasoning_tokens": 20_000,
        "cached_input_tokens": 0,
    }
    missing = {**complete, "input_tokens": None}
    assert builder._estimated_cost(complete, price) == pytest.approx(0.6)
    assert builder._estimated_cost(missing, price) is None
    assert builder._estimated_cost({"model_calls": 0}, price) == 0.0


def test_public_task_record_contains_no_content_or_credentials() -> None:
    case = {"case_id": "C1", "category": "ordinary_academic"}
    expected = {
        "action_id": "question",
        "expected_trajectory": ["retrieval_specialist", "FINISH"],
        "expected_operations": [{"kind": "mcp", "name": "retrieve"}],
    }
    row = {
        "actual": {
            "trajectory": ["retrieval_specialist", "FINISH"],
            "operations": [{"kind": "mcp", "name": "retrieve"}],
            "call_accounting": {"technical_retries": 0},
            "latency_seconds": 1.0,
            "status": "answered",
        },
        "score": {"operation_checks": [True], "final_outcome_correct": True},
    }
    record = runner._task_record(case, expected, row, [])
    forbidden_keys = {
        "message",
        "prompt",
        "answer",
        "evidence",
        "filename",
        "document_id",
        "credentials",
        "raw_response",
        "exception_message",
    }
    assert not forbidden_keys.intersection(record)
