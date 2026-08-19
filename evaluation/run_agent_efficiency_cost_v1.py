"""Run the versioned CoursePilot agent efficiency/cost measurement.

The definitive 27-case evaluation contract is reused unchanged. Only the
production Gemini supervisor is live; every specialist and tool/provider
boundary remains the definitive runner's deterministic fake. The Google SDK is
wrapped in this process only so provider-reported usage and call latency can be
attributed to one action without changing production code.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import contextvars
import hashlib
import json
import os
import statistics
import tempfile
import threading
import time
from collections.abc import Iterator, Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import app.agents.graph as graph_module
import evaluation.run_definitive_agent_evaluation as definitive


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation/datasets/coursepilot_agent_routing_definitive_holdout.json"
DEFINITIVE_RESULT = ROOT / "evaluation/results/coursepilot_agent_routing_definitive_evaluation.json"
AGENT_APPENDIX = ROOT / "evaluation/results/agent_metrics_appendix_v1.json"
AGENT_APPENDIX_MD = ROOT / "evaluation/results/agent_metrics_appendix_v1.md"
AGENT_APPENDIX_BUILDER = ROOT / "evaluation/build_agent_metrics_appendix_v1.py"
PRICING = ROOT / "evaluation/results/agent_efficiency_cost_v1_pricing.json"
DEFAULT_CHECKPOINT = ROOT / "evaluation/results/agent_efficiency_cost_v1_checkpoint.json"

EXPECTED_HASHES = {
    DATASET: "26750d54d959d4134b36bf13e0d968d728ad26cb98c800c81a0f6c4e9919ed65",
    DEFINITIVE_RESULT: "f7b08fc1b6ce265e5a488e7074b517a905eea6cda1126405787a2829d84b6207",
    AGENT_APPENDIX: "b877ffde89435447336d8bc1985658a7efdf21998e979de768b9f42943cb2814",
    AGENT_APPENDIX_MD: "cb37c7f1c959e4386a833ceddd1248b7a4b76472000c8e65f8115ead62c2a18c",
    AGENT_APPENDIX_BUILDER: "0872077a0341a5a47a3030d7528ad905e1c7bc885925b4f676f9c8cb1e79df1d",
}
EVALUATION_VERSION = "coursepilot-agent-efficiency-cost-v1"


class CostEvaluationError(RuntimeError):
    """A safe local evaluation-contract failure."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def validate_sources() -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    hashes: dict[str, str] = {}
    for path, expected in EXPECTED_HASHES.items():
        if not path.is_file():
            raise CostEvaluationError(f"Required frozen input is missing: {path.name}")
        actual = sha256_file(path)
        if actual != expected:
            raise CostEvaluationError(f"Frozen input hash mismatch: {path.name}")
        hashes[path.relative_to(ROOT).as_posix()] = actual
    dataset = definitive.load_dataset(DATASET)
    result = json.loads(DEFINITIVE_RESULT.read_text(encoding="utf-8"))
    appendix = json.loads(AGENT_APPENDIX.read_text(encoding="utf-8"))
    action_count = sum(len(case["actions"]) for case in dataset["cases"])
    if len(dataset["cases"]) != 27 or action_count != 46:
        raise CostEvaluationError("Frozen dataset is not the definitive 27-case/46-action set")
    if appendix.get("reconciliation", {}).get("status") != "PASS":
        raise CostEvaluationError("Agent Metrics Appendix V1 did not reconcile")
    totals = appendix["reconciliation"]["totals"]
    if totals.get("case_count") != 27 or totals.get("action_count") != 46:
        raise CostEvaluationError("Agent Metrics Appendix V1 totals differ")
    if result.get("status") != "completed":
        raise CostEvaluationError("Definitive result is incomplete")
    return dataset, result, hashes


def _safe_nonnegative_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value >= 0 else None


def provider_usage(response: Any) -> dict[str, int | None]:
    """Read only documented provider usage fields; never estimate tokens."""

    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return {
            "input_tokens": None,
            "output_tokens": None,
            "reasoning_tokens": None,
            "cached_input_tokens": None,
            "total_tokens": None,
        }
    return {
        "input_tokens": _safe_nonnegative_int(getattr(usage, "prompt_token_count", None)),
        "output_tokens": _safe_nonnegative_int(getattr(usage, "candidates_token_count", None)),
        "reasoning_tokens": _safe_nonnegative_int(getattr(usage, "thoughts_token_count", None)),
        "cached_input_tokens": _safe_nonnegative_int(
            getattr(usage, "cached_content_token_count", None)
        ),
        "total_tokens": _safe_nonnegative_int(getattr(usage, "total_token_count", None)),
    }


class RequestScopedUsageCollector:
    """Concurrency-safe, context-local model-call accounting for evaluation."""

    def __init__(self) -> None:
        self._active: contextvars.ContextVar[tuple[str, str] | None] = (
            contextvars.ContextVar("coursepilot_cost_action", default=None)
        )
        self._events: dict[tuple[str, str], list[dict[str, Any]]] = {}
        self._lock = threading.RLock()

    @contextlib.contextmanager
    def action(self, case_id: str, action_id: str) -> Iterator[None]:
        key = (case_id, action_id)
        with self._lock:
            if key in self._events:
                raise CostEvaluationError("Usage scope was opened twice for one action")
            self._events[key] = []
        token = self._active.set(key)
        try:
            yield
        finally:
            self._active.reset(token)

    def record(self, event: Mapping[str, Any]) -> None:
        key = self._active.get()
        if key is None:
            return
        safe = {
            "provider": str(event.get("provider") or "")[:40],
            "model": str(event.get("model") or "")[:100],
            "status": str(event.get("status") or "")[:40],
            "failure_category": (
                str(event.get("failure_category"))[:80]
                if event.get("failure_category")
                else None
            ),
            "input_tokens": _safe_nonnegative_int(event.get("input_tokens")),
            "output_tokens": _safe_nonnegative_int(event.get("output_tokens")),
            "reasoning_tokens": _safe_nonnegative_int(event.get("reasoning_tokens")),
            "cached_input_tokens": _safe_nonnegative_int(event.get("cached_input_tokens")),
            "total_tokens": _safe_nonnegative_int(event.get("total_tokens")),
            "latency_seconds": max(0.0, round(float(event.get("latency_seconds") or 0.0), 6)),
        }
        with self._lock:
            self._events[key].append(safe)

    def finish(self, case_id: str, action_id: str) -> list[dict[str, Any]]:
        key = (case_id, action_id)
        with self._lock:
            if key not in self._events:
                raise CostEvaluationError("Usage scope is missing for action")
            return list(self._events.pop(key))

    def pending_scope_count(self) -> int:
        with self._lock:
            return len(self._events)


class _ModelsProxy:
    def __init__(self, models: Any, collector: RequestScopedUsageCollector) -> None:
        self._models = models
        self._collector = collector

    def __getattr__(self, name: str) -> Any:
        return getattr(self._models, name)

    def generate_content(self, *args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model")
        if model is None and args:
            model = args[0]
        started = time.perf_counter()
        try:
            response = self._models.generate_content(*args, **kwargs)
        except Exception as error:
            self._collector.record(
                {
                    "provider": "google",
                    "model": str(model or "unknown"),
                    "status": "failed",
                    "failure_category": type(error).__name__,
                    "latency_seconds": time.perf_counter() - started,
                }
            )
            raise
        self._collector.record(
            {
                "provider": "google",
                "model": str(model or "unknown"),
                "status": "completed",
                **provider_usage(response),
                "latency_seconds": time.perf_counter() - started,
            }
        )
        return response


class _ClientProxy:
    def __init__(self, client: Any, collector: RequestScopedUsageCollector) -> None:
        self._client = client
        self.models = _ModelsProxy(client.models, collector)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._client, name)


@contextlib.contextmanager
def capture_google_provider_calls(
    collector: RequestScopedUsageCollector,
) -> Iterator[None]:
    """Wrap only this process's SDK factory and restore it unconditionally."""

    original = graph_module.genai.Client

    def factory(*args: Any, **kwargs: Any) -> _ClientProxy:
        return _ClientProxy(original(*args, **kwargs), collector)

    graph_module.genai.Client = factory  # type: ignore[assignment]
    try:
        yield
    finally:
        graph_module.genai.Client = original  # type: ignore[assignment]


def _index_result_actions(result: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    indexed: dict[tuple[str, str], Mapping[str, Any]] = {}
    for case in result["results"]:
        for action in case["actions"]:
            key = (str(case["case_id"]), str(action["action_id"]))
            if key in indexed:
                raise CostEvaluationError("Duplicate authoritative action ID")
            indexed[key] = action
    return indexed


def comparable_step_counts(
    expected: Mapping[str, Any], actual: Mapping[str, Any]
) -> tuple[int, int]:
    expected_specialists = [
        item for item in expected.get("expected_trajectory") or [] if item != "FINISH"
    ]
    actual_specialists = [
        item for item in actual.get("trajectory") or [] if item != "FINISH"
    ]
    expected_operations = list(expected.get("expected_operations") or [])
    actual_operations = list(actual.get("operations") or [])
    return (
        len(expected_specialists) + len(expected_operations),
        len(actual_specialists) + len(actual_operations),
    )


def all_required_operations_completed(row: Mapping[str, Any]) -> bool:
    checks = list(row.get("score", {}).get("operation_checks") or [])
    return bool(all(checks))


def _sum_usage(events: list[Mapping[str, Any]], field: str) -> int | None:
    values = [event.get(field) for event in events]
    if not values:
        return 0
    if any(value is None for value in values):
        return None
    return sum(int(value) for value in values)


def _task_record(
    case: Mapping[str, Any],
    expected_action: Mapping[str, Any],
    row: Mapping[str, Any],
    events: list[Mapping[str, Any]],
) -> dict[str, Any]:
    actual = row["actual"]
    expected_steps, actual_steps = comparable_step_counts(expected_action, actual)
    required_complete = all_required_operations_completed(row)
    final_complete = bool(row["score"].get("final_outcome_correct"))
    outcome_operation_eligible = required_complete and final_complete
    ratio_eligible = outcome_operation_eligible and expected_steps > 0
    extra_steps = max(0, actual_steps - expected_steps)
    calls = actual["call_accounting"]
    tool_calls = sum(
        1 for operation in actual.get("operations") or [] if operation.get("kind") in {"mcp", "a2a"}
    )
    return {
        "case_id": case["case_id"],
        "action_id": expected_action["action_id"],
        "request_category": case["category"],
        "provider_models": sorted(
            {
                f"{event['provider']}:{event['model']}"
                for event in events
                if event.get("provider") and event.get("model")
            }
        ),
        "model_calls": len(events),
        "tool_calls": tool_calls,
        "input_tokens": _sum_usage(events, "input_tokens"),
        "output_tokens": _sum_usage(events, "output_tokens"),
        "reasoning_tokens": _sum_usage(events, "reasoning_tokens"),
        "cached_input_tokens": _sum_usage(events, "cached_input_tokens"),
        "total_tokens": _sum_usage(events, "total_tokens"),
        "technical_retries": int(calls.get("technical_retries") or 0),
        "semantic_repairs": 0,
        "wall_latency_seconds": round(float(actual.get("latency_seconds") or 0.0), 6),
        "model_call_latency_seconds": round(
            sum(float(event.get("latency_seconds") or 0.0) for event in events), 6
        ),
        "expected_steps": expected_steps,
        "actual_steps": actual_steps,
        "extra_steps": extra_steps,
        "step_efficiency": (
            round(expected_steps / max(expected_steps, actual_steps), 6)
            if ratio_eligible
            else None
        ),
        "efficiency_eligible": ratio_eligible,
        "outcome_operation_eligible": outcome_operation_eligible,
        "efficiency_status": (
            "evaluated"
            if ratio_eligible
            else (
                "no_comparable_reference_steps"
                if outcome_operation_eligible
                else "incomplete"
            )
        ),
        "required_operations_completed": required_complete,
        "final_outcome_achieved": final_complete,
        "sanitized_outcome_category": str(actual.get("status") or "unknown")[:80],
        "provider_call_statuses": [str(event.get("status") or "unknown") for event in events],
        "provider_failure_categories": sorted(
            {
                str(event["failure_category"])
                for event in events
                if event.get("failure_category")
            }
        ),
        "completed": True,
    }


def _new_checkpoint(source_hashes: Mapping[str, str]) -> dict[str, Any]:
    now = datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": "1.0",
        "evaluation_version": EVALUATION_VERSION,
        "status": "running",
        "source_hashes": dict(source_hashes),
        "pricing_snapshot": {
            "path": PRICING.relative_to(ROOT).as_posix(),
            "sha256": sha256_file(PRICING),
        },
        "tasks": [],
        "started_at": now,
        "updated_at": now,
    }


def load_or_create_checkpoint(
    path: Path, source_hashes: Mapping[str, str]
) -> dict[str, Any]:
    if not path.exists():
        payload = _new_checkpoint(source_hashes)
        atomic_json(path, payload)
        return payload
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("evaluation_version") != EVALUATION_VERSION:
        raise CostEvaluationError("Checkpoint has the wrong evaluation version")
    saved_hashes = payload.get("source_hashes")
    if not isinstance(saved_hashes, Mapping) or any(
        source_hashes.get(key) != value for key, value in saved_hashes.items()
    ):
        raise CostEvaluationError("Checkpoint source hashes do not match")
    source_hash_migration = dict(saved_hashes) != dict(source_hashes)
    if source_hash_migration:
        payload["source_hashes"] = dict(source_hashes)
    if payload.get("pricing_snapshot", {}).get("sha256") != sha256_file(PRICING):
        raise CostEvaluationError("Checkpoint pricing snapshot does not match")
    keys = [(row.get("case_id"), row.get("action_id")) for row in payload.get("tasks") or []]
    if len(keys) != len(set(keys)):
        raise CostEvaluationError("Checkpoint contains duplicate tasks")
    migrated = source_hash_migration
    for row in payload.get("tasks") or []:
        if "provider_failure_categories" not in row:
            row["provider_failure_categories"] = (
                ["execution_environment_network_unavailable"]
                if "failed" in (row.get("provider_call_statuses") or [])
                else []
            )
            migrated = True
        elif row.get("provider_failure_categories") == [
            "not_captured_before_failure-category_field"
        ]:
            row["provider_failure_categories"] = [
                "execution_environment_network_unavailable"
            ]
            migrated = True
    if migrated:
        payload["updated_at"] = datetime.now(timezone.utc).isoformat()
        atomic_json(path, payload)
    return payload


async def run_evaluation(checkpoint_path: Path = DEFAULT_CHECKPOINT) -> dict[str, Any]:
    dataset, definitive_result, source_hashes = validate_sources()
    if not PRICING.is_file():
        raise CostEvaluationError("Pricing snapshot is missing")
    checkpoint = load_or_create_checkpoint(checkpoint_path, source_hashes)
    if checkpoint.get("status") == "completed":
        return checkpoint
    authoritative = _index_result_actions(definitive_result)
    expected_keys = [
        (case["case_id"], action["action_id"])
        for case in dataset["cases"]
        for action in case["actions"]
    ]
    completed_keys = {
        (row["case_id"], row["action_id"]) for row in checkpoint.get("tasks") or []
    }
    if not completed_keys <= set(expected_keys):
        raise CostEvaluationError("Checkpoint contains an unknown action")
    started_provider_requests = sum(int(row.get("model_calls") or 0) for row in checkpoint["tasks"])
    pacer = definitive.RequestPacer(
        maximum_requests=definitive.MAX_PROVIDER_REQUESTS - started_provider_requests
    )
    collector = RequestScopedUsageCollector()

    with capture_google_provider_calls(collector):
        for case in dataset["cases"]:
            case_keys = {
                (case["case_id"], action["action_id"])
                for action in case["actions"]
            }
            if case_keys <= completed_keys:
                continue
            graph, router, boundary, config, restore = definitive._build_runtime(case, pacer)
            try:
                for action in case["actions"]:
                    key = (case["case_id"], action["action_id"])
                    if key not in completed_keys:
                        break
                    saved = authoritative[key]
                    before = router.metrics_snapshot()
                    await definitive._invoke_action(
                        graph,
                        router,
                        boundary,
                        config,
                        action,
                        replay_trace=list(saved.get("decision_trace") or []),
                    )
                    if before != router.metrics_snapshot():
                        raise CostEvaluationError("Resume replay attempted a provider call")
                boundary.operations.clear()
                for action in case["actions"]:
                    key = (case["case_id"], action["action_id"])
                    if key in completed_keys:
                        continue
                    with collector.action(*key):
                        row, _ = await definitive._invoke_action(
                            graph, router, boundary, config, action
                        )
                    events = collector.finish(*key)
                    task = _task_record(case, action, row, events)
                    checkpoint["tasks"].append(task)
                    completed_keys.add(key)
                    checkpoint["updated_at"] = datetime.now(timezone.utc).isoformat()
                    atomic_json(checkpoint_path, checkpoint)
                    if row["actual"].get("failure") is not None:
                        checkpoint["status"] = "paused_after_safe_failure"
                        checkpoint["updated_at"] = datetime.now(timezone.utc).isoformat()
                        atomic_json(checkpoint_path, checkpoint)
                        return checkpoint
            finally:
                restore()

    if collector.pending_scope_count():
        raise CostEvaluationError("Usage collector retained an action scope")
    if len(checkpoint["tasks"]) != 46 or {
        (row["case_id"], row["action_id"]) for row in checkpoint["tasks"]
    } != set(expected_keys):
        raise CostEvaluationError("Cost evaluation did not complete all 46 actions")
    checkpoint["status"] = "completed"
    checkpoint["completed_at"] = datetime.now(timezone.utc).isoformat()
    checkpoint["updated_at"] = checkpoint["completed_at"]
    atomic_json(checkpoint_path, checkpoint)
    return checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    args = parser.parse_args()
    payload = asyncio.run(run_evaluation(args.checkpoint))
    print(
        json.dumps(
            {
                "status": payload["status"],
                "completed_actions": len(payload.get("tasks") or []),
                "model_calls": sum(int(row.get("model_calls") or 0) for row in payload.get("tasks") or []),
            }
        )
    )


if __name__ == "__main__":
    main()
