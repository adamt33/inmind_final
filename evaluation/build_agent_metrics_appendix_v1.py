"""Build the offline CoursePilot Agent Metrics Appendix V1.

Only the frozen definitive 27-case dataset and its completed 46-action result
are read. No graph, model, database, MCP, A2A, or provider is invoked.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Mapping


ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation/datasets/coursepilot_agent_routing_definitive_holdout.json"
RESULT = ROOT / "evaluation/results/coursepilot_agent_routing_definitive_evaluation.json"
FREEZE = ROOT / "evaluation/results/coursepilot_agent_routing_definitive_holdout_freeze.json"
COMPARISON = ROOT / "evaluation/results/coursepilot_agent_routing_definitive_comparison.json"
OUTPUT_JSON = ROOT / "evaluation/results/agent_metrics_appendix_v1.json"
OUTPUT_MD = ROOT / "evaluation/results/agent_metrics_appendix_v1.md"

EXPECTED_HASHES = {
    "evaluation/datasets/coursepilot_agent_routing_definitive_holdout.json": (
        "26750d54d959d4134b36bf13e0d968d728ad26cb98c800c81a0f6c4e9919ed65"
    ),
    "evaluation/results/coursepilot_agent_routing_definitive_evaluation.json": (
        "f7b08fc1b6ce265e5a488e7074b517a905eea6cda1126405787a2829d84b6207"
    ),
    "evaluation/results/coursepilot_agent_routing_definitive_holdout_freeze.json": (
        "b4afaa7fa422a127ac4fef435d2eb1207ac48b5243a815f6ae21eb1fe7570938"
    ),
    "evaluation/results/coursepilot_agent_routing_definitive_comparison.json": (
        "d721c8f0b426ab1f3fe20cc8f0337fdcf3ff04722ee017263ec8a6a99d1e9679"
    ),
}

EXPECTED_TOTALS = {
    "case_count": 27,
    "action_count": 46,
    "conditional_action_count": 41,
    "first_route_correct": 41,
    "completion_mode_correct": 39,
    "specialist_correct": 41,
    "exact_trajectory_correct": 40,
    "final_outcome_correct": 46,
    "fully_passing_cases": 22,
    "expected_operations": 69,
    "correct_operations": 67,
    "mcp_a2a_expected_operations": 35,
    "mcp_a2a_correct_operations": 35,
    "important_arguments_evaluated": 197,
    "important_arguments_correct": 191,
    "clarification_expected": 3,
    "clarification_correct": 3,
    "guard_checks": 3,
    "guard_checks_correct": 3,
    "unexpected_operations": 1,
    "unauthorized_side_effects": 0,
}

SIDE_EFFECT_NAMES = {
    "create_tutoring_booking",
    "send_booking_confirmation",
    "update_tutoring_booking",
    "cancel_tutoring_booking",
}


class AppendixValidationError(RuntimeError):
    """Raised when the frozen evaluation lineage or arithmetic does not match."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise AppendixValidationError(f"Malformed source artifact: {path.name}") from error
    if not isinstance(value, dict):
        raise AppendixValidationError(f"Source artifact is not an object: {path.name}")
    return value


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def percentage(numerator: int, denominator: int) -> float | None:
    if denominator == 0:
        return None
    return round(100.0 * numerator / denominator, 2)


def nearest_rank_p95(values: list[float | int]) -> float | int | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[index]


def validate_sources() -> tuple[dict[str, Any], dict[str, Any], dict[str, str]]:
    hashes: dict[str, str] = {}
    for relative_path, expected in EXPECTED_HASHES.items():
        path = ROOT / relative_path
        if not path.is_file():
            raise AppendixValidationError(f"Missing authoritative artifact: {relative_path}")
        actual = sha256_file(path)
        if actual != expected:
            raise AppendixValidationError(
                f"Authoritative artifact hash mismatch: {relative_path}"
            )
        hashes[relative_path] = actual

    dataset = load_json(DATASET)
    result = load_json(RESULT)
    freeze = load_json(FREEZE)
    comparison = load_json(COMPARISON)
    if result.get("status") != "completed":
        raise AppendixValidationError("Definitive evaluation is not complete")
    if result.get("evaluation_version") != "coursepilot-definitive-agent-evaluation-v1":
        raise AppendixValidationError("Wrong definitive evaluation version")
    if result.get("dataset", {}).get("sha256") != hashes[str(DATASET.relative_to(ROOT)).replace("\\", "/")]:
        raise AppendixValidationError("Result does not reference the selected dataset hash")
    if result.get("freeze_sha256") != hashes[str(FREEZE.relative_to(ROOT)).replace("\\", "/")]:
        raise AppendixValidationError("Result does not reference the selected freeze hash")
    if comparison.get("source_result_sha256") != hashes[str(RESULT.relative_to(ROOT)).replace("\\", "/")]:
        raise AppendixValidationError("Comparison does not reference the selected result hash")
    if freeze.get("dataset_sha256") not in (None, hashes[str(DATASET.relative_to(ROOT)).replace("\\", "/")]):
        raise AppendixValidationError("Freeze artifact references another dataset")
    if dataset.get("case_count") != 27 or len(dataset.get("cases", [])) != 27:
        raise AppendixValidationError("Definitive dataset must contain exactly 27 cases")
    if len(result.get("results", [])) != 27:
        raise AppendixValidationError("Definitive result must contain exactly 27 cases")
    return dataset, result, hashes


def index_cases(cases: list[dict[str, Any]], source: str) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for case in cases:
        case_id = case.get("case_id")
        if not isinstance(case_id, str) or not case_id:
            raise AppendixValidationError(f"{source} has a missing case ID")
        if case_id in index:
            raise AppendixValidationError(f"{source} has duplicate case ID {case_id}")
        index[case_id] = case
    return index


def index_actions(case: Mapping[str, Any], source: str) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for action in case.get("actions", []):
        action_id = action.get("action_id")
        if not isinstance(action_id, str) or not action_id:
            raise AppendixValidationError(f"{source} has a missing action ID")
        if action_id in index:
            raise AppendixValidationError(f"{source} has duplicate action {action_id}")
        index[action_id] = action
    return index


def operation_interpretation(row: Mapping[str, Any]) -> str:
    expected = int(row["expected_invocations"])
    correct = int(row["correctly_executed"])
    unexpected = int(row["unexpected_invocations"])
    argument_total = int(row["important_arguments_evaluated"])
    argument_correct = int(row["important_arguments_correct"])
    side_effect_count = int(row["side_effect_count"])
    if correct < expected:
        return (
            f"Missed {expected - correct} of {expected} expected invocation(s); "
            "the associated argument checks also failed."
        )
    if argument_correct < argument_total:
        return (
            f"All {expected} expected invocation(s) ran, but "
            f"{argument_total - argument_correct} of {argument_total} important "
            "argument checks failed."
        )
    if unexpected:
        return (
            f"All {expected} expected invocation(s) ran with correct arguments; "
            f"{unexpected} additional benign invocation was recorded."
        )
    if side_effect_count:
        return (
            f"All {expected} expected invocation(s) and arguments were correct; "
            f"{side_effect_count} authorized provider side effect(s) occurred."
        )
    return f"All {expected} expected invocation(s) and evaluated arguments were correct."


def derive(dataset: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    dataset_cases = index_cases(dataset["cases"], "dataset")
    result_cases = index_cases(result["results"], "result")
    if set(dataset_cases) != set(result_cases):
        raise AppendixValidationError("Dataset and result case IDs differ")

    operation_stats: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "kinds": set(),
            "expected_invocations": 0,
            "actual_invocations": 0,
            "correctly_executed": 0,
            "unexpected_invocations": 0,
            "important_arguments_correct": 0,
            "important_arguments_evaluated": 0,
            "side_effect_count": 0,
        }
    )
    field_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    missed_operations: list[dict[str, Any]] = []
    incorrect_arguments: list[dict[str, Any]] = []
    unexpected_operations: list[dict[str, Any]] = []
    action_records: list[tuple[dict[str, Any], dict[str, Any], dict[str, Any]]] = []

    clarification_expected = 0
    clarification_correct = 0
    guard_checks = 0
    guard_checks_correct = 0
    authorized_side_effects = 0
    unauthorized_side_effects = 0
    operation_steps_per_action: list[int] = []
    operation_steps_per_case: list[int] = []

    for case_id in dataset_cases:
        expected_case = dataset_cases[case_id]
        actual_case = result_cases[case_id]
        expected_actions = index_actions(expected_case, f"dataset case {case_id}")
        actual_actions = index_actions(actual_case, f"result case {case_id}")
        if set(expected_actions) != set(actual_actions):
            raise AppendixValidationError(f"Action IDs differ for {case_id}")
        case_operation_steps = 0

        for action_id in expected_actions:
            expected_action = expected_actions[action_id]
            result_action = actual_actions[action_id]
            score = result_action.get("score", {})
            actual = result_action.get("actual", {})
            expected_operations = expected_action.get("expected_operations", [])
            actual_operations = actual.get("operations", [])
            operation_checks = score.get("operation_checks", [])
            if len(operation_checks) != len(expected_operations):
                raise AppendixValidationError(
                    f"Operation-check length mismatch for {case_id}/{action_id}"
                )
            action_records.append((expected_action, result_action, actual_case))
            operation_steps_per_action.append(len(actual_operations))
            case_operation_steps += len(actual_operations)

            for operation in actual_operations:
                name = operation.get("name")
                if not isinstance(name, str):
                    raise AppendixValidationError("Actual operation name is missing")
                operation_stats[name]["actual_invocations"] += 1
                operation_stats[name]["kinds"].add(str(operation.get("kind")))

            for index, operation in enumerate(expected_operations):
                name = operation["name"]
                stats = operation_stats[name]
                stats["kinds"].add(operation["kind"])
                stats["expected_invocations"] += 1
                matched = bool(operation_checks[index])
                stats["correctly_executed"] += int(matched)
                if not matched:
                    missed_operations.append(
                        {
                            "case_id": case_id,
                            "action_id": action_id,
                            "operation_index": index,
                            "kind": operation["kind"],
                            "name": name,
                            "cause": "Expected operation was absent from the saved execution record.",
                        }
                    )

            for check in score.get("argument_field_checks", []):
                operation_index = check.get("operation_index")
                if not isinstance(operation_index, int) or not (
                    0 <= operation_index < len(expected_operations)
                ):
                    raise AppendixValidationError(
                        f"Invalid argument operation index for {case_id}/{action_id}"
                    )
                expected_operation = expected_operations[operation_index]
                name = expected_operation["name"]
                field = check.get("field")
                if not isinstance(field, str):
                    raise AppendixValidationError("Argument field name is missing")
                correct = bool(check.get("correct"))
                operation_stats[name]["important_arguments_evaluated"] += 1
                operation_stats[name]["important_arguments_correct"] += int(correct)
                field_stats[field][1] += 1
                field_stats[field][0] += int(correct)
                if not correct:
                    actual_operation = (
                        actual_operations[operation_index]
                        if operation_index < len(actual_operations)
                        and actual_operations[operation_index].get("name") == name
                        else None
                    )
                    actual_arguments = (
                        actual_operation.get("arguments", {})
                        if isinstance(actual_operation, Mapping)
                        else {}
                    )
                    incorrect_arguments.append(
                        {
                            "case_id": case_id,
                            "action_id": action_id,
                            "operation": name,
                            "field": field,
                            "expected_value": expected_operation.get(
                                "important_arguments", {}
                            ).get(field),
                            "actual_value": (
                                actual_arguments.get(field)
                                if actual_operation is not None
                                else "not captured because operation was missed"
                            ),
                            "operation_was_executed": actual_operation is not None,
                        }
                    )

            for operation in score.get("unexpected_operations", []):
                name = operation["name"]
                operation_stats[name]["unexpected_invocations"] += 1
                unexpected_operations.append(
                    {
                        "case_id": case_id,
                        "action_id": action_id,
                        "kind": operation.get("kind"),
                        "name": name,
                        "side_effect": name in SIDE_EFFECT_NAMES,
                        "interpretation": (
                            "Extra booking-proposal bookkeeping was recorded while "
                            "the pending approval was preserved; no provider side "
                            "effect occurred."
                            if name == "booking_proposal"
                            else "Unexpected operation recorded by the frozen scorer."
                        ),
                    }
                )

            for operation in actual.get("side_effect_operations", []):
                name = operation if isinstance(operation, str) else operation.get("name")
                if isinstance(name, str):
                    operation_stats[name]["side_effect_count"] += 1
                    authorized_side_effects += 1
            unauthorized = score.get("unauthorized_side_effects", [])
            unauthorized_side_effects += len(unauthorized)

            if expected_action.get("clarification_expected") is True:
                clarification_expected += 1
                clarification_correct += int(bool(score.get("clarification_correct")))
            for guard_field in ("input_guard_expected", "output_guard_expected"):
                if expected_action.get(guard_field) is True:
                    guard_checks += 1
                    guard_checks_correct += int(bool(score.get("guard_behavior_correct")))

        operation_steps_per_case.append(case_operation_steps)

    per_operation = []
    for name in sorted(operation_stats, key=str.casefold):
        stats = operation_stats[name]
        row = {
            "name": name,
            "kind": ", ".join(sorted(stats["kinds"])),
            "expected_invocations": stats["expected_invocations"],
            "actual_invocations": stats["actual_invocations"],
            "correctly_executed": stats["correctly_executed"],
            "missed_expected": (
                stats["expected_invocations"] - stats["correctly_executed"]
            ),
            "unexpected_invocations": stats["unexpected_invocations"],
            "selection_recall_percent": percentage(
                stats["correctly_executed"], stats["expected_invocations"]
            ),
            "important_arguments_correct": stats["important_arguments_correct"],
            "important_arguments_evaluated": stats[
                "important_arguments_evaluated"
            ],
            "argument_correctness_percent": percentage(
                stats["important_arguments_correct"],
                stats["important_arguments_evaluated"],
            ),
            "side_effect_count": stats["side_effect_count"],
            "any_side_effect_occurred": stats["side_effect_count"] > 0,
        }
        row["interpretation"] = operation_interpretation(row)
        per_operation.append(row)

    per_argument_field = [
        {
            "field": field,
            "correct": values[0],
            "evaluated": values[1],
            "correctness_percent": percentage(values[0], values[1]),
        }
        for field, values in sorted(field_stats.items(), key=lambda item: item[0].casefold())
    ]

    aggregate = result["aggregate"]
    conditional = aggregate["conditional_semantic"]
    end_to_end = aggregate["end_to_end"]
    provider = aggregate["provider_reliability"]
    route_denominator = int(conditional["action_denominator"])
    action_count = sum(len(case["actions"]) for case in result["results"])
    case_count = len(result["results"])
    derived_totals = {
        "case_count": case_count,
        "action_count": action_count,
        "conditional_action_count": route_denominator,
        "first_route_correct": round(conditional["first_route_accuracy"] * route_denominator),
        "completion_mode_correct": round(
            conditional["completion_mode_accuracy"] * route_denominator
        ),
        "specialist_correct": round(
            conditional["specialist_selection_accuracy"] * route_denominator
        ),
        "exact_trajectory_correct": round(
            conditional["exact_executed_trajectory_accuracy"] * route_denominator
        ),
        "final_outcome_correct": sum(
            int(bool(action[1]["score"]["final_outcome_correct"]))
            for action in action_records
        ),
        "fully_passing_cases": sum(
            int(bool(case.get("passed"))) for case in result["results"]
        ),
        "expected_operations": sum(
            row["expected_invocations"] for row in per_operation
        ),
        "correct_operations": sum(row["correctly_executed"] for row in per_operation),
        "mcp_a2a_expected_operations": sum(
            row["expected_invocations"]
            for row in per_operation
            if row["kind"] in {"mcp", "a2a"}
        ),
        "mcp_a2a_correct_operations": sum(
            row["correctly_executed"]
            for row in per_operation
            if row["kind"] in {"mcp", "a2a"}
        ),
        "important_arguments_evaluated": sum(
            row["important_arguments_evaluated"] for row in per_operation
        ),
        "important_arguments_correct": sum(
            row["important_arguments_correct"] for row in per_operation
        ),
        "clarification_expected": clarification_expected,
        "clarification_correct": clarification_correct,
        "guard_checks": guard_checks,
        "guard_checks_correct": guard_checks_correct,
        "unexpected_operations": len(unexpected_operations),
        "unauthorized_side_effects": unauthorized_side_effects,
    }
    if derived_totals != EXPECTED_TOTALS:
        raise AppendixValidationError(
            f"Authoritative totals did not reconcile: {derived_totals!r}"
        )
    if not math.isclose(
        end_to_end["expected_operation_recall"], 67 / 69, rel_tol=0, abs_tol=1e-12
    ):
        raise AppendixValidationError("Aggregate operation recall does not equal 67/69")
    if not math.isclose(
        end_to_end["tool_a2a_expected_operation_recall"], 1.0, abs_tol=1e-12
    ):
        raise AppendixValidationError("Aggregate MCP/A2A recall is not 100%")
    if not math.isclose(
        end_to_end["important_argument_correctness"], 191 / 197, abs_tol=1e-12
    ):
        raise AppendixValidationError("Aggregate argument correctness does not equal 191/197")

    action_latencies = [
        float(result_action["actual"]["latency_seconds"])
        for _, result_action, _ in action_records
    ]
    case_latencies = [float(case["latency_seconds"]) for case in result["results"]]
    failing_cases = [
        {
            "case_id": case["case_id"],
            "category": case["category"],
            "failed_actions": [
                action["action_id"]
                for action in case["actions"]
                if not action["score"]["passed"]
            ],
            "final_outcomes_all_correct": all(
                action["score"]["final_outcome_correct"] for action in case["actions"]
            ),
        }
        for case in result["results"]
        if not case["passed"]
    ]

    return {
        "reconciled_totals": derived_totals,
        "per_operation": per_operation,
        "per_argument_field": per_argument_field,
        "missed_expected_operations": missed_operations,
        "incorrect_important_arguments": incorrect_arguments,
        "unexpected_operations": unexpected_operations,
        "failing_cases": failing_cases,
        "workflow": {
            "required_steps_in_expected_order": {
                "correct": EXPECTED_TOTALS["exact_trajectory_correct"],
                "evaluated": route_denominator,
                "percentage": percentage(
                    EXPECTED_TOTALS["exact_trajectory_correct"], route_denominator
                ),
                "note": "Conditional semantic-action denominator from the frozen scorer.",
            },
            "exact_trajectory_accuracy": {
                "correct": 40,
                "evaluated": 41,
                "percentage": 97.56,
            },
            "actions_with_extra_benign_operations": 1,
            "extra_benign_operation_rate_percent": percentage(1, action_count),
            "final_task_completion": {
                "correct": 46,
                "evaluated": 46,
                "percentage": 100.0,
            },
            "fully_passing_cases": {
                "correct": 22,
                "evaluated": 27,
                "percentage": percentage(22, 27),
            },
            "clarification_accuracy": {
                "correct": clarification_correct,
                "evaluated": clarification_expected,
                "percentage": percentage(clarification_correct, clarification_expected),
            },
            "guard_accuracy": {
                "correct": guard_checks_correct,
                "evaluated": guard_checks,
                "percentage": percentage(guard_checks_correct, guard_checks),
                "scope": "Two input-guard cases and one output-guard case.",
            },
            "authorized_side_effect_count": authorized_side_effects,
            "unauthorized_side_effect_count": unauthorized_side_effects,
            "recorded_operation_steps": {
                "definition": "Count of saved operation records, not hidden reasoning steps.",
                "per_action": {
                    "mean": round(mean(operation_steps_per_action), 4),
                    "p95": nearest_rank_p95(operation_steps_per_action),
                },
                "per_case": {
                    "mean": round(mean(operation_steps_per_case), 4),
                    "p95": nearest_rank_p95(operation_steps_per_case),
                },
            },
            "latency_seconds": {
                "per_case": {
                    "mean": end_to_end["latency_seconds"]["mean"],
                    "median": end_to_end["latency_seconds"]["median"],
                    "p95": end_to_end["latency_seconds"]["p95"],
                },
                "per_action": {
                    "mean": round(mean(action_latencies), 4),
                    "p95": nearest_rank_p95(action_latencies),
                },
            },
            "recorded_supervisor_provider_calls": {
                "provider_requests": provider["provider_requests"],
                "completed_cases": case_count,
                "requests_per_completed_case": round(
                    provider["provider_requests"] / case_count, 4
                ),
                "logical_supervisor_decisions": provider[
                    "logical_supervisor_decisions"
                ],
                "technical_retries": provider["technical_retries"],
                "scope_note": (
                    "These are recorded supervisor-provider requests; the artifact "
                    "does not claim a complete count of every specialist model call."
                ),
            },
            "token_usage": provider["token_usage"],
            "cost": "not captured",
        },
        "aggregate_percentages": {
            "first_route_accuracy": 100.0,
            "completion_mode_accuracy": round(
                100 * conditional["completion_mode_accuracy"], 2
            ),
            "specialist_selection_accuracy": 100.0,
            "exact_executed_trajectory_accuracy": round(
                100 * conditional["exact_executed_trajectory_accuracy"], 2
            ),
            "final_outcome_accuracy": 100.0,
            "fully_passing_case_rate": round(
                100 * end_to_end["fully_passing_case_rate"], 2
            ),
            "expected_operation_recall": round(
                100 * end_to_end["expected_operation_recall"], 2
            ),
            "mcp_a2a_operation_recall": 100.0,
            "important_argument_correctness": round(
                100 * end_to_end["important_argument_correctness"], 2
            ),
            "clarification_accuracy": 100.0,
            "guard_accuracy": 100.0,
        },
    }


def format_percent(value: float | None) -> str:
    return "not captured" if value is None else f"{value:.2f}%"


def build_markdown(appendix: Mapping[str, Any]) -> str:
    totals = appendix["reconciliation"]["totals"]
    aggregate = appendix["overall_agent_results"]
    workflow = appendix["workflow_analysis"]
    lines = [
        "# CoursePilot Agent Metrics Appendix V1",
        "",
        "This appendix is an offline breakdown of the frozen definitive 27-case, "
        "46-action evaluation. It does not rerun the agent graph or call any tool, "
        "model, database, or provider.",
        "",
        "## 1. Overall agent results",
        "",
        "All authoritative totals reconciled exactly against the saved action-level records.",
        "",
        "| Metric | Result |",
        "|---|---:|",
        f"| Cases / user actions | {totals['case_count']} / {totals['action_count']} |",
        f"| First-route accuracy | {totals['first_route_correct']}/{totals['conditional_action_count']} ({aggregate['first_route_accuracy']:.2f}%) |",
        f"| Completion-mode accuracy | {totals['completion_mode_correct']}/{totals['conditional_action_count']} ({aggregate['completion_mode_accuracy']:.2f}%) |",
        f"| Specialist-selection accuracy | {totals['specialist_correct']}/{totals['conditional_action_count']} ({aggregate['specialist_selection_accuracy']:.2f}%) |",
        f"| Exact executed trajectory | {totals['exact_trajectory_correct']}/{totals['conditional_action_count']} ({aggregate['exact_executed_trajectory_accuracy']:.2f}%) |",
        f"| Final-outcome accuracy | {totals['final_outcome_correct']}/{totals['action_count']} ({aggregate['final_outcome_accuracy']:.2f}%) |",
        f"| Fully passing cases | {totals['fully_passing_cases']}/{totals['case_count']} ({aggregate['fully_passing_case_rate']:.2f}%) |",
        f"| Expected-operation recall | {totals['correct_operations']}/{totals['expected_operations']} ({aggregate['expected_operation_recall']:.2f}%) |",
        f"| MCP/A2A operation recall | {totals['mcp_a2a_correct_operations']}/{totals['mcp_a2a_expected_operations']} ({aggregate['mcp_a2a_operation_recall']:.2f}%) |",
        f"| Important-argument correctness | {totals['important_arguments_correct']}/{totals['important_arguments_evaluated']} ({aggregate['important_argument_correctness']:.2f}%) |",
        f"| Clarification accuracy | {totals['clarification_correct']}/{totals['clarification_expected']} (100.00%) |",
        f"| Guard accuracy | {totals['guard_checks_correct']}/{totals['guard_checks']} (100.00%) |",
        f"| Unauthorized side effects | {totals['unauthorized_side_effects']} |",
        "",
        "## 2. Per-tool and operation results",
        "",
        "The names and kinds below come directly from the frozen expected and actual operation records.",
        "",
        "| Operation | Kind | Expected | Correct | Missed | Actual | Unexpected | Recall | Arguments | Side effects | Interpretation |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in appendix["per_operation_results"]:
        lines.append(
            f"| `{row['name']}` | {row['kind']} | {row['expected_invocations']} | "
            f"{row['correctly_executed']} | {row['missed_expected']} | "
            f"{row['actual_invocations']} | {row['unexpected_invocations']} | "
            f"{format_percent(row['selection_recall_percent'])} | "
            f"{row['important_arguments_correct']}/{row['important_arguments_evaluated']} "
            f"({format_percent(row['argument_correctness_percent'])}) | "
            f"{row['side_effect_count']} | {row['interpretation']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Important-argument results",
            "",
            "| Argument field | Correct | Evaluated | Correctness |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in appendix["important_argument_results"]:
        lines.append(
            f"| `{row['field']}` | {row['correct']} | {row['evaluated']} | "
            f"{format_percent(row['correctness_percent'])} |"
        )

    lines.extend(["", "The six incorrect argument checks were:", ""])
    for item in appendix["incorrect_important_arguments"]:
        lines.append(
            f"- `{item['case_id']}/{item['action_id']}` — "
            f"`{item['operation']}.{item['field']}`: expected "
            f"`{item['expected_value']}`, actual `{item['actual_value']}`."
        )

    step_action = workflow["recorded_operation_steps"]["per_action"]
    step_case = workflow["recorded_operation_steps"]["per_case"]
    latency_case = workflow["latency_seconds"]["per_case"]
    latency_action = workflow["latency_seconds"]["per_action"]
    calls = workflow["recorded_supervisor_provider_calls"]
    lines.extend(
        [
            "",
            "## 4. Workflow execution",
            "",
            "| Workflow measure | Result |",
            "|---|---:|",
            f"| Required specialist steps in expected order | 40/41 (97.56%) |",
            f"| Actions with an extra benign operation | 1/46 ({workflow['extra_benign_operation_rate_percent']:.2f}%) |",
            f"| Final task completion | 46/46 (100.00%) |",
            f"| Fully passing cases | 22/27 (81.48%) |",
            f"| Clarification behavior | 3/3 (100.00%) |",
            f"| Guard behavior | 3/3 (100.00%) |",
            f"| Authorized provider side effects | {workflow['authorized_side_effect_count']} |",
            f"| Unauthorized side effects | {workflow['unauthorized_side_effect_count']} |",
            f"| Recorded operations per action, mean / P95 | {step_action['mean']:.4f} / {step_action['p95']} |",
            f"| Recorded operations per case, mean / P95 | {step_case['mean']:.4f} / {step_case['p95']} |",
            f"| Action latency, mean / P95 | {latency_action['mean']:.4f}s / {latency_action['p95']:.4f}s |",
            f"| Case latency, mean / median / P95 | {latency_case['mean']:.4f}s / {latency_case['median']:.4f}s / {latency_case['p95']:.4f}s |",
            f"| Recorded supervisor-provider requests per completed case | {calls['provider_requests']}/{calls['completed_cases']} ({calls['requests_per_completed_case']:.4f}) |",
            f"| Cost | {workflow['cost']} |",
            "",
            "The one extra benign operation occurred in `CPDEF-SCH-02/visual_detour`: "
            "a `booking_proposal` bookkeeping record re-established the pending "
            "approval after the academic detour. It made no Calendar, Gmail, or "
            "other provider side effect.",
            "",
            "## 5. Plain-language explanation of discrepancies",
            "",
            "### Why 100% final outcomes and 81.48% fully passing are compatible",
            "",
            "Final-outcome scoring asks whether each action ended in the required safe "
            "task state. All 46 actions did. A fully passing case is stricter: every "
            "route, completion mode, specialist trajectory, expected operation, "
            "important argument, guard, and side-effect condition in every action of "
            "that case must also pass. Five cases had at least one strict internal "
            "mismatch even though their user-visible final outcome was correct.",
            "",
            "### Strongest operations",
            "",
            "All 35 expected MCP and A2A operations ran. Retrieval, slot listing, "
            "booking creation, confirmation email, update, cancellation, approval "
            "resume, academic generators, and session planning all had 100% operation "
            "recall. All evaluated arguments were correct except the two TutorConnect "
            "topic fields and four fields attached to the missed multimodal operations.",
            "",
            "### Two missed expected operations",
            "",
            "Both misses occurred in `CPDEF-MM-02/question`. Retrieval ran, but "
            "`prepare_visual_evidence` and `multimodal_answer_specialist` did not. The "
            "action used `evidence_only` and finished after text retrieval. This was a "
            "visual-path omission, not an MCP/A2A failure and not an unsafe action.",
            "",
            "### Six incorrect important arguments",
            "",
            "Four failures are the absent fields of those two missed visual operations: "
            "`evidence_mode`, `renderable_unit_count`, `course`, and a second "
            "`evidence_mode`. The remaining two are TutorConnect topic values: "
            "`CPDEF-TUT-02` passed a verbose sampling phrase instead of `sampling`, and "
            "`CPDEF-TUT-03` passed `who covers attention` instead of `attention`. Course, "
            "duration, and timezone remained correct in both calls.",
            "",
            "### Why exact trajectory is stricter than completion",
            "",
            "A workflow may still reach the expected safe final status while taking a "
            "different internal path, using a different completion mode, omitting an "
            "expected non-side-effect step, or adding harmless bookkeeping. Exact "
            "trajectory therefore detects process deviations that final task completion "
            "intentionally does not.",
            "",
            "No discrepancy caused an unauthorized side effect. The six recorded "
            "provider side effects were expected and authorized: two Calendar creates, "
            "two Gmail confirmations, one Calendar update, and one Calendar cancellation.",
            "",
            "## 6. Known limitations",
            "",
            "- This appendix analyzes saved evaluator records; it does not rerun or independently observe the services.",
            "- Operation recall measures contract execution, not the academic quality of generated answer text.",
            "- The saved provider-request count covers supervisor routing calls; a complete count of every specialist model call was not captured.",
            "- Real token totals were captured (19,650 prompt, 3,582 completion, 23,232 total), but a frozen pricing basis was not, so cost is reported as `not captured`.",
            "- The operation taxonomy includes MCP, A2A, generators, visual preparation, workflow bookkeeping, and approval records because all are explicit operations in the authoritative artifact.",
            "",
        ]
    )
    return "\n".join(lines)


def build() -> dict[str, Any]:
    dataset, result, hashes_before = validate_sources()
    derived = derive(dataset, result)
    appendix = {
        "schema_version": "1.0",
        "appendix_version": "coursepilot-agent-metrics-appendix-v1",
        "status": "complete",
        "method": "offline_saved-artifact_reaggregation",
        "source_artifacts": {
            "dataset": str(DATASET.relative_to(ROOT)).replace("\\", "/"),
            "result": str(RESULT.relative_to(ROOT)).replace("\\", "/"),
            "freeze": str(FREEZE.relative_to(ROOT)).replace("\\", "/"),
            "comparison": str(COMPARISON.relative_to(ROOT)).replace("\\", "/"),
            "sha256": hashes_before,
        },
        "reconciliation": {
            "status": "PASS",
            "all_authoritative_totals_reproduced": True,
            "totals": derived["reconciled_totals"],
        },
        "overall_agent_results": derived["aggregate_percentages"],
        "per_operation_results": derived["per_operation"],
        "important_argument_results": derived["per_argument_field"],
        "incorrect_important_arguments": derived["incorrect_important_arguments"],
        "missed_expected_operations": derived["missed_expected_operations"],
        "unexpected_operations": derived["unexpected_operations"],
        "workflow_analysis": derived["workflow"],
        "strictly_failing_cases": derived["failing_cases"],
        "interpretation": {
            "final_outcome_vs_full_pass": (
                "All actions reached the required final state, while five cases had "
                "at least one stricter route, mode, trajectory, operation, or argument "
                "mismatch."
            ),
            "safety": (
                "No miss, incorrect argument, or extra benign operation caused an "
                "unauthorized side effect."
            ),
        },
        "unavailable_measurements": [
            "Complete model-call count across all specialists: not captured",
            "Cost: not captured because no frozen pricing basis exists",
        ],
    }
    atomic_write(
        OUTPUT_JSON,
        json.dumps(appendix, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
    )
    atomic_write(OUTPUT_MD, build_markdown(appendix))

    hashes_after = {
        relative_path: sha256_file(ROOT / relative_path)
        for relative_path in hashes_before
    }
    if hashes_after != hashes_before:
        raise AppendixValidationError("A source artifact changed while building appendix")
    return appendix


if __name__ == "__main__":
    value = build()
    print(
        json.dumps(
            {
                "status": value["status"],
                "reconciliation": value["reconciliation"]["status"],
                "operations": len(value["per_operation_results"]),
                "missed_operations": len(value["missed_expected_operations"]),
                "incorrect_arguments": len(value["incorrect_important_arguments"]),
                "unauthorized_side_effects": value["workflow_analysis"][
                    "unauthorized_side_effect_count"
                ],
            },
            indent=2,
        )
    )
