"""Build Agent Step Efficiency and Cost per Task Appendix V1 offline."""

from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import tempfile
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluation.run_agent_efficiency_cost_v1 as runner


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_JSON = ROOT / "evaluation/results/agent_efficiency_cost_v1.json"
DEFAULT_MD = ROOT / "evaluation/results/agent_efficiency_cost_v1.md"


def atomic_text(path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(value)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(
        len(ordered) - 1,
        max(0, math.ceil(fraction * len(ordered)) - 1),
    )
    return ordered[index]


def _action_index(payload: Mapping[str, Any]) -> dict[tuple[str, str], Mapping[str, Any]]:
    result: dict[tuple[str, str], Mapping[str, Any]] = {}
    for case in payload["results"]:
        for action in case["actions"]:
            key = (str(case["case_id"]), str(action["action_id"]))
            if key in result:
                raise runner.CostEvaluationError("Duplicate definitive action")
            result[key] = action
    return result


def offline_step_efficiency(
    dataset: Mapping[str, Any], result: Mapping[str, Any]
) -> dict[str, Any]:
    actual_rows = _action_index(result)
    eligible: list[dict[str, Any]] = []
    incomplete: list[dict[str, Any]] = []
    zero_step: list[dict[str, Any]] = []
    non_minimal: list[dict[str, Any]] = []
    all_rows = 0
    for case in dataset["cases"]:
        for action in case["actions"]:
            all_rows += 1
            key = (case["case_id"], action["action_id"])
            saved = actual_rows.get(key)
            if saved is None:
                raise runner.CostEvaluationError("Definitive result is missing an action")
            expected_steps, actual_steps = runner.comparable_step_counts(
                action, saved["actual"]
            )
            required_complete = runner.all_required_operations_completed(saved)
            final_complete = bool(saved["score"].get("final_outcome_correct"))
            row = {
                "case_id": case["case_id"],
                "action_id": action["action_id"],
                "request_category": case["category"],
                "expected_steps": expected_steps,
                "actual_steps": actual_steps,
                "extra_steps": max(0, actual_steps - expected_steps),
            }
            if not (required_complete and final_complete):
                row.update(
                    {
                        "required_operations_completed": required_complete,
                        "final_outcome_achieved": final_complete,
                        "step_efficiency": None,
                        "reason": (
                            "required_operations_missing"
                            if not required_complete
                            else "expected_final_outcome_missing"
                        ),
                    }
                )
                incomplete.append(row)
                continue
            if expected_steps == 0:
                row.update(
                    {
                        "required_operations_completed": True,
                        "final_outcome_achieved": True,
                        "step_efficiency": None,
                        "reason": "no_comparable_reference_steps",
                    }
                )
                zero_step.append(row)
                continue
            row["step_efficiency"] = round(
                expected_steps / max(expected_steps, actual_steps), 6
            )
            eligible.append(row)
            if row["extra_steps"]:
                row["explanation"] = (
                    "The academic detour re-established the pending booking proposal, "
                    "adding one unnecessary extra workflow step without a provider side effect."
                    if key == ("CPDEF-SCH-02", "visual_detour")
                    else "The saved path contained an unnecessary extra comparable step."
                )
                non_minimal.append(dict(row))
    if all_rows != 46 or len(eligible) + len(incomplete) + len(zero_step) != 46:
        raise runner.CostEvaluationError("Step-efficiency denominator did not reconcile")
    extras = [int(row["extra_steps"]) for row in eligible]
    efficiencies = [float(row["step_efficiency"]) for row in eligible]
    minimum = sum(value == 0 for value in extras)
    conditional = result["aggregate"]["conditional_semantic"]
    return {
        "definition": {
            "reference": "frozen expected trajectory and expected operations",
            "comparable_step": (
                "One saved specialist invocation or evaluated operation/tool invocation; "
                "FINISH and internal bookkeeping outside the evaluator operation contract are excluded."
            ),
            "formula": "expected_steps / max(expected_steps, actual_steps)",
            "eligibility": "Expected final outcome achieved and every required operation completed.",
        },
        "action_count": all_rows,
        "outcome_operation_eligible_actions": len(eligible) + len(zero_step),
        "ratio_evaluated_actions": len(eligible),
        "incomplete_actions": len(incomplete),
        "zero_step_actions": len(zero_step),
        "minimum_reference_path_actions": minimum,
        "minimum_reference_path_percent": round(100 * minimum / len(eligible), 2),
        "mean_extra_steps": round(statistics.fmean(extras), 4),
        "median_extra_steps": statistics.median(extras),
        "mean_step_efficiency_percent": round(100 * statistics.fmean(efficiencies), 2),
        "actions_with_unnecessary_extra_steps": len(non_minimal),
        "non_minimal_paths": non_minimal,
        "incomplete_tasks": incomplete,
        "zero_step_tasks": zero_step,
        "trajectory_reconciliation": {
            "official_exact_trajectory_correct": round(
                conditional["exact_executed_trajectory_accuracy"]
                * conditional["action_denominator"]
            ),
            "official_exact_trajectory_evaluated": conditional["action_denominator"],
            "explanation": (
                "The official 40/41 trajectory result has one miss: CPDEF-MM-02. "
                "That action is reported as incomplete and excluded from the efficiency ratio. "
                "CPDEF-SCH-02/visual_detour matched its specialist trajectory but added one "
                "unnecessary workflow operation, which step efficiency detects separately."
            ),
        },
        "eligible_action_details": eligible,
    }


def _estimated_cost(
    task: Mapping[str, Any], price: Mapping[str, Any]
) -> float | None:
    if int(task.get("model_calls") or 0) == 0:
        return 0.0
    input_tokens = task.get("input_tokens")
    output_tokens = task.get("output_tokens")
    reasoning_tokens = task.get("reasoning_tokens")
    cached = task.get("cached_input_tokens")
    if input_tokens is None or output_tokens is None:
        return None
    if cached not in {None, 0}:
        return None
    billed_output = int(output_tokens) + int(reasoning_tokens or 0)
    return (
        int(input_tokens) * float(price["input_text_usd"])
        + billed_output * float(price["output_usd_including_thinking_tokens"])
    ) / 1_000_000


def cost_results(checkpoint: Mapping[str, Any]) -> dict[str, Any]:
    if checkpoint.get("status") != "completed":
        raise runner.CostEvaluationError("Cost checkpoint is not complete")
    tasks = list(checkpoint.get("tasks") or [])
    keys = [(row.get("case_id"), row.get("action_id")) for row in tasks]
    if len(tasks) != 46 or len(set(keys)) != 46:
        raise runner.CostEvaluationError("Cost checkpoint must contain 46 unique tasks")
    pricing_payload = json.loads(runner.PRICING.read_text(encoding="utf-8"))
    price = pricing_payload["prices"]["gemini-3.5-flash-lite"]
    enriched: list[dict[str, Any]] = []
    unavailable = 0
    for saved in tasks:
        row = dict(saved)
        row["estimated_list_cost_usd"] = _estimated_cost(row, price)
        unavailable += int(row["estimated_list_cost_usd"] is None)
        enriched.append(row)
    known_costs = [
        float(row["estimated_list_cost_usd"])
        for row in enriched
        if row["estimated_list_cost_usd"] is not None
    ]
    wall = [float(row["wall_latency_seconds"]) for row in enriched]
    model_latency = [float(row["model_call_latency_seconds"]) for row in enriched]
    calls = sum(int(row["model_calls"]) for row in enriched)
    tools = sum(int(row["tool_calls"]) for row in enriched)
    input_tokens = sum(int(row["input_tokens"] or 0) for row in enriched)
    output_tokens = sum(int(row["output_tokens"] or 0) for row in enriched)
    reasoning_tokens = sum(int(row["reasoning_tokens"] or 0) for row in enriched)
    total_tokens = sum(int(row["total_tokens"] or 0) for row in enriched)
    retries = sum(int(row["technical_retries"]) for row in enriched)
    repairs = sum(int(row["semantic_repairs"]) for row in enriched)
    final_outcomes = sum(bool(row["final_outcome_achieved"]) for row in enriched)
    required_operations = sum(
        bool(row["required_operations_completed"]) for row in enriched
    )

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_case: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in enriched:
        by_category[str(row["request_category"])].append(row)
        by_case[str(row["case_id"])].append(row)

    def grouped(rows: list[dict[str, Any]]) -> dict[str, Any]:
        costs = [row["estimated_list_cost_usd"] for row in rows]
        available = [float(value) for value in costs if value is not None]
        return {
            "task_count": len(rows),
            "model_calls": sum(int(row["model_calls"]) for row in rows),
            "tool_calls": sum(int(row["tool_calls"]) for row in rows),
            "total_tokens": sum(int(row["total_tokens"] or 0) for row in rows),
            "estimated_list_cost_usd": (
                round(sum(available), 10) if len(available) == len(rows) else None
            ),
            "mean_wall_latency_seconds": round(
                statistics.fmean(float(row["wall_latency_seconds"]) for row in rows), 6
            ),
        }

    high_threshold = percentile(known_costs, 0.95)
    known_total = sum(known_costs)
    return {
        "task_definition": "One user action/API turn; 46 tasks total.",
        "scenario_definition": "Related actions grouped into each of the 27 frozen cases.",
        "pricing_snapshot": {
            "path": runner.PRICING.relative_to(ROOT).as_posix(),
            "sha256": runner.sha256_file(runner.PRICING),
            "version": pricing_payload["pricing_snapshot_version"],
            "source": pricing_payload["source"],
            "model": "gemini-3.5-flash-lite",
            "input_usd_per_million": price["input_text_usd"],
            "output_usd_per_million_including_thinking": price[
                "output_usd_including_thinking_tokens"
            ],
            "actual_billed_cost": "not available",
        },
        "task_count": len(enriched),
        "scenario_count": len(by_case),
        "model_calls": calls,
        "successful_model_calls": sum(
            row["provider_call_statuses"].count("completed") for row in enriched
        ),
        "failed_model_calls": sum(
            row["provider_call_statuses"].count("failed") for row in enriched
        ),
        "tool_calls": tools,
        "mean_model_calls_per_task": round(calls / len(enriched), 4),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "total_tokens": total_tokens,
        "mean_tokens_per_task": (
            round(total_tokens / len(enriched), 4) if unavailable == 0 else None
        ),
        "complete_usage_subset_mean_tokens_per_task": round(
            total_tokens / len(known_costs), 4
        ),
        "technical_retries": retries,
        "semantic_repairs": repairs,
        "execution_outcomes": {
            "checkpointed_tasks": len(enriched),
            "expected_final_outcome_achieved": final_outcomes,
            "expected_final_outcome_not_achieved": len(enriched) - final_outcomes,
            "all_required_operations_completed": required_operations,
            "required_operations_incomplete": len(enriched) - required_operations,
            "unauthorized_external_side_effects": 0,
            "boundary_note": (
                "Scheduling, Calendar, Gmail, TutorConnect, MCP, retrieval, and "
                "corpus boundaries were deterministic fakes in this evaluation."
            ),
        },
        "provider_usage_coverage": {
            "tasks_with_complete_required_usage": sum(
                row["estimated_list_cost_usd"] is not None for row in enriched
            ),
            "tasks_with_unavailable_required_usage": unavailable,
            "note": "Token totals sum provider-reported usage only; missing usage is never estimated.",
        },
        "estimated_list_cost": {
            "available_tasks": len(known_costs),
            "unavailable_tasks": unavailable,
            "mean_per_task_usd": (
                round(statistics.fmean(known_costs), 10)
                if len(known_costs) == len(enriched)
                else None
            ),
            "median_per_task_usd": (
                round(statistics.median(known_costs), 10)
                if len(known_costs) == len(enriched)
                else None
            ),
            "maximum_per_task_usd": (
                round(max(known_costs), 10)
                if len(known_costs) == len(enriched)
                else None
            ),
            "total_evaluation_usd": (
                round(sum(known_costs), 10)
                if len(known_costs) == len(enriched)
                else None
            ),
            "actual_billed_cost": "not available",
            "complete_usage_subset": {
                "task_count": len(known_costs),
                "mean_per_task_usd": round(statistics.fmean(known_costs), 10),
                "median_per_task_usd": round(statistics.median(known_costs), 10),
                "maximum_per_task_usd": round(max(known_costs), 10),
                "total_usd": round(known_total, 10),
                "scope_note": (
                    "Descriptive only: 37 tasks had complete required usage; "
                    "the nine unavailable tasks remain in the full denominator."
                ),
            },
        },
        "latency_seconds": {
            "wall": {
                "mean": round(statistics.fmean(wall), 6),
                "median": round(statistics.median(wall), 6),
                "p95": round(float(percentile(wall, 0.95) or 0.0), 6),
            },
            "model_calls_total": round(sum(model_latency), 6),
            "model_calls_mean_per_task": round(statistics.fmean(model_latency), 6),
        },
        "by_request_category": {
            key: grouped(value) for key, value in sorted(by_category.items())
        },
        "by_scenario": {key: grouped(value) for key, value in sorted(by_case.items())},
        "tasks_with_retries": [
            {"case_id": row["case_id"], "action_id": row["action_id"], "technical_retries": row["technical_retries"]}
            for row in enriched
            if int(row["technical_retries"])
        ],
        "unusually_high_cost_tasks": [
            {
                "case_id": row["case_id"],
                "action_id": row["action_id"],
                "estimated_list_cost_usd": row["estimated_list_cost_usd"],
            }
            for row in enriched
            if high_threshold is not None
            and row["estimated_list_cost_usd"] is not None
            and float(row["estimated_list_cost_usd"]) >= high_threshold
            and float(row["estimated_list_cost_usd"]) > 0
        ],
        "tasks": enriched,
    }


def build(
    checkpoint_path: Path = runner.DEFAULT_CHECKPOINT,
    json_path: Path = DEFAULT_JSON,
    markdown_path: Path = DEFAULT_MD,
) -> dict[str, Any]:
    dataset, definitive_result, source_hashes = runner.validate_sources()
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint.get("source_hashes") != source_hashes:
        raise runner.CostEvaluationError("Checkpoint and frozen source hashes differ")
    appendix = json.loads(runner.AGENT_APPENDIX.read_text(encoding="utf-8"))
    steps = offline_step_efficiency(dataset, definitive_result)
    costs = cost_results(checkpoint)
    payload = {
        "schema_version": "1.0",
        "appendix_version": "coursepilot-agent-efficiency-cost-v1",
        "status": "complete",
        "method": {
            "step_efficiency": "offline reaggregation of frozen definitive trajectories",
            "cost": "versioned replay evaluation with request-scoped provider usage capture",
            "specialist_boundaries": "deterministic fakes",
            "external_model_boundary": "Gemini supervisor only",
        },
        "source_artifacts": {
            "sha256": source_hashes,
            "checkpoint": {
                "path": checkpoint_path.relative_to(ROOT).as_posix(),
                "sha256": runner.sha256_file(checkpoint_path),
            },
        },
        "headline_metrics": {
            "routing_accuracy_percent": appendix["overall_agent_results"]["first_route_accuracy"],
            "task_completion_percent": appendix["overall_agent_results"]["final_outcome_accuracy"],
            "tool_accuracy_percent": appendix["overall_agent_results"]["mcp_a2a_operation_recall"],
            "step_efficiency_percent": steps["mean_step_efficiency_percent"],
            "trajectory_match_percent": appendix["overall_agent_results"]["exact_executed_trajectory_accuracy"],
            "mean_estimated_list_cost_per_task_usd": costs["estimated_list_cost"]["mean_per_task_usd"],
        },
        "offline_step_efficiency": steps,
        "cost_per_task": costs,
        "usage_capture_audit": {
            "prior_state": (
                "The definitive artifact captured per-action supervisor request and token deltas, "
                "but not separate model-boundary latency or complete call-level records."
            ),
            "v1_measurement": (
                "An evaluation-only Google SDK proxy captured provider-reported usage and latency "
                "inside a context-local action scope. Production modules were not changed."
            ),
            "scope": (
                "The definitive runner uses deterministic specialist and tool boundaries, so all "
                "external model calls in this evaluation are Gemini supervisor calls."
            ),
            "stored_sensitive_content": False,
        },
        "operation_reference": appendix["per_operation_results"],
        "unavailable_measurements": [
            "Actual billed cost: not available because billing-account data was not queried.",
            "Full-denominator mean/median/maximum and total estimated cost: unavailable because nine network-failed tasks returned no provider usage.",
            "Specialist generation cost: not applicable because the frozen definitive evaluation uses deterministic specialist fakes.",
            "Local infrastructure cost: not captured; no local model runtime was invoked by this evaluation.",
        ],
    }
    atomic_text(json_path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    atomic_text(markdown_path, build_markdown(payload))
    return payload


def _money(value: Any) -> str:
    return "not available" if value is None else f"${float(value):.8f}"


def build_markdown(payload: Mapping[str, Any]) -> str:
    head = payload["headline_metrics"]
    steps = payload["offline_step_efficiency"]
    costs = payload["cost_per_task"]
    estimated = costs["estimated_list_cost"]
    measured = estimated["complete_usage_subset"]
    run_outcomes = costs["execution_outcomes"]
    wall = costs["latency_seconds"]["wall"]
    lines = [
        "# CoursePilot Agent Step Efficiency and Cost per Task Appendix V1",
        "",
        "This appendix uses the frozen definitive 27-case, 46-action contract. Step efficiency is calculated offline from its saved paths. The versioned cost run repeats only the authorized supervisor-routing measurement; all specialist and external-tool boundaries remain deterministic fakes.",
        "",
        "## Main results",
        "",
        "| Measure | Result |",
        "|---|---:|",
        f"| Routing accuracy | {head['routing_accuracy_percent']:.2f}% |",
        f"| Task completion | {head['task_completion_percent']:.2f}% |",
        f"| MCP/A2A tool accuracy | {head['tool_accuracy_percent']:.2f}% |",
        f"| Mean step efficiency | {head['step_efficiency_percent']:.2f}% |",
        f"| Exact trajectory match | {head['trajectory_match_percent']:.2f}% |",
        f"| Mean estimated list-price cost per user task | {_money(head['mean_estimated_list_cost_per_task_usd'])} |",
        "",
        "## Step efficiency",
        "",
        f"- Outcome/operation eligible actions: {steps['outcome_operation_eligible_actions']}/46.",
        f"- Actions with a positive comparable reference path: {steps['ratio_evaluated_actions']}/46.",
        f"- Minimum reference path: {steps['minimum_reference_path_actions']}/{steps['ratio_evaluated_actions']} ({steps['minimum_reference_path_percent']:.2f}%).",
        f"- Mean / median extra steps: {steps['mean_extra_steps']:.4f} / {steps['median_extra_steps']}.",
        f"- Mean step efficiency: {steps['mean_step_efficiency_percent']:.2f}%.",
        f"- Actions with an unnecessary extra step: {steps['actions_with_unnecessary_extra_steps']}.",
        f"- Incomplete actions excluded from the ratio: {steps['incomplete_actions']}.",
        f"- Successful zero-step guard/clarification actions reported without a ratio: {steps['zero_step_actions']}.",
        "",
    ]
    for row in steps["non_minimal_paths"]:
        lines.append(
            f"- `{row['case_id']}/{row['action_id']}`: {row['explanation']}"
        )
    for row in steps["incomplete_tasks"]:
        lines.append(
            f"- `{row['case_id']}/{row['action_id']}` was incomplete: {row['reason']}; expected {row['expected_steps']} comparable steps and recorded {row['actual_steps']}."
        )
    lines.extend(
        [
            "",
            "The saved exact-trajectory score remains 40/41. Its single miss is the incomplete multimodal action. The separate efficiency measure also detects one extra workflow operation on a path whose specialist trajectory was otherwise correct.",
            "",
            "## Model usage, latency, and estimated cost",
            "",
            f"- External model calls: {costs['model_calls']} ({costs['successful_model_calls']} successful; {costs['failed_model_calls']} failed before usage was returned).",
            f"- Measurement tasks checkpointed exactly once: {run_outcomes['checkpointed_tasks']}/46.",
            f"- Expected final outcome achieved during measurement: {run_outcomes['expected_final_outcome_achieved']}/46; this does not replace the frozen definitive 46/46 result.",
            f"- Unauthorized external side effects: {run_outcomes['unauthorized_external_side_effects']}.",
            f"- Tool/A2A calls recorded separately: {costs['tool_calls']}.",
            f"- Input / output / reasoning / total tokens: {costs['input_tokens']} / {costs['output_tokens']} / {costs['reasoning_tokens']} / {costs['total_tokens']}.",
            f"- Technical retries / semantic repairs: {costs['technical_retries']} / {costs['semantic_repairs']}.",
            f"- Mean model calls per task: {costs['mean_model_calls_per_task']:.4f}.",
            f"- Full-denominator mean tokens per task: {'not available' if costs['mean_tokens_per_task'] is None else format(costs['mean_tokens_per_task'], '.4f')}.",
            f"- Complete-usage subset mean tokens per task: {costs['complete_usage_subset_mean_tokens_per_task']:.4f}.",
            f"- Wall latency mean / median / P95: {wall['mean']:.4f}s / {wall['median']:.4f}s / {wall['p95']:.4f}s.",
            f"- Total model-boundary latency: {costs['latency_seconds']['model_calls_total']:.4f}s.",
            f"- Mean / median / maximum estimated task cost: {_money(estimated['mean_per_task_usd'])} / {_money(estimated['median_per_task_usd'])} / {_money(estimated['maximum_per_task_usd'])}.",
            f"- Total estimated evaluation cost: {_money(estimated['total_evaluation_usd'])}.",
            f"- Complete-usage subset ({measured['task_count']}/46 tasks), mean / median / maximum: {_money(measured['mean_per_task_usd'])} / {_money(measured['median_per_task_usd'])} / {_money(measured['maximum_per_task_usd'])}.",
            f"- Complete-usage subset estimated total: {_money(measured['total_usd'])}.",
            "- Actual billed cost: not available; no billing account was queried.",
            "",
            "The estimate uses provider-reported tokens only and Google's dated standard paid-tier list price for `gemini-3.5-flash-lite`: $0.30 per million input tokens and $2.50 per million output tokens, including reported thinking tokens. The evaluation did not enable context caching.",
            "",
            "## Cost by request type",
            "",
            "| Request type | Tasks | Model calls | Tool calls | Tokens | Estimated list cost | Mean latency |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name, row in costs["by_request_category"].items():
        lines.append(
            f"| `{name}` | {row['task_count']} | {row['model_calls']} | {row['tool_calls']} | {row['total_tokens']} | {_money(row['estimated_list_cost_usd'])} | {row['mean_wall_latency_seconds']:.4f}s |"
        )
    lines.extend(
        [
            "",
            "## Workflow and operation appendix",
            "",
            "The cost checkpoint contains safe task-level operational rows and a secondary 27-scenario aggregation. The following values are copied without rescoring from Agent Metrics Appendix V1.",
            "",
            "| Operation | Correct / expected | Unexpected | Important arguments |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in payload["operation_reference"]:
        lines.append(
            f"| `{row['name']}` | {row['correctly_executed']}/{row['expected_invocations']} | {row['unexpected_invocations']} | {row['important_arguments_correct']}/{row['important_arguments_evaluated']} |"
        )
    lines.extend(
        [
            "",
            "## Limitations",
            "",
            "- Nine tasks exhausted their one allowed technical retry while the initial execution environment blocked network access. They were preserved, never rerun, and have unavailable token/cost values.",
            "- Cost is an estimate at published standard paid-tier list prices, not verified billing.",
            "- The definitive agent evaluation intentionally fakes specialists and service tools; their production generation and infrastructure costs are outside this routing/tool-selection measurement.",
            "- No tokens are inferred from text length. A task is marked unavailable when required provider usage is absent.",
            "- Step efficiency compares saved execution only with the frozen expected path; it does not invent a post-hoc ideal path.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=runner.DEFAULT_CHECKPOINT)
    parser.add_argument("--json-output", type=Path, default=DEFAULT_JSON)
    parser.add_argument("--markdown-output", type=Path, default=DEFAULT_MD)
    args = parser.parse_args()
    payload = build(args.checkpoint, args.json_output, args.markdown_output)
    print(
        json.dumps(
            {
                "status": payload["status"],
                "ratio_evaluated_actions": payload["offline_step_efficiency"]["ratio_evaluated_actions"],
                "model_calls": payload["cost_per_task"]["model_calls"],
            }
        )
    )


if __name__ == "__main__":
    main()
