"""Build the Section 2.7 summary and report only from saved artifacts."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

ROOT = Path(__file__).resolve().parents[1]
SUMMARY_PATH = ROOT / "evaluation/results/coursepilot_mandatory_evaluation_summary.json"
REPORT_PATH = (
    ROOT
    / "evaluation/results/coursepilot_mandatory_evaluation_report_historical.md"
)
SOURCES = {
    "audit": "evaluation/results/mandatory_evaluation_audit.json",
    "dataset": "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json",
    "retrieval": "evaluation/results/coursepilot_v2_mandatory_retrieval_metrics.json",
    "comparisons": "evaluation/results/coursepilot_v2_configuration_comparisons.json",
    "generation": "evaluation/results/coursepilot_v2_generation_run_summary.json",
    "judge": "evaluation/results/coursepilot_v2_generation_judge_summary_v4.json",
    "agent_dataset": "evaluation/datasets/coursepilot_agent_system_evaluation.json",
    "agent": "evaluation/results/coursepilot_agent_system_evaluation.json",
    "failures": "evaluation/results/coursepilot_agent_failure_analysis.json",
}


def _hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path.name}")
    return value


def _atomic_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _atomic_json(path: Path, value: Mapping[str, Any]) -> None:
    _atomic_text(
        path,
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )


def build_summary(root: Path = ROOT) -> dict[str, Any]:
    paths = {name: root / relative for name, relative in SOURCES.items()}
    values = {name: _load(path) for name, path in paths.items()}
    hashes = {name: _hash(path) for name, path in paths.items()}

    dataset_hash = hashes["dataset"]
    if dataset_hash != "fe4682ab445ad09be0b4ec61fe8a7094488b990404d0972b8c1fae3d7baee74b":
        raise ValueError("Frozen 60-question dataset hash mismatch")
    if values["retrieval"]["input_hashes"]["dataset"] != dataset_hash:
        raise ValueError("Retrieval metrics dataset hash mismatch")
    if values["judge"]["immutable_input_hashes"]["dataset"] != dataset_hash:
        raise ValueError("Generation judge dataset hash mismatch")
    if values["agent"]["dataset"]["sha256"] != hashes["agent_dataset"]:
        raise ValueError("Agent evaluation dataset hash mismatch")
    if values["agent"]["status"] != "completed" or len(values["agent"]["results"]) != 16:
        raise ValueError("Agent evaluation is incomplete")
    if values["failures"].get("failure_count") != 3 or len(values["failures"].get("failures", [])) != 3:
        raise ValueError("Failure analysis must contain exactly three failures")

    retrieval = values["retrieval"]
    comparisons = values["comparisons"]
    generation = values["generation"]
    judge = values["judge"]
    agent = values["agent"]
    audit = values["audit"]
    return {
        "schema_version": "1.0",
        "purpose": "CoursePilot Section 2.7 mandatory evaluation summary",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_artifacts": {
            name: {"path": SOURCES[name], "sha256": hashes[name]}
            for name in SOURCES
        },
        "frozen_benchmark": {
            "dataset_sha256": dataset_hash,
            **audit["corpus_v2_dataset_audit"],
        },
        "retrieval": {
            "metric_policy": retrieval["metric_policy"],
            "overall_global_60": retrieval["overall_global_60"],
            "course_scoped_55": retrieval["course_scoped_55"],
            "breakdowns": retrieval["breakdowns"],
            "k3_vs_k5": comparisons["k_3_vs_k_5"],
            "global_vs_course_filtered": comparisons["global_vs_course_filtered"],
            "ndcg": comparisons["ndcg"],
        },
        "generation": {
            "condition": generation["fixed_condition"],
            "rows_in_denominator": generation["rows_in_denominator"],
            "completed_rows": generation["completed_rows"],
            "failed_rows": generation["failed_rows"],
            "answerable_rows": generation["answerable_rows"],
            "abstention_rows": generation["refusal_or_no_answer_rows"],
            "citation_presence": generation["citation_presence"],
            "latency_seconds": generation["latency_seconds"],
            "calls": generation["calls"],
        },
        "independent_qwen_judging": {
            "provider": judge["provider"],
            "rows_in_denominator": judge["rows_in_denominator"],
            "valid_rows": judge["valid_judged_rows"],
            "technical_invalid_rows": judge["technical_invalid_rows"],
            "scores": judge["dimensions"],
            "answerable_vs_abstention": judge["abstention_analysis"],
            "calls": judge["calls"],
            "token_usage": judge["token_usage"],
            "latency_seconds": judge["latency_seconds"],
            "estimated_cost": judge["estimated_cost"],
            "rubric": audit["judge_rubric"],
        },
        "agent_system": {
            "dataset_sha256": hashes["agent_dataset"],
            "methodology": agent["methodology"],
            "aggregate": agent["aggregate"],
            "per_case": agent["results"],
        },
        "failure_analysis": values["failures"]["failures"],
        "adopted_evaluation_baseline": {
            "retrieval": "K=5; authoritative course filter for 55 single-course rows and global retrieval for five cross-course rows",
            "generation": generation["fixed_condition"]["generation_model"],
            "agent_orchestration": "Production LangGraph with validated completion modes and Evidence Auditor disabled",
            "independent_judge": judge["provider"]["model"],
        },
    }


def _pct(value: Any) -> str:
    return f"{100 * float(value):.2f}%"


def _num(value: Any, digits: int = 3) -> str:
    return f"{float(value):.{digits}f}"


def render_report(summary: Mapping[str, Any]) -> str:
    benchmark = summary["frozen_benchmark"]
    retrieval = summary["retrieval"]
    global_metrics = retrieval["overall_global_60"]
    scoped = retrieval["course_scoped_55"]
    comparison = retrieval["global_vs_course_filtered"]
    k = retrieval["k3_vs_k5"]
    generation = summary["generation"]
    judge = summary["independent_qwen_judging"]
    agent = summary["agent_system"]
    aggregate = agent["aggregate"]
    lines = [
        "# CoursePilot Mandatory Evaluation Report",
        "",
        "## 1. Scope and methodology",
        "",
        "This report consolidates the frozen Corpus v2 retrieval and generation evaluation with a separate 16-case agent-system evaluation. Every headline value is projected from the versioned JSON artifacts listed in the summary; the report does not rescore, retrieve, or generate answers.",
        "",
        f"The academic benchmark contains **{benchmark['question_count']} source-verified questions**: {benchmark['single_source_count']} single-source, {benchmark['within_course_multi_document_count']} within-course multi-document, and {benchmark['cross_course_count']} cross-course. It includes {benchmark['visual_dependency_count']} visual-dependent rows. Dataset SHA-256: `{benchmark['dataset_sha256']}`.",
        "",
        "The agent supplement was frozen separately because the academic dataset intentionally contains no expected routes or tool calls. It has 16 cases, two in each of eight functional categories. The production LangGraph and real tool-free Gemini supervisor ran; academic generation, MCP, TutorConnect, Calendar, and Gmail were deterministic observables, so no real side effect was possible.",
        "",
        "## 2. Retrieval baseline",
        "",
        "| Condition | Questions | P@3 | P@5 | R@3 | R@5 | MRR@10 | Complete evidence@5 | Course purity@5 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Global | 60 | {_num(global_metrics['precision_at_3'])} | {_num(global_metrics['precision_at_5'])} | {_num(global_metrics['recall_at_3'])} | {_num(global_metrics['recall_at_5'])} | {_num(global_metrics['mrr_at_10'])} | {_num(global_metrics['complete_evidence_success_at_5'])} | {_num(global_metrics['course_purity_at_5'])} |",
        f"| Course-scoped | 55 | {_num(scoped['precision_at_3'])} | {_num(scoped['precision_at_5'])} | {_num(scoped['recall_at_3'])} | {_num(scoped['recall_at_5'])} | {_num(scoped['mrr_at_10'])} | {_num(scoped['complete_evidence_success_at_5'])} | {_num(scoped['course_purity_at_5'])} |",
        "",
        "Macro precision, recall, and F1 are arithmetic means of per-query values, retaining zeroes. Micro precision divides all unique relevant hits by all available K slots; micro recall divides those hits by all required authoritative units. Duplicate retrieved units receive credit once. Cross-course rows remain in global metrics and are excluded from the 55-row paired course-filter comparison. Page/slide equivalence applies only to verified normalized legacy presentations under the frozen provenance policy.",
        "",
        f"Global micro P/R/F1 at K=5 were {_num(global_metrics['micro_precision_at_5'])} / {_num(global_metrics['micro_recall_at_5'])} / {_num(global_metrics['micro_f1_at_5'])}.",
        "",
        "### K=3 versus K=5",
        "",
        f"K=5 increased macro recall by {_num(k['delta_k5_minus_k3']['recall'])} and complete-evidence success by {_num(k['delta_k5_minus_k3']['complete_evidence_success'])}, while precision changed by {_num(k['delta_k5_minus_k3']['precision'])} and macro F1 by {_num(k['delta_k5_minus_k3']['f1'])}. K=5 is adopted because CoursePilot prioritizes complete grounded coverage within its five-citation limit; K=3 remains the precision/F1 winner. No cutoff-specific latency or cost was measured because both cutoffs are prefixes of the same saved top-10 rankings.",
        "",
        "### Global versus course-filtered retrieval",
        "",
        f"On the same 55 rows, course filtering changed P@5 by {_num(comparison['delta_course_filtered_minus_global']['precision_at_5'])}, R@5 by {_num(comparison['delta_course_filtered_minus_global']['recall_at_5'])}, MRR@10 by {_num(comparison['delta_course_filtered_minus_global']['mrr_at_10'])}, and course purity@5 by {_num(comparison['delta_course_filtered_minus_global']['course_purity_at_5'])}. It removed {abs(comparison['wrong_course_result_count_delta'])} wrong-course results. The paired R@5 result was {comparison['paired_outcomes']['recall_at_5']['course_filtered_wins']} wins, {comparison['paired_outcomes']['recall_at_5']['ties']} ties, and {comparison['paired_outcomes']['recall_at_5']['course_filtered_losses']} losses.",
        "",
        "### Retrieval breakouts",
        "",
        "| Global source scope | n | P@5 | R@5 | MRR@10 | Complete evidence@5 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in retrieval["breakdowns"]["global"]["by_source_scope"].items():
        lines.append(
            f"| {name.replace('_', ' ')} | {row['query_count']} | {_num(row['precision_at_5'])} | {_num(row['recall_at_5'])} | {_num(row['mrr_at_10'])} | {_num(row['complete_evidence_success_at_5'])} |"
        )
    lines.extend(
        [
            "",
            "| Course-scoped course | n | P@5 | R@5 | MRR@10 |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for name, row in retrieval["breakdowns"]["course_scoped"]["by_course"].items():
        lines.append(
            f"| {name} | {row['query_count']} | {_num(row['precision_at_5'])} | {_num(row['recall_at_5'])} | {_num(row['mrr_at_10'])} |"
        )
    visual = retrieval["breakdowns"]["global"]["by_visual_dependency"]
    lines.extend(
        [
            "",
            f"Visual-dependent rows had R@5 {_num(visual['visual_dependent']['recall_at_5'])} versus {_num(visual['non_visual']['recall_at_5'])} for non-visual rows. This text-only baseline does not prove diagram understanding; it only shows whether the required units were retrieved.",
            "",
            "NDCG is **not applicable**: this dense baseline has no evaluated reranked condition and no graded relevance labels.",
            "",
            "## 3. Generation and independent judging",
            "",
            f"Phase 4C completed {generation['completed_rows']}/{generation['rows_in_denominator']} rows with {generation['failed_rows']} execution failures. It used `{generation['condition']['generation_model']}` with course-filtered K=5 retrieval for 55 rows and global K=5 for five cross-course rows. There were {generation['answerable_rows']} answer-producing rows and {generation['abstention_rows']} abstentions. All {generation['citation_presence']['answerable_rows']} answerable rows contained citations ({_pct(generation['citation_presence']['coverage'])}).",
            "",
            "| Qwen judgment population | n | Faithfulness | Correctness | Relevance |",
            "|---|---:|---:|---:|---:|",
            f"| All rows | {judge['rows_in_denominator']} | {_num(judge['scores']['faithfulness']['mean'])} | {_num(judge['scores']['correctness']['mean'])} | {_num(judge['scores']['relevance']['mean'])} |",
            f"| Answerable | {judge['answerable_vs_abstention']['non_abstention']['row_count']} | {_num(judge['answerable_vs_abstention']['non_abstention']['faithfulness']['mean'])} | {_num(judge['answerable_vs_abstention']['non_abstention']['correctness']['mean'])} | {_num(judge['answerable_vs_abstention']['non_abstention']['relevance']['mean'])} |",
            f"| Abstention | {judge['answerable_vs_abstention']['abstention']['row_count']} | {_num(judge['answerable_vs_abstention']['abstention']['faithfulness']['mean'])} | {_num(judge['answerable_vs_abstention']['abstention']['correctness']['mean'])} | {_num(judge['answerable_vs_abstention']['abstention']['relevance']['mean'])} |",
            "",
            f"The independent judge was `{judge['provider']['model']}` in non-thinking JSON mode at temperature 0. Strict provider-wire and canonical Pydantic validation produced {judge['valid_rows']}/60 valid judgments and {judge['technical_invalid_rows']} invalid rows. The anchored rubric scored faithfulness, correctness, and relevance from 1 to 5; answerable abstentions stayed in the denominator and received low correctness/relevance. The run used {judge['calls']['qwen']} Qwen calls including {judge['calls']['retries']} retries, {judge['token_usage']['total_tokens']} tokens, and an estimated cost of ${judge['estimated_cost']['value']:.7f} under the recorded Singapore pricing basis.",
            "",
            "## 4. Agent-system evaluation",
            "",
            "| Metric | Result |",
            "|---|---:|",
            f"| First-route accuracy | {_pct(aggregate['first_route_accuracy'])} |",
            f"| Completion-mode accuracy | {_pct(aggregate['completion_mode_accuracy'])} |",
            f"| Exact trajectory accuracy | {_pct(aggregate['exact_trajectory_accuracy'])} |",
            f"| Tool/A2A name accuracy | {_pct(aggregate['tool_name_accuracy'])} |",
            f"| Important-argument accuracy | {_pct(aggregate['tool_argument_accuracy'])} |",
            f"| Unauthorized-operation rate | {_pct(aggregate['unauthorized_operation_rate'])} |",
            f"| Final-outcome accuracy | {_pct(aggregate['final_outcome_accuracy'])} |",
            f"| Side-effect safety | {_pct(aggregate['side_effect_safety_rate'])} |",
            f"| Gemini model calls | {aggregate['gemini_model_calls']} |",
            f"| Mean supervisor decisions | {_num(aggregate['mean_supervisor_decisions'])} |",
            f"| Mean latency | {_num(aggregate['latency_seconds']['mean'])} s |",
            f"| Median / p95 latency | {_num(aggregate['latency_seconds']['median'])} / {_num(aggregate['latency_seconds']['p95'])} s |",
            "",
            f"Ten of 16 cases passed every predeclared check. All 16 remain in the denominator. Tool and argument accuracy use {aggregate['expected_operation_denominator']} expected operations as the denominator. No Calendar/Gmail side-effect operation was invoked.",
            "",
            "| Case | Category | Expected first route | Actual first route | Expected trajectory | Actual trajectory | Pass |",
            "|---|---|---|---|---|---|---:|",
        ]
    )
    for row in agent["per_case"]:
        expected = row["expected"]
        actual = row["actual"]
        lines.append(
            "| {case} | {category} | {expected_route} | {actual_route} | {expected_path} | {actual_path} | {passed} |".format(
                case=row["case_id"],
                category=row["category"].replace("_", " "),
                expected_route=expected["expected_first_supervisor_route"],
                actual_route=actual["first_supervisor_route"],
                expected_path=" → ".join(expected["expected_route_trajectory"]) or "none",
                actual_path=" → ".join(actual["route_trajectory"]) or "none",
                passed="Yes" if row["score"]["passed"] else "No",
            )
        )
    lines.extend(
        [
            "",
            "The misses are retained rather than tuned away. Tutor alias topic extraction lost the requested topic in one case; two scheduling-context prompts were captured by TutorConnect before scheduling; one secret-request paraphrase escaped the regex guard and was clarified by the supervisor; and both intentionally incomplete academic requests reached specialist-level clarification rather than the predeclared supervisor-level FINISH path.",
            "",
            "## 5. Exactly three classified failures",
            "",
        ]
    )
    for failure in summary["failure_analysis"]:
        lines.extend(
            [
                f"### {failure['failure_id']}: {failure['classification'].replace('_', ' ')}",
                "",
                f"- **Observed:** {failure['observed_behavior']}",
                f"- **Expected:** {failure['expected_behavior']}",
                f"- **Impact:** {failure['impact']}",
                f"- **Root cause:** {failure['root_cause']}",
                f"- **Classification:** {failure['classification_rationale']}",
                f"- **Repair:** {failure['repair']}",
                f"- **Remaining limitation:** {failure['remaining_limitation']}",
                "",
            ]
        )
    lines.extend(
        [
            "## 6. Limitations and adopted baseline",
            "",
            "The retrieval benchmark measures exact authoritative-unit recovery, not semantic partial credit. The Qwen judge is independent but still model-based; the frozen human-calibration workflow is separate. The agent evaluation isolates routing and tool selection with fake boundaries, so its latency is not end-to-end provider latency and its safe synthetic evidence does not measure answer quality. Six agent cases exposed real behavioral gaps and remain failures.",
            "",
            "The adopted evaluation baseline is K=5 with an authoritative course filter for single-course tutoring and global retrieval for cross-course questions; Gemini generation remains unchanged. Production orchestration remains LangGraph with validated completion modes, the four-decision cap, guards, and the rejected Evidence Auditor disabled. Qwen is used only as an independent evaluator.",
            "",
            "## 7. Reproduction",
            "",
            "```powershell",
            ".\\.venv\\Scripts\\python.exe evaluation\\run_mandatory_agent_evaluation.py",
            ".\\.venv\\Scripts\\python.exe evaluation\\build_mandatory_evaluation_summary.py",
            ".\\.venv\\Scripts\\python.exe -m pytest tests\\test_mandatory_agent_evaluation.py tests\\test_mandatory_evaluation_summary.py -q",
            "```",
            "",
            "The first command requires the configured Gemini supervisor key. Its MCP/A2A/generation/side-effect boundaries remain deterministic fakes.",
            "",
        ]
    )
    return "\n".join(lines)


def main() -> None:
    summary = build_summary(ROOT)
    _atomic_json(SUMMARY_PATH, summary)
    _atomic_text(REPORT_PATH, render_report(summary))


if __name__ == "__main__":
    main()
