"""Source-parity and security checks for the mandatory evaluation report."""

from __future__ import annotations

import json
from pathlib import Path

from evaluation.build_mandatory_evaluation_summary import (
    ROOT,
    build_summary,
    render_report,
)


def test_summary_headlines_equal_authoritative_source_artifacts() -> None:
    summary = build_summary(ROOT)
    retrieval = json.loads(
        (ROOT / "evaluation/results/coursepilot_v2_mandatory_retrieval_metrics.json").read_text(encoding="utf-8")
    )
    judge = json.loads(
        (ROOT / "evaluation/results/coursepilot_v2_generation_judge_summary_v4.json").read_text(encoding="utf-8")
    )
    agent = json.loads(
        (ROOT / "evaluation/results/coursepilot_agent_system_evaluation.json").read_text(encoding="utf-8")
    )
    assert summary["retrieval"]["overall_global_60"] == retrieval["overall_global_60"]
    assert summary["retrieval"]["course_scoped_55"] == retrieval["course_scoped_55"]
    assert summary["independent_qwen_judging"]["scores"] == judge["dimensions"]
    assert summary["agent_system"]["aggregate"] == agent["aggregate"]


def test_summary_has_exactly_three_evidence_backed_failure_classes() -> None:
    failures = build_summary(ROOT)["failure_analysis"]
    assert len(failures) == 3
    assert [item["classification"] for item in failures] == [
        "model_failure",
        "prompt_failure",
        "design_failure",
    ]
    assert all(item["evidence"] for item in failures)
    assert failures[2]["before_after"] is None


def test_report_headline_values_are_rendered_from_summary() -> None:
    summary = build_summary(ROOT)
    report = render_report(summary)
    global_metrics = summary["retrieval"]["overall_global_60"]
    agent = summary["agent_system"]["aggregate"]
    judge = summary["independent_qwen_judging"]
    assert f"{global_metrics['precision_at_3']:.3f}" in report
    assert f"{global_metrics['recall_at_5']:.3f}" in report
    assert f"{100 * agent['first_route_accuracy']:.2f}%" in report
    assert f"{judge['scores']['faithfulness']['mean']:.3f}" in report
    assert "NDCG is **not applicable**" in report


def test_public_artifacts_exclude_sensitive_and_internal_content() -> None:
    summary = build_summary(ROOT)
    report = render_report(summary)
    rendered = json.dumps(summary, ensure_ascii=False) + report
    windows_personal_root = "C:" + "\\" + "Users" + "\\"
    forbidden = (
        "GEMINI_API_KEY=",
        "QWEN_API_KEY=",
        "Bearer ",
        "mongodb+srv://",
        "chain-of-thought",
        windows_personal_root,
    )
    assert not any(item.casefold() in rendered.casefold() for item in forbidden)
    assert "text_excerpt" not in rendered
    assert "labelled_evidence" not in rendered


def test_agent_result_contains_no_prompts_raw_evidence_or_credentials() -> None:
    path = Path("evaluation/results/coursepilot_agent_system_evaluation.json")
    text = path.read_text(encoding="utf-8")
    windows_personal_root = "C:" + "\\" + "Users" + "\\"
    for forbidden in (
        '"api_key":',
        '"authorization":',
        '"raw_evidence":',
        '"provider_id":',
        windows_personal_root,
    ):
        assert forbidden.casefold() not in text.casefold()
