"""Deterministic tests for the final generic Exam Generator V6 contract."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from app.exam_parts_contracts import AnswerKeyQuestionV2, GeneratedQuestionV2
from app.exam_parts_wire import GeneratedQuestionPartsBundle
from app.exam_similarity import PrivateQuestionInventory, compare_within_exam
from app.exam_validation import _answer_solution_agreement
from evaluation.calibrate_exam_generator_v6 import calibrate
from evaluation.exam_provider_comparison import ProviderResult, ProviderUsage
from evaluation.run_exam_generator_multicourse_v6 import (
    AtomicV6ProviderCheckpoint,
)


ROOT = Path(__file__).resolve().parents[1]


def test_generic_answer_agreement_supports_equivalence_and_defers_uncertainty() -> None:
    assert (
        _answer_solution_agreement(
            "$x=\\frac{1}{2}$", "The complete derivation gives $x=0.5$."
        )
        == "supported"
    )
    assert (
        _answer_solution_agreement(
            "$f=1\\text{ kHz}$", "The complete solution gives $f=1000\\text{ Hz}$."
        )
        == "supported"
    )
    assert (
        _answer_solution_agreement(
            "The requested behavior follows.",
            "The cited argument establishes an appropriate result.",
            allow_prose_equivalence=True,
        )
        == "uncertain"
    )
    assert _answer_solution_agreement("$x=4$", "The result is $x=5$.") == "contradicted"


def test_similarity_requires_operation_output_and_task_not_formula_only() -> None:
    assert 1 not in compare_within_exam(
        ["Derive $Y=XH$ for system one.", "Interpret $Y=XH$ for system two."],
        required_outputs=["one derivation", "one interpretation"],
    )
    assert 1 in compare_within_exam(
        [
            "Calculate the requested value for the first supplied case.",
            "Calculate the requested value for the second supplied case.",
        ],
        required_outputs=["one numeric value", "one numeric value"],
    )
    inventory = PrivateQuestionInventory(
        [("Derive $Y=XH$ for the supplied case.", "historical")]
    )
    assert inventory.compare(
        "Interpret the shared formula $Y=XH$ in another task."
    ).accepted


def test_no_topic_specific_exam_validation_or_prompt_rules_remain() -> None:
    paths = [
        ROOT / "app/exam_validation.py",
        ROOT / "app/exam_parts_validation.py",
        ROOT / "app/exam_similarity.py",
        ROOT / "app/exam_generation.py",
    ]
    source = "\n".join(path.read_text(encoding="utf-8").casefold() for path in paths)
    for forbidden in (
        "_request_components",
        "fourier_period_interval_missing",
        "transform_convention_missing",
        "never combine magnitude",
    ):
        assert forbidden not in source


def test_v6_offline_calibration_passes_without_external_calls(tmp_path: Path) -> None:
    result = calibrate(output_path=tmp_path / "calibration.json")
    assert result["passed"] is True
    assert result["external_calls"] == 0
    assert result["saved_normalized_fixture_count"] == 5


def test_provider_checkpoint_is_atomic_and_replays_without_a_request(
    tmp_path: Path,
) -> None:
    checkpoint = AtomicV6ProviderCheckpoint(tmp_path / "checkpoint.json")
    checkpoint.set_case_id("MCX-TEST")
    bundle = _saved_bundle()
    result = ProviderResult(
        bundle=bundle,
        latency_ms=12.5,
        usage=ProviderUsage(100, 25, 125),
        calls=1,
        technical_retries=0,
    )
    specification = SimpleNamespace(question_key=bundle.question.question_key)
    checkpoint.record_result(None, specification, "primary", result)
    replay = checkpoint.replay_result(None, specification, "primary")
    assert replay is not None
    assert replay.bundle == bundle
    assert replay.usage.total_tokens == 125
    assert not list(tmp_path.glob("*.tmp"))
    saved = json.loads((tmp_path / "checkpoint.json").read_text(encoding="utf-8"))
    event = next(iter(saved["events"].values()))
    assert "normalized_bundle" in event
    assert "prompt" not in event
    assert "evidence" not in event
    assert "api_key" not in event


def _saved_bundle() -> GeneratedQuestionPartsBundle:
    data = json.loads(
        (
            ROOT
            / "evaluation/results/exam_generator_v5_1_acceptance_generation.json"
        ).read_text(encoding="utf-8")
    )
    value = next(row["normalized_question"] for row in data["rows"] if row.get("normalized_question"))
    return GeneratedQuestionPartsBundle(
        question=GeneratedQuestionV2.model_validate(value["question"]),
        solution=AnswerKeyQuestionV2.model_validate(value["solution"]),
    )
