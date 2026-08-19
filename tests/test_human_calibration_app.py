from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from pydantic import ValidationError
from streamlit.testing.v1 import AppTest

from evaluation.human_calibration_app import (
    DEFAULT_SAMPLE_PATH,
    EXPECTED_ROWS,
    EXPECTED_SAMPLE_SHA256,
    HumanCalibrationError,
    HumanCalibrationLabel,
    evidence_display,
    finalize_labels,
    load_finalization,
    load_frozen_sample,
    load_labels,
    save_label_atomic,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "evaluation/human_calibration_app.py"
FROZEN_HASHES = {
    ROOT / "evaluation/results/coursepilot_v2_generation_outputs.jsonl":
        "87b610d7fff2c17b3753a5929ebfba79dcd9d58fcabf9deb3ccc1c659d687802",
    ROOT / "evaluation/results/coursepilot_v2_generation_judgments_v4.jsonl":
        "1aa77395ef8e166f26843b86173950cbb220eed8dc3a22c22b8ee5188377821d",
    ROOT / "evaluation/results/coursepilot_v2_generation_judge_summary_v4.json":
        "32d2b9b7e48c0fd81f7d0f30a559e2d8ae28af3f86de127b330e21ebe8cb8928",
}


def _label(query_id: str, score: int = 4) -> HumanCalibrationLabel:
    return HumanCalibrationLabel(
        query_id=query_id,
        faithfulness=score,
        correctness=score,
        relevance=score,
        note="",
        updated_at=datetime(2026, 8, 10, tzinfo=UTC),
    )


def _sample_order() -> list[str]:
    return [row["query_id"] for row in load_frozen_sample()["rows"]]


def test_frozen_sample_has_exactly_30_unique_unscored_rows() -> None:
    sample = load_frozen_sample()
    assert sample["sample_count"] == EXPECTED_ROWS == 30
    assert sha256_file(DEFAULT_SAMPLE_PATH) == EXPECTED_SAMPLE_SHA256
    ids = [row["query_id"] for row in sample["rows"]]
    assert len(ids) == len(set(ids)) == 30
    assert all(
        row["human_labels"][dimension]["score"] is None
        for row in sample["rows"]
        for dimension in ("faithfulness", "correctness", "relevance")
    )


def test_blinded_app_does_not_reference_automated_judgment_artifacts() -> None:
    source = APP.read_text(encoding="utf-8").casefold()
    assert "qwen" not in source
    assert "generation_judgment" not in source
    assert "judge_summary" not in source


def test_evidence_display_contains_exact_text_and_citation_label() -> None:
    row = load_frozen_sample()["rows"][0]
    context = row["contexts"][0]
    display = evidence_display(context)
    assert display["text"] == context["text"]
    assert str(context["filename"]) in display["label"]
    assert str(context["citation_unit"]) in display["label"]
    assert str(context["unit_number"] or context["page_number"]) in display["label"]


@pytest.mark.parametrize("score", [0, 6])
def test_score_outside_one_to_five_is_rejected(score: int) -> None:
    with pytest.raises(ValidationError):
        _label("Q1", score)


def test_atomic_save_resume_and_edit(tmp_path: Path) -> None:
    labels_path = tmp_path / "labels.jsonl"
    finalization_path = tmp_path / "final.json"
    order = _sample_order()
    save_label_atomic(
        labels_path,
        _label(order[0], 3),
        sample_order=order,
        finalization_path=finalization_path,
    )
    loaded = load_labels(labels_path, allowed_query_ids=set(order))
    assert loaded[order[0]].correctness == 3
    assert not labels_path.with_name(f".{labels_path.name}.tmp").exists()

    save_label_atomic(
        labels_path,
        _label(order[0], 5),
        sample_order=order,
        finalization_path=finalization_path,
    )
    resumed = load_labels(labels_path, allowed_query_ids=set(order))
    assert len(resumed) == 1
    assert resumed[order[0]].correctness == 5


def test_duplicate_query_ids_are_rejected(tmp_path: Path) -> None:
    path = tmp_path / "labels.jsonl"
    order = _sample_order()
    line = _label(order[0]).model_dump_json()
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(HumanCalibrationError, match="duplicate"):
        load_labels(path, allowed_query_ids=set(order))


def test_incomplete_labels_cannot_be_finalized(tmp_path: Path) -> None:
    labels = tmp_path / "labels.jsonl"
    finalization = tmp_path / "final.json"
    order = _sample_order()
    save_label_atomic(
        labels,
        _label(order[0]),
        sample_order=order,
        finalization_path=finalization,
    )
    with pytest.raises(HumanCalibrationError, match="All 30"):
        finalize_labels(
            sample_path=DEFAULT_SAMPLE_PATH,
            labels_path=labels,
            finalization_path=finalization,
            sample_order=order,
            confirmed=True,
        )
    assert not finalization.exists()


def test_finalization_is_hash_bound_and_makes_labels_read_only(tmp_path: Path) -> None:
    labels = tmp_path / "labels.jsonl"
    finalization = tmp_path / "final.json"
    order = _sample_order()
    for query_id in order:
        save_label_atomic(
            labels,
            _label(query_id),
            sample_order=order,
            finalization_path=finalization,
        )
    artifact = finalize_labels(
        sample_path=DEFAULT_SAMPLE_PATH,
        labels_path=labels,
        finalization_path=finalization,
        sample_order=order,
        confirmed=True,
    )
    assert artifact["row_count"] == 30
    assert artifact["label_file_sha256"] == sha256_file(labels)
    assert artifact["frozen_sample_sha256"] == EXPECTED_SAMPLE_SHA256
    assert load_finalization(
        finalization,
        sample_path=DEFAULT_SAMPLE_PATH,
        labels_path=labels,
    ) == artifact
    with pytest.raises(HumanCalibrationError, match="read-only"):
        save_label_atomic(
            labels,
            _label(order[0], 5),
            sample_order=order,
            finalization_path=finalization,
        )


def test_streamlit_renders_blinded_row_fields_and_empty_selectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    labels = tmp_path / "labels.jsonl"
    finalization = tmp_path / "final.json"
    monkeypatch.setenv("COURSEPILOT_HUMAN_SAMPLE_PATH", str(DEFAULT_SAMPLE_PATH))
    monkeypatch.setenv("COURSEPILOT_HUMAN_LABELS_PATH", str(labels))
    monkeypatch.setenv("COURSEPILOT_HUMAN_FINALIZATION_PATH", str(finalization))
    app = AppTest.from_file(str(APP), default_timeout=10).run()
    assert not app.exception
    row = load_frozen_sample()["rows"][0]
    rendered = "\n".join(
        str(element.value)
        for collection in (app.markdown, app.text, app.caption, app.info)
        for element in collection
    )
    assert row["query_id"] in rendered
    assert row["question"] in rendered
    assert row["generated_answer"] in rendered
    assert row["reference_answer"] in rendered
    assert row["fact_checklist"][0] in rendered
    assert len(app.expander) == len(row["contexts"])
    assert len(app.selectbox) == 3
    assert all(selector.value is None for selector in app.selectbox)


def test_frozen_phase4c_and_v4_artifacts_remain_unchanged() -> None:
    for path, expected in FROZEN_HASHES.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected
