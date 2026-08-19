"""Local blinded human-labeling UI for the frozen Phase 4D sample."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import streamlit as st
from pydantic import BaseModel, ConfigDict, Field, ValidationError


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SAMPLE_PATH = (
    ROOT / "evaluation/datasets/coursepilot_v2_human_calibration_sample.json"
)
DEFAULT_LABELS_PATH = (
    ROOT / "evaluation/results/coursepilot_v2_human_calibration_labels.jsonl"
)
DEFAULT_FINALIZATION_PATH = (
    ROOT / "evaluation/results/coursepilot_v2_human_calibration_finalization.json"
)
EXPECTED_SAMPLE_SHA256 = (
    "3ba4a8058b4b7ad1781b301713a1f3b734f7bb94ba6e24f1c4cd7d71c48a51a8"
)
EXPECTED_ROWS = 30


FAITHFULNESS_RUBRIC = {
    1: "major unsupported claims",
    2: "several unsupported claims",
    3: "mixed support",
    4: "almost entirely supported",
    5: "every substantive claim supported",
}
CORRECTNESS_RUBRIC = {
    1: "incorrect or answerable abstention",
    2: "mostly incorrect/major omissions",
    3: "partially correct",
    4: "mostly correct/minor omissions",
    5: "fully correct and complete",
}
RELEVANCE_RUBRIC = {
    1: "irrelevant",
    2: "major failure to answer",
    3: "partially addresses the question",
    4: "directly answers with minor issues",
    5: "fully direct and appropriately focused",
}


class HumanCalibrationLabel(BaseModel):
    """One strict, locally authored calibration label."""

    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: str = "1.0"
    query_id: str = Field(min_length=1, max_length=100)
    faithfulness: int = Field(ge=1, le=5)
    correctness: int = Field(ge=1, le=5)
    relevance: int = Field(ge=1, le=5)
    note: str = Field(default="", max_length=500)
    updated_at: datetime


class HumanCalibrationError(RuntimeError):
    """Safe local validation or persistence failure."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        temporary.write_text(content, encoding="utf-8", newline="\n")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def load_frozen_sample(
    path: Path = DEFAULT_SAMPLE_PATH,
    *,
    expected_sha256: str = EXPECTED_SAMPLE_SHA256,
) -> dict[str, Any]:
    if not path.is_file() or sha256_file(path) != expected_sha256:
        raise HumanCalibrationError("Frozen human sample is missing or changed")
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise HumanCalibrationError("Frozen human sample is malformed") from exc
    rows = value.get("rows") if isinstance(value, dict) else None
    if not isinstance(rows, list) or len(rows) != EXPECTED_ROWS:
        raise HumanCalibrationError("Frozen human sample must contain exactly 30 rows")
    ids = [str(row.get("query_id", "")) for row in rows if isinstance(row, dict)]
    if len(ids) != EXPECTED_ROWS or not all(ids) or len(ids) != len(set(ids)):
        raise HumanCalibrationError("Frozen sample has missing or duplicate query IDs")
    for row in rows:
        labels = row.get("human_labels", {})
        if any(
            labels.get(dimension, {}).get("score") is not None
            for dimension in ("faithfulness", "correctness", "relevance")
        ):
            raise HumanCalibrationError("Frozen sample unexpectedly contains a score")
    return value


def load_labels(
    path: Path,
    *,
    allowed_query_ids: set[str],
) -> dict[str, HumanCalibrationLabel]:
    if not path.exists():
        return {}
    result: dict[str, HumanCalibrationLabel] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
        for line in lines:
            if not line.strip():
                continue
            label = HumanCalibrationLabel.model_validate_json(line)
            if label.query_id not in allowed_query_ids:
                raise HumanCalibrationError("Label file contains an unknown query ID")
            if label.query_id in result:
                raise HumanCalibrationError("Label file contains a duplicate query ID")
            result[label.query_id] = label
    except HumanCalibrationError:
        raise
    except (OSError, UnicodeError, ValidationError) as exc:
        raise HumanCalibrationError("Human label file is malformed") from exc
    return result


def save_label_atomic(
    path: Path,
    label: HumanCalibrationLabel,
    *,
    sample_order: list[str],
    finalization_path: Path,
) -> None:
    if finalization_path.exists():
        raise HumanCalibrationError("Finalized labels are read-only")
    allowed = set(sample_order)
    if label.query_id not in allowed:
        raise HumanCalibrationError("Cannot label an unknown query ID")
    labels = load_labels(path, allowed_query_ids=allowed)
    labels[label.query_id] = label
    serialized = "".join(
        labels[query_id].model_dump_json() + "\n"
        for query_id in sample_order
        if query_id in labels
    )
    _atomic_write_text(path, serialized)


def finalize_labels(
    *,
    sample_path: Path,
    labels_path: Path,
    finalization_path: Path,
    sample_order: list[str],
    confirmed: bool,
) -> dict[str, Any]:
    if not confirmed:
        raise HumanCalibrationError("Finalization requires explicit confirmation")
    if finalization_path.exists():
        return load_finalization(
            finalization_path,
            sample_path=sample_path,
            labels_path=labels_path,
        )
    labels = load_labels(labels_path, allowed_query_ids=set(sample_order))
    if len(labels) != EXPECTED_ROWS or set(labels) != set(sample_order):
        raise HumanCalibrationError("All 30 rows must be labeled before finalization")
    artifact = {
        "schema_version": "1.0",
        "status": "finalized",
        "label_file_sha256": sha256_file(labels_path),
        "frozen_sample_sha256": sha256_file(sample_path),
        "row_count": len(labels),
        "completion_timestamp": datetime.now(UTC).isoformat(),
    }
    _atomic_write_text(
        finalization_path,
        json.dumps(artifact, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
    )
    return artifact


def load_finalization(
    path: Path,
    *,
    sample_path: Path,
    labels_path: Path,
) -> dict[str, Any]:
    try:
        artifact = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise HumanCalibrationError("Finalization artifact is malformed") from exc
    required = {
        "schema_version",
        "status",
        "label_file_sha256",
        "frozen_sample_sha256",
        "row_count",
        "completion_timestamp",
    }
    if not isinstance(artifact, dict) or set(artifact) != required:
        raise HumanCalibrationError("Finalization artifact has an invalid schema")
    if (
        artifact["status"] != "finalized"
        or artifact["row_count"] != EXPECTED_ROWS
        or not labels_path.is_file()
        or artifact["label_file_sha256"] != sha256_file(labels_path)
        or artifact["frozen_sample_sha256"] != sha256_file(sample_path)
    ):
        raise HumanCalibrationError("Finalized label provenance does not validate")
    return artifact


def citation_label(context: dict[str, Any]) -> str:
    source = str(context.get("source_id") or f"S{context.get('rank', '?')}")
    unit = str(context.get("citation_unit") or "unit")
    number = context.get("unit_number") or context.get("page_number") or "?"
    return f"{source} — {context.get('filename', 'unknown')} — {unit} {number}"


def evidence_display(context: dict[str, Any]) -> dict[str, str]:
    """Return the exact evidence text plus its safe authoritative label."""
    return {
        "label": citation_label(context),
        "course": str(context.get("course") or context.get("source_course") or ""),
        "text": str(context.get("text") or ""),
    }


def _rubric_markdown(title: str, rubric: dict[int, str]) -> str:
    return "\n".join([f"**{title}**", *(f"- {score} = {text}" for score, text in rubric.items())])


def _paths() -> tuple[Path, Path, Path]:
    return (
        Path(os.getenv("COURSEPILOT_HUMAN_SAMPLE_PATH", DEFAULT_SAMPLE_PATH)),
        Path(os.getenv("COURSEPILOT_HUMAN_LABELS_PATH", DEFAULT_LABELS_PATH)),
        Path(
            os.getenv(
                "COURSEPILOT_HUMAN_FINALIZATION_PATH",
                DEFAULT_FINALIZATION_PATH,
            )
        ),
    )


def main() -> None:
    st.set_page_config(page_title="CoursePilot Human Calibration", layout="wide")
    st.title("CoursePilot Phase 4D — Human Calibration")
    st.caption("Blinded local labeling. No automated judge scores are shown.")
    sample_path, labels_path, finalization_path = _paths()
    try:
        sample = load_frozen_sample(sample_path)
        rows = sample["rows"]
        order = [row["query_id"] for row in rows]
        labels = load_labels(labels_path, allowed_query_ids=set(order))
        finalized = finalization_path.exists()
        if finalized:
            load_finalization(
                finalization_path,
                sample_path=sample_path,
                labels_path=labels_path,
            )
    except HumanCalibrationError as exc:
        st.error(str(exc))
        st.stop()

    if "human_calibration_index" not in st.session_state:
        st.session_state.human_calibration_index = 0
    index = min(max(int(st.session_state.human_calibration_index), 0), len(rows) - 1)
    st.session_state.human_calibration_index = index
    row = rows[index]
    existing = labels.get(row["query_id"])

    st.progress(len(labels) / EXPECTED_ROWS)
    st.subheader(f"Progress: {len(labels)}/{EXPECTED_ROWS}")
    st.write(f"**Query ID:** {row['query_id']}")
    courses = ", ".join(row["strata"]["expected_courses"])
    st.write(f"**Course:** {courses}  |  **Difficulty:** {row['strata']['difficulty']}")
    st.markdown("### User question")
    st.write(row["question"])
    st.markdown("### CoursePilot answer")
    st.write(row["generated_answer"])
    st.markdown("### Reference answer")
    st.write(row["reference_answer"])
    st.markdown("### Reference factual checklist")
    for fact in row["fact_checklist"]:
        st.markdown(f"- {fact}")
    st.write(
        "**CoursePilot abstained:** "
        + ("Yes" if row["strata"]["abstention"] else "No")
    )
    st.markdown("### Exact retrieved evidence")
    for context in row["contexts"]:
        evidence = evidence_display(context)
        with st.expander(evidence["label"]):
            st.caption(f"Course: {evidence['course']}")
            st.text(evidence["text"])

    st.markdown("### Anchored rubrics")
    rubric_columns = st.columns(3)
    rubric_columns[0].markdown(_rubric_markdown("Faithfulness", FAITHFULNESS_RUBRIC))
    rubric_columns[1].markdown(_rubric_markdown("Correctness", CORRECTNESS_RUBRIC))
    rubric_columns[2].markdown(_rubric_markdown("Relevance", RELEVANCE_RUBRIC))
    st.info(
        "All benchmark questions are source-verified as answerable. A safe abstention "
        "may receive high faithfulness, but it must receive low correctness and relevance."
    )

    options: list[int | None] = [None, 1, 2, 3, 4, 5]
    selectors = st.columns(3)
    scores: dict[str, int | None] = {}
    for column, dimension in zip(
        selectors, ("faithfulness", "correctness", "relevance"), strict=True
    ):
        current = getattr(existing, dimension) if existing else None
        scores[dimension] = column.selectbox(
            dimension.title(),
            options,
            index=options.index(current),
            format_func=lambda value: "Select 1–5" if value is None else str(value),
            key=f"label_{row['query_id']}_{dimension}",
            disabled=finalized,
        )
    note = st.text_area(
        "Optional human note",
        value=existing.note if existing else "",
        max_chars=500,
        key=f"label_{row['query_id']}_note",
        disabled=finalized,
    )
    if finalized:
        st.success("Human labels are finalized and read-only.")
    elif st.button("Save label", type="primary", key=f"save_{row['query_id']}"):
        if any(score is None for score in scores.values()):
            st.error("Select all three required scores before saving.")
        else:
            label = HumanCalibrationLabel(
                query_id=row["query_id"],
                faithfulness=scores["faithfulness"],
                correctness=scores["correctness"],
                relevance=scores["relevance"],
                note=note,
                updated_at=datetime.now(UTC),
            )
            try:
                save_label_atomic(
                    labels_path,
                    label,
                    sample_order=order,
                    finalization_path=finalization_path,
                )
            except HumanCalibrationError as exc:
                st.error(str(exc))
            else:
                st.success("Label saved.")
                st.rerun()

    navigation = st.columns(2)
    if navigation[0].button("Previous", disabled=index == 0, key="previous_row"):
        st.session_state.human_calibration_index = index - 1
        st.rerun()
    if navigation[1].button("Next", disabled=index == len(rows) - 1, key="next_row"):
        st.session_state.human_calibration_index = index + 1
        st.rerun()

    st.divider()
    complete = len(labels) == EXPECTED_ROWS
    confirmation = st.checkbox(
        "I confirm these 30 human labels are complete.",
        disabled=finalized or not complete,
    )
    if st.button(
        "Finalize human labels",
        disabled=finalized or not complete or not confirmation,
        type="primary",
    ):
        try:
            finalize_labels(
                sample_path=sample_path,
                labels_path=labels_path,
                finalization_path=finalization_path,
                sample_order=order,
                confirmed=confirmation,
            )
        except HumanCalibrationError as exc:
            st.error(str(exc))
        else:
            st.rerun()


if __name__ == "__main__":
    main()
