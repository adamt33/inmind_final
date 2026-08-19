"""Isolated, provenance-safe multimodal evaluation utilities.

This module never queries retrieval. It resolves images only from the exact
saved K=5 contexts captured by Phase 4C.
"""

from __future__ import annotations

import hashlib
import json
import re
import tempfile
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import fitz
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field


ROOT = Path(__file__).resolve().parents[1]
RUNTIME_ROOT = ROOT / "evaluation" / "runtime"
RENDER_DPI = 110
MAX_IMAGE_DIMENSION = 1600
RENDER_VERSION = "retrieved-unit-render-v1"


class MultimodalCandidateError(RuntimeError):
    """Sanitized candidate preparation failure."""


class EvidenceMode(str, Enum):
    TEXT_ONLY = "text_only"
    TEXT_AND_IMAGE = "text_and_image"


class EvidenceModeDecision(BaseModel):
    """Strict future-router contract with no benchmark-label inputs."""

    model_config = ConfigDict(extra="forbid", strict=True)

    mode: EvidenceMode
    reason_code: str = Field(min_length=1, max_length=80)
    visual_signal_count: int = Field(ge=0)
    renderable_retrieved_units: int = Field(ge=0, le=5)


VISUAL_QUERY_SIGNALS = frozenset(
    {
        "architecture",
        "chart",
        "circuit",
        "derive",
        "derivation",
        "diagram",
        "equation",
        "figure",
        "formula",
        "graph",
        "illustrate",
        "layout",
        "plot",
        "schema",
        "slide",
        "table",
        "waveform",
    }
)


def decide_evidence_mode(
    *,
    question: str,
    course: str | None,
    retrieved_metadata: Sequence[dict[str, Any]],
) -> EvidenceModeDecision:
    """Choose a candidate modality from safe runtime inputs only.

    ``course`` is accepted as context but deliberately does not force visual
    processing: a course name alone is not evidence that an image is needed.
    """

    del course
    tokens = set(re.findall(r"[a-z0-9]+", question.casefold()))
    signals = tokens & VISUAL_QUERY_SIGNALS
    renderable = sum(
        1
        for item in retrieved_metadata[:5]
        if str(item.get("file_type", "")).casefold() in {"pdf", "pptx"}
        and str(item.get("citation_unit", "")).casefold() in {"page", "slide"}
        and isinstance(item.get("unit_number", item.get("page_number")), int)
    )
    mode = (
        EvidenceMode.TEXT_AND_IMAGE
        if signals and renderable
        else EvidenceMode.TEXT_ONLY
    )
    return EvidenceModeDecision(
        mode=mode,
        reason_code=(
            "explicit_visual_or_mathematical_request_with_renderable_unit"
            if mode is EvidenceMode.TEXT_AND_IMAGE
            else "no_explicit_visual_signal"
        ),
        visual_signal_count=len(signals),
        renderable_retrieved_units=renderable,
    )


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def select_nonvisual_controls(
    questions: Sequence[dict[str, Any]], count: int = 26
) -> list[dict[str, Any]]:
    """Freeze a deterministic course-balanced non-visual control subset."""

    eligible = [item for item in questions if not item["visual_dependency"]]
    if len(eligible) < count:
        raise MultimodalCandidateError("Insufficient non-visual controls")
    groups: dict[str, list[dict[str, Any]]] = {}
    for item in eligible:
        key = " + ".join(item["expected_courses"])
        groups.setdefault(key, []).append(item)
    for values in groups.values():
        values.sort(key=lambda row: row["query_id"])
    selected: list[dict[str, Any]] = []
    while len(selected) < count:
        progressed = False
        for key in sorted(groups):
            if groups[key] and len(selected) < count:
                selected.append(groups[key].pop(0))
                progressed = True
        if not progressed:
            break
    return selected


@dataclass(frozen=True)
class RenderedUnit:
    image_bytes: bytes
    metadata: dict[str, Any]


def _normalized_png(source_path: Path) -> tuple[bytes, int, int]:
    with Image.open(source_path) as original:
        image = original.convert("RGB")
        if max(image.size) > MAX_IMAGE_DIMENSION:
            image.thumbnail(
                (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION),
                Image.Resampling.LANCZOS,
            )
        width, height = image.size
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            target = Path(handle.name)
        try:
            image.save(target, format="PNG", optimize=False, compress_level=6)
            return target.read_bytes(), width, height
        finally:
            target.unlink(missing_ok=True)


def _render_pdf_page(path: Path, page_number: int) -> tuple[bytes, int, int]:
    with fitz.open(path) as document:
        if not 1 <= page_number <= document.page_count:
            raise MultimodalCandidateError("retrieved_unit_out_of_range")
        page = document.load_page(page_number - 1)
        scale = RENDER_DPI / 72
        pixmap = page.get_pixmap(matrix=fitz.Matrix(scale, scale), alpha=False)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as handle:
            rendered = Path(handle.name)
        try:
            pixmap.save(rendered)
            return _normalized_png(rendered)
        finally:
            rendered.unlink(missing_ok=True)


def _render_pptx_slide(path: Path, slide_number: int) -> tuple[bytes, int, int]:
    if slide_number <= 0:
        raise MultimodalCandidateError("retrieved_unit_out_of_range")
    try:
        import pythoncom
        import win32com.client
    except ImportError as exc:
        raise MultimodalCandidateError("powerpoint_renderer_unavailable") from exc

    with tempfile.TemporaryDirectory(prefix="coursepilot-mm-slide-") as temp_dir:
        target = Path(temp_dir) / "slide.png"
        pythoncom.CoInitialize()
        application = None
        presentation = None
        try:
            application = win32com.client.DispatchEx("PowerPoint.Application")
            presentation = application.Presentations.Open(
                str(path.resolve()),
                ReadOnly=True,
                Untitled=False,
                WithWindow=False,
            )
            if slide_number > presentation.Slides.Count:
                raise MultimodalCandidateError("retrieved_unit_out_of_range")
            presentation.Slides.Item(slide_number).Export(
                str(target), "PNG", 1600, 900
            )
            return _normalized_png(target)
        except MultimodalCandidateError:
            raise
        except Exception as exc:
            raise MultimodalCandidateError("powerpoint_render_failed") from exc
        finally:
            if presentation is not None:
                presentation.Close()
            if application is not None:
                application.Quit()
            pythoncom.CoUninitialize()


def render_retrieved_unit(
    *,
    context: dict[str, Any],
    manifest_entry: dict[str, Any],
    cache_root: Path = RUNTIME_ROOT / "multimodal_renders",
) -> RenderedUnit:
    """Render one exact saved retrieved unit and return safe provenance."""

    if context.get("document_id") != manifest_entry.get("document_id"):
        raise MultimodalCandidateError("document_identity_mismatch")
    relative = Path(str(manifest_entry["canonical_ingestion_path"]))
    if relative.is_absolute() or ".." in relative.parts:
        raise MultimodalCandidateError("unsafe_canonical_path")
    source_path = ROOT / relative
    if not source_path.is_file():
        raise MultimodalCandidateError("canonical_file_missing")
    expected_hash = str(manifest_entry["canonical_sha256"])
    if sha256_file(source_path) != expected_hash:
        raise MultimodalCandidateError("canonical_hash_mismatch")

    file_type = str(context.get("file_type") or "").casefold()
    unit_number = context.get("unit_number", context.get("page_number"))
    if not isinstance(unit_number, int) or unit_number <= 0:
        raise MultimodalCandidateError("invalid_retrieved_unit")
    page_number = context.get("page_number")
    render_identity = {
        "version": RENDER_VERSION,
        "document_id": context["document_id"],
        "canonical_sha256": expected_hash,
        "file_type": file_type,
        "citation_unit": context.get("citation_unit"),
        "unit_number": unit_number,
        "page_number": page_number,
        "dpi": RENDER_DPI,
        "max_dimension": MAX_IMAGE_DIMENSION,
    }
    cache_key = canonical_sha256(render_identity)
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_path = cache_root / f"{cache_key}.png"

    if cache_path.exists():
        image_bytes = cache_path.read_bytes()
        with Image.open(cache_path) as image:
            width, height = image.size
    elif file_type == "pdf":
        authoritative_page = page_number if isinstance(page_number, int) else unit_number
        image_bytes, width, height = _render_pdf_page(source_path, authoritative_page)
        cache_path.write_bytes(image_bytes)
    elif file_type == "pptx":
        image_bytes, width, height = _render_pptx_slide(source_path, unit_number)
        cache_path.write_bytes(image_bytes)
    else:
        raise MultimodalCandidateError("unsupported_visual_format")

    image_hash = hashlib.sha256(image_bytes).hexdigest()
    metadata = {
        "source_id": context.get("source_id"),
        "rank": context.get("rank"),
        "document_id": context["document_id"],
        "filename": context.get("filename"),
        "file_type": file_type,
        "citation_unit": context.get("citation_unit"),
        "unit_number": unit_number,
        "page_number": page_number,
        "source_sha256": expected_hash,
        "rendered_image_sha256": image_hash,
        "width": width,
        "height": height,
        "mime_type": "image/png",
        "render_version": RENDER_VERSION,
        "cache_key": cache_key,
        "normalization_status": manifest_entry.get("normalization_status"),
        "original_filename": manifest_entry.get("filename"),
        "original_extension": manifest_entry.get("original_extension"),
    }
    return RenderedUnit(image_bytes=image_bytes, metadata=metadata)


Renderer = Callable[..., RenderedUnit]


def render_saved_top_five(
    *,
    contexts: Sequence[dict[str, Any]],
    manifest_by_id: dict[str, dict[str, Any]],
    renderer: Renderer = render_retrieved_unit,
    cache_root: Path = RUNTIME_ROOT / "multimodal_renders",
) -> list[RenderedUnit]:
    """Render only saved top-five contexts; expected labels are not accepted."""

    rendered: list[RenderedUnit] = []
    for context in contexts[:5]:
        document_id = str(context.get("document_id") or "")
        entry = manifest_by_id.get(document_id)
        if entry is None:
            raise MultimodalCandidateError("manifest_document_missing")
        rendered.append(
            renderer(context=context, manifest_entry=entry, cache_root=cache_root)
        )
    return rendered


def safe_visual_manifest_record(
    query_id: str, rendered: Iterable[RenderedUnit]
) -> dict[str, Any]:
    items = [unit.metadata for unit in rendered]
    return {
        "query_id": query_id,
        "selection_policy": "saved_phase4c_top5_only",
        "ground_truth_available_to_selector": False,
        "image_count": len(items),
        "images": items,
        "record_sha256": canonical_sha256(items),
    }
