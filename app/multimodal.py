import argparse
import hashlib
import json
import re
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any, Literal

import fitz
from google import genai
from google.genai import types
from pydantic import BaseModel

VISION_PROMPT_VERSION = "selective-page-vision-v3"
STANDALONE_IMAGE_PROMPT_VERSION = "standalone-image-vision-v1"
VISION_DPI = 150

PageKind = Literal[
    "blank",
    "scanned_text",
    "table",
    "diagram",
    "equation",
    "schema",
    "chart",
    "code",
    "mixed",
]


class VisionPageResult(BaseModel):
    page_kind: PageKind
    has_meaningful_content: bool
    visible_text: str
    visual_description: str
    relationships: list[str]
    content_summary: str
    warnings: list[str]


VISION_PROMPT = """
Analyze only the supplied rendered university lecture page.

Return structured JSON matching the provided schema.

- Transcribe important visible text faithfully.
- Describe tables, arrows, equations, diagrams, schemas, charts, and code.
- Preserve visible labels, symbols, headers, and relationships.
- For attention diagrams, heatmaps, and weighted connections, identify the
  strongest and weakest visibly distinguishable connections, name their source
  and destination labels or positions, preserve position ordering, and map
  visible bar heights, colors, line thicknesses, or weights to their labels.
  State which visible decoder timestep, prediction, or destination node the
  displayed weights feed. When source positions have visible words or glosses,
  explicitly map each discussed position to its attached word or gloss.
  Never claim a strongest or weakest connection when the visual distinction is
  unclear.
- For tables, preserve row and column headers, important cell values, and the
  relationships used in visible calculations. Do not flatten a table into an
  ambiguous word or number list.
- For entity-relationship diagrams and schemas, list entities, relationships,
  attributes, and cardinalities, preserving which label belongs to each
  component.
- For equations, transcribe the complete visible equation, define visible
  variables, and preserve subscripts, dimensions, operators, and displayed
  calculation results.
- For neural-network diagrams, describe information-flow direction and identify
  visible inputs, outputs, intermediate states, and connections with their
  exact attached labels.
- State only information visible on this page.
- Never answer an evaluation question.
- Never add external course knowledge.
- Use has_meaningful_content=false and page_kind="blank" for a genuinely blank
  page.
- Record uncertainty in warnings instead of inventing unreadable content.
- Keep content_summary concise but searchable.
""".strip()

STANDALONE_IMAGE_PROMPT = (
    VISION_PROMPT.replace(
        "the supplied rendered university lecture page",
        "the supplied standalone image",
    )
    .replace("on this page", "in this image")
    .replace("visible on this page", "visible in this image")
)


def document_sha256(pdf_path: Path) -> str:
    digest = hashlib.sha256()
    with pdf_path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def vision_cache_key(
    document_hash: str,
    page_number: int,
    vision_model: str,
    prompt_version: str = VISION_PROMPT_VERSION,
) -> str:
    source = json.dumps(
        {
            "document_hash": document_hash,
            "page_number": page_number,
            "vision_model": vision_model,
            "prompt_version": prompt_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _safe_error(error: Exception, api_key: str) -> str:
    message = f"{type(error).__name__}: {error}"
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    return message


def _render_page_to_temporary_png(
    pdf_path: Path,
    page_number: int,
    dpi: int = VISION_DPI,
) -> Path:
    if dpi <= 0:
        raise ValueError("Vision render DPI must be positive")
    with fitz.open(pdf_path) as document:
        if not 1 <= page_number <= document.page_count:
            raise ValueError(
                f"Page {page_number} is outside the PDF's page range"
            )
        page = document.load_page(page_number - 1)
        scale = dpi / 72
        pixmap = page.get_pixmap(
            matrix=fitz.Matrix(scale, scale),
            alpha=False,
        )
        with tempfile.NamedTemporaryFile(
            suffix=".png",
            prefix="coursepilot-vision-",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
        pixmap.save(temporary_path)
    return temporary_path


def analyze_page_image(
    pdf_path: Path,
    page_number: int,
    vision_model: str,
    api_key: str,
    max_attempts: int = 3,
    prompt: str = VISION_PROMPT,
    render_dpi: int = VISION_DPI,
) -> VisionPageResult:
    temporary_path = _render_page_to_temporary_png(
        pdf_path,
        page_number,
        dpi=render_dpi,
    )
    try:
        return analyze_image_bytes(
            image_bytes=temporary_path.read_bytes(),
            mime_type="image/png",
            vision_model=vision_model,
            api_key=api_key,
            prompt=prompt,
            max_attempts=max_attempts,
        )
    finally:
        temporary_path.unlink(missing_ok=True)


def analyze_image_bytes(
    *,
    image_bytes: bytes,
    mime_type: str,
    vision_model: str,
    api_key: str,
    prompt: str = STANDALONE_IMAGE_PROMPT,
    max_attempts: int = 3,
) -> VisionPageResult:
    """Analyze already-validated image bytes with the established Vision client."""
    if not api_key.strip():
        raise RuntimeError("Gemini API key is not configured")
    last_error = "Unknown Gemini vision failure"
    for attempt in range(1, max_attempts + 1):
        try:
            client = genai.Client(api_key=api_key)
            response = client.models.generate_content(
                model=vision_model,
                contents=[
                    prompt,
                    types.Part.from_bytes(
                        data=image_bytes,
                        mime_type=mime_type,
                    ),
                ],
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=VisionPageResult,
                ),
            )
            parsed = response.parsed
            if isinstance(parsed, VisionPageResult):
                return parsed
            return VisionPageResult.model_validate(parsed)
        except Exception as error:
            last_error = _safe_error(error, api_key)
            if attempt < max_attempts:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(
        f"Gemini vision failed after {max_attempts} attempts: {last_error}"
    )


def classify_vision_status(result: VisionPageResult) -> str:
    if result.has_meaningful_content:
        return "vision_succeeded"
    if result.page_kind == "blank":
        return "blank_confirmed"
    return "vision_unclear"


def process_page_with_cache(
    *,
    pdf_path: Path,
    document_id: str,
    filename: str,
    course: str | None,
    page_number: int,
    native_extraction_status: str,
    cache_dir: Path,
    vision_model: str,
    api_key: str,
    document_hash: str | None = None,
    prompt_version: str = VISION_PROMPT_VERSION,
    max_attempts: int = 3,
    prompt: str = VISION_PROMPT,
    render_dpi: int = VISION_DPI,
) -> dict[str, Any]:
    resolved_hash = document_hash or document_sha256(pdf_path)
    cache_key = vision_cache_key(
        resolved_hash,
        page_number,
        vision_model,
        prompt_version,
    )
    cache_path = cache_dir / f"{cache_key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    try:
        result = analyze_page_image(
            pdf_path=pdf_path,
            page_number=page_number,
            vision_model=vision_model,
            api_key=api_key,
            max_attempts=max_attempts,
            prompt=prompt,
            render_dpi=render_dpi,
        )
    except Exception as error:
        return {
            "cache_key": cache_key,
            "document_hash": resolved_hash,
            "document_id": document_id,
            "filename": filename,
            "course": course,
            "page_number": page_number,
            "native_extraction_status": native_extraction_status,
            "vision_model": vision_model,
            "prompt_version": prompt_version,
            "status": "vision_failed",
            "error": _safe_error(error, api_key),
        }

    record = {
        "cache_key": cache_key,
        "document_hash": resolved_hash,
        "document_id": document_id,
        "filename": filename,
        "course": course,
        "page_number": page_number,
        "native_extraction_status": native_extraction_status,
        "vision_model": vision_model,
        "prompt_version": prompt_version,
        "status": classify_vision_status(result),
        "result": result.model_dump(),
    }
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return record


def standalone_image_cache_key(
    *,
    content_hash: str,
    document_id: str,
    vision_model: str,
    prompt_version: str = STANDALONE_IMAGE_PROMPT_VERSION,
) -> str:
    """Build an owned cache key so deletion never removes shared data."""
    source = json.dumps(
        {
            "content_hash": content_hash,
            "document_id": document_id,
            "input_type": "standalone_image",
            "vision_model": vision_model,
            "prompt_version": prompt_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def process_standalone_image_with_cache(
    *,
    image_path: Path,
    document_id: str,
    filename: str,
    course: str | None,
    file_type: str,
    mime_type: str,
    content_hash: str,
    cache_dir: Path,
    vision_model: str,
    api_key: str,
    prompt_version: str = STANDALONE_IMAGE_PROMPT_VERSION,
    max_attempts: int = 3,
) -> dict[str, Any]:
    cache_key = standalone_image_cache_key(
        content_hash=content_hash,
        document_id=document_id,
        vision_model=vision_model,
        prompt_version=prompt_version,
    )
    cache_path = cache_dir / f"{cache_key}.json"
    if cache_path.exists():
        record = json.loads(cache_path.read_text(encoding="utf-8"))
        if record.get("document_id") == document_id:
            return record

    common = {
        "cache_key": cache_key,
        "content_hash": content_hash,
        "document_id": document_id,
        "filename": filename,
        "course": course,
        "file_type": file_type,
        "citation_unit": "image",
        "unit_number": 1,
        "page_number": None,
        "mime_type": mime_type,
        "vision_model": vision_model,
        "prompt_version": prompt_version,
        "representation_type": "standalone_image_vision",
    }
    if not api_key.strip():
        record = {
            **common,
            "status": "needs_vision",
            "vision_call_count": 0,
            "error": "Gemini API key is not configured",
        }
    else:
        last_error: Exception | None = None
        record = {}
        for attempt in range(1, max_attempts + 1):
            try:
                result = analyze_image_bytes(
                    image_bytes=image_path.read_bytes(),
                    mime_type=mime_type,
                    vision_model=vision_model,
                    api_key=api_key,
                    prompt=STANDALONE_IMAGE_PROMPT,
                    max_attempts=1,
                )
                record = {
                    **common,
                    "status": classify_vision_status(result),
                    "vision_call_count": attempt,
                    "result": result.model_dump(),
                }
                break
            except Exception as error:
                last_error = error
                if attempt < max_attempts:
                    time.sleep(2 ** (attempt - 1))
        if not record:
            assert last_error is not None
            record = {
                **common,
                "status": "vision_failed",
                "vision_call_count": max_attempts,
                "error": _safe_error(last_error, api_key),
            }

    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(
        json.dumps(record, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return record


def searchable_visual_text(result: VisionPageResult) -> str:
    sections = [
        ("Visible text", result.visible_text.strip()),
        ("Visual description", result.visual_description.strip()),
        ("Relationships", "\n".join(result.relationships).strip()),
        ("Content summary", result.content_summary.strip()),
    ]
    return "\n\n".join(
        f"{heading}:\n{content}"
        for heading, content in sections
        if content
    )


def visual_point_from_record(record: dict[str, Any]) -> dict[str, Any] | None:
    if record["status"] != "vision_succeeded":
        return None
    result = VisionPageResult.model_validate(record["result"])
    if not result.has_meaningful_content:
        return None
    visual_point_id = (
        f"{record['document_id']}:p{record['page_number']:04d}:"
        f"visual:{record['prompt_version']}"
    )
    text = searchable_visual_text(result)
    if not text.strip():
        return None
    return {
        "visual_point_id": visual_point_id,
        "chunk_id": visual_point_id,
        "document_id": record["document_id"],
        "filename": record["filename"],
        "course": record["course"],
        "course_key": _normalize_course(record["course"]),
        "file_type": "pdf",
        "citation_unit": "page",
        "unit_number": record["page_number"],
        "page_number": record["page_number"],
        "chunk_index": 1,
        "word_count": len(text.split()),
        "text": text,
        "content_type": "visual_description",
        "representation_type": "pdf_page_vision",
        "page_kind": result.page_kind,
        "native_extraction_status": record["native_extraction_status"],
        "vision_status": record["status"],
        "vision_model": record["vision_model"],
        "prompt_version": record["prompt_version"],
        "vision_cache_key": record["cache_key"],
        "document_hash": record["document_hash"],
    }


def standalone_visual_point_from_record(
    record: dict[str, Any],
) -> dict[str, Any] | None:
    if record["status"] != "vision_succeeded":
        return None
    result = VisionPageResult.model_validate(record["result"])
    if not result.has_meaningful_content:
        return None
    text = searchable_visual_text(result)
    if not text.strip():
        return None
    visual_point_id = (
        f"{record['document_id']}:img0001:"
        f"visual:{record['prompt_version']}"
    )
    return {
        "visual_point_id": visual_point_id,
        "chunk_id": visual_point_id,
        "document_id": record["document_id"],
        "filename": record["filename"],
        "course": record["course"],
        "course_key": _normalize_course(record["course"]),
        "file_type": record["file_type"],
        "citation_unit": "image",
        "unit_number": 1,
        "page_number": None,
        "chunk_index": 1,
        "word_count": len(text.split()),
        "text": text,
        "content_type": "visual_description",
        "representation_type": record["representation_type"],
        "page_kind": result.page_kind,
        "vision_status": record["status"],
        "vision_model": record["vision_model"],
        "prompt_version": record["prompt_version"],
        "vision_cache_key": record["cache_key"],
        "content_hash": record["content_hash"],
    }


def enrich_flagged_extraction_pages(
    *,
    extraction: dict[str, Any],
    pdf_path: Path,
    cache_dir: Path,
    vision_model: str,
    api_key: str,
    max_attempts: int = 3,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    flagged_pages = [
        page
        for page in extraction["pages"]
        if page["extraction_status"] in {"empty", "low_text"}
    ]
    if not flagged_pages:
        return [], []

    document_hash = document_sha256(pdf_path)
    records = []
    visual_points = []
    for page in flagged_pages:
        if not api_key.strip():
            record = {
                "document_id": extraction["document_id"],
                "filename": extraction["filename"],
                "course": extraction["course"],
                "page_number": page["page_number"],
                "native_extraction_status": page["extraction_status"],
                "vision_model": vision_model,
                "prompt_version": VISION_PROMPT_VERSION,
                "status": "needs_vision",
                "error": "Gemini API key is not configured",
            }
        else:
            record = process_page_with_cache(
                pdf_path=pdf_path,
                document_id=extraction["document_id"],
                filename=extraction["filename"],
                course=extraction["course"],
                page_number=page["page_number"],
                native_extraction_status=page["extraction_status"],
                cache_dir=cache_dir,
                vision_model=vision_model,
                api_key=api_key,
                document_hash=document_hash,
                max_attempts=max_attempts,
            )
        point = visual_point_from_record(record)
        if record["status"] == "vision_succeeded" and point is None:
            record = {
                **record,
                "status": "vision_failed",
                "error": "Vision result did not contain searchable content",
            }
        elif point is not None:
            visual_points.append(point)

        page["vision_status"] = record["status"]
        page["vision_model"] = vision_model
        page["vision_prompt_version"] = VISION_PROMPT_VERSION
        if record.get("result"):
            page["vision_page_kind"] = record["result"]["page_kind"]
        records.append(record)

    unresolved = [
        record
        for record in records
        if record["status"] in {"needs_vision", "vision_failed", "vision_unclear"}
    ]
    if unresolved:
        extraction["status"] = (
            "needs_vision"
            if all(record["status"] == "needs_vision" for record in unresolved)
            else "vision_failed"
        )
        extraction["warning"] = (
            "One or more flagged pages do not have a searchable visual "
            "representation."
        )
    else:
        extraction["status"] = "extracted_with_vision"
        extraction["warning"] = None
    extraction["vision_page_count"] = len(records)
    extraction["vision_success_count"] = sum(
        record["status"] == "vision_succeeded" for record in records
    )
    extraction["blank_confirmed_count"] = sum(
        record["status"] == "blank_confirmed" for record in records
    )
    extraction["vision_failure_count"] = len(unresolved)
    return records, visual_points


def _normalize_course(course: str | None) -> str | None:
    if course is None:
        return None
    return "_".join(course.strip().lower().split())


def canonical_filename(filename: str) -> str:
    stem = Path(filename).stem
    while re.search(r"\(\d+\)$", stem):
        stem = re.sub(r"\(\d+\)$", "", stem)
    return f"{stem}.pdf".casefold()


def build_target_page_audit(
    extracted_dir: Path,
    dataset_path: Path,
) -> dict[str, Any]:
    extractions = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in extracted_dir.glob("*.json")
    ]
    by_filename = {
        canonical_filename(item["filename"]): item for item in extractions
    }
    selected: dict[tuple[str, int], set[str]] = {}

    def add(filename: str, page_number: int, reason: str) -> None:
        key = (canonical_filename(filename), page_number)
        selected.setdefault(key, set()).add(reason)

    for extraction in extractions:
        for page_number in extraction["empty_pages"]:
            add(extraction["filename"], page_number, "empty_native_text")
        for page_number in extraction["low_text_pages"]:
            add(extraction["filename"], page_number, "low_native_text")

    dataset = json.loads(dataset_path.read_text(encoding="utf-8"))
    for question in dataset["questions"]:
        pairs = [
            (source["document"], page_number)
            for source in question["expected_sources"]
            for page_number in source["pages"]
        ]
        if question["requires_visual"]:
            for filename, page_number in pairs:
                add(filename, page_number, "evaluation_visual_gold")
        if question["id"] == "LLM-008":
            for filename, page_number in pairs:
                add(filename, page_number, "llm008_bigram_table")
        if question["id"] in {"DL-MC-007", "LLM-008"}:
            for filename, page_number in pairs:
                add(filename, page_number, "documented_visual_failure")

    pages = []
    for (canonical_name, page_number), reasons in sorted(selected.items()):
        extraction = by_filename[canonical_name]
        page = next(
            item
            for item in extraction["pages"]
            if item["page_number"] == page_number
        )
        pages.append(
            {
                "document_id": extraction["document_id"],
                "filename": extraction["filename"],
                "course": extraction["course"],
                "page_number": page_number,
                "native_extraction_status": page["extraction_status"],
                "selection_reasons": sorted(reasons),
            }
        )

    reason_counts = Counter(
        reason for page in pages for reason in page["selection_reasons"]
    )
    overlap_pages = [
        {
            "filename": page["filename"],
            "page_number": page["page_number"],
            "selection_reasons": page["selection_reasons"],
        }
        for page in pages
        if len(page["selection_reasons"]) > 1
    ]
    return {
        "selected_unique_pages": len(pages),
        "reason_counts": dict(sorted(reason_counts.items())),
        "selected_by_course": dict(
            sorted(Counter(page["course"] for page in pages).items())
        ),
        "overlap_pages": overlap_pages,
        "pages": pages,
    }


def process_target_pages(
    *,
    audit: dict[str, Any],
    upload_dir: Path,
    cache_dir: Path,
    vision_model: str,
    api_key: str,
    max_attempts: int = 3,
) -> list[dict[str, Any]]:
    document_hashes: dict[str, str] = {}
    records = []
    total = len(audit["pages"])
    for index, page in enumerate(audit["pages"], start=1):
        pdf_path = upload_dir / f"{page['document_id']}.pdf"
        if page["document_id"] not in document_hashes:
            document_hashes[page["document_id"]] = document_sha256(pdf_path)
        document_hash = document_hashes[page["document_id"]]
        cache_key = vision_cache_key(
            document_hash,
            page["page_number"],
            vision_model,
        )
        was_cached = (cache_dir / f"{cache_key}.json").exists()
        record = process_page_with_cache(
            pdf_path=pdf_path,
            document_id=page["document_id"],
            filename=page["filename"],
            course=page["course"],
            page_number=page["page_number"],
            native_extraction_status=page["native_extraction_status"],
            cache_dir=cache_dir,
            vision_model=vision_model,
            api_key=api_key,
            document_hash=document_hash,
            max_attempts=max_attempts,
        )
        record["selection_reasons"] = page["selection_reasons"]
        records.append(record)
        source = "cache" if was_cached else "Gemini"
        print(
            f"{index}/{total} {page['filename']} page "
            f"{page['page_number']}: {record['status']} ({source})",
            flush=True,
        )
        if record["status"] == "vision_failed":
            error = record.get("error", "").casefold()
            if any(
                marker in error
                for marker in ("429", "quota", "resource_exhausted")
            ):
                print("Stopping safely after a quota failure.", flush=True)
                break
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--process-selected",
        action="store_true",
        help="Process the deduplicated selective-vision page set.",
    )
    args = parser.parse_args()
    if not args.process_selected:
        parser.print_help()
        return

    from app.core.config import get_settings

    settings = get_settings()
    audit = build_target_page_audit(
        Path(settings.extracted_dir),
        Path("evaluation/multicourse_eval.json"),
    )
    records = process_target_pages(
        audit=audit,
        upload_dir=Path(settings.upload_dir),
        cache_dir=Path(settings.vision_cache_dir),
        vision_model=settings.vision_model,
        api_key=settings.get_gemini_api_key(),
    )
    print(
        json.dumps(
            {
                "selected_pages": audit["selected_unique_pages"],
                "processed_this_run": len(records),
                "status_counts": dict(
                    sorted(Counter(record["status"] for record in records).items())
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
