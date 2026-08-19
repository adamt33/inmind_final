import re
from typing import Any

WORD_PATTERN = re.compile(r"\S+")
PARAGRAPH_BOUNDARY = re.compile(r"\n\s*\n+")
LINE_BOUNDARY = re.compile(r"\n+")
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?؟])\s+")
RECURSIVE_BOUNDARIES = (
    ("paragraphs", PARAGRAPH_BOUNDARY),
    ("lines", LINE_BOUNDARY),
    ("sentences", SENTENCE_BOUNDARY),
)


def normalize_course(course: str) -> str:
    key = re.sub(r"[^a-z0-9]+", "_", course.strip().lower()).strip("_")
    if not key:
        raise ValueError("course must not be blank")
    return key


def validate_course(course: str) -> str:
    cleaned = re.sub(r"\s+", " ", course).strip()
    if not cleaned:
        raise ValueError("course must not be blank")
    return cleaned


def chunk_extraction(
    extraction: dict[str, Any],
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    chunks = []
    skipped_units = []
    course = extraction.get("course")
    course_key = normalize_course(course) if course else None
    source_units = extraction.get("units", extraction.get("pages", []))

    for unit in source_units:
        text = unit["text"]
        citation_unit = unit.get(
            "citation_unit",
            extraction.get("citation_unit", "page"),
        )
        unit_number = unit.get("unit_number", unit.get("page_number"))
        if not isinstance(unit_number, int) or unit_number < 1:
            raise ValueError("Extraction units require a 1-based logical number")
        word_spans = list(WORD_PATTERN.finditer(text))
        if not word_spans:
            skipped_units.append(unit_number)
            continue

        start_word = 0
        chunk_index = 1
        while start_word < len(word_spans):
            end_word = min(start_word + chunk_size, len(word_spans))
            start_character = word_spans[start_word].start()
            end_character = word_spans[end_word - 1].end()
            chunk_text = text[start_character:end_character]
            unit_prefix = {
                "page": "p",
                "section": "sec",
                "slide": "sl",
                "entry": "e",
            }.get(citation_unit, "u")
            chunk_id = (
                f"{extraction['document_id']}:"
                f"{unit_prefix}{unit_number:04d}:c{chunk_index:04d}"
            )
            chunks.append(
                {
                    "chunk_id": chunk_id,
                    "document_id": extraction["document_id"],
                    "filename": extraction["filename"],
                    "course": course,
                    "course_key": course_key,
                    "file_type": extraction.get("file_type", "pdf"),
                    "citation_unit": citation_unit,
                    "unit_number": unit_number,
                    "page_number": unit.get("page_number"),
                    "section_heading": unit.get("section_heading"),
                    "slide_title": unit.get("slide_title"),
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "word_count": end_word - start_word,
                    "content_type": "native_text",
                }
            )

            if end_word == len(word_spans):
                break
            start_word = end_word - chunk_overlap
            chunk_index += 1

    return {
        "document_id": extraction["document_id"],
        "filename": extraction["filename"],
        "course": extraction["course"],
        "course_key": course_key,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "unit": "whitespace words",
        "total_pages": extraction.get("total_pages"),
        "total_units": extraction.get("total_units", len(source_units)),
        "total_chunks": len(chunks),
        "skipped_pages": (
            skipped_units
            if extraction.get("citation_unit", "page") == "page"
            else []
        ),
        "skipped_units": skipped_units,
        "chunks": chunks,
    }


def _word_count(text: str) -> int:
    return len(WORD_PATTERN.findall(text))


def _split_long_token(token: str, maximum_characters: int) -> list[str]:
    return [
        token[start : start + maximum_characters]
        for start in range(0, len(token), maximum_characters)
    ]


def _recursive_units(
    text: str,
    maximum_words: int,
    boundary_index: int = 0,
) -> list[str]:
    """Return deterministic boundary-aware units no larger than the limit."""
    stripped = text.strip()
    if not stripped:
        return []
    words = WORD_PATTERN.findall(stripped)
    if len(words) <= maximum_words:
        maximum_characters = maximum_words * 20
        if len(words) == 1 and len(words[0]) > maximum_characters:
            return _split_long_token(words[0], maximum_characters)
        return [stripped]

    if boundary_index < len(RECURSIVE_BOUNDARIES):
        _, boundary = RECURSIVE_BOUNDARIES[boundary_index]
        pieces = [piece for piece in boundary.split(stripped) if piece.strip()]
        if len(pieces) > 1:
            return [
                unit
                for piece in pieces
                for unit in _recursive_units(
                    piece,
                    maximum_words,
                    boundary_index + 1,
                )
            ]
        return _recursive_units(
            stripped,
            maximum_words,
            boundary_index + 1,
        )

    return [
        " ".join(words[start : start + maximum_words])
        for start in range(0, len(words), maximum_words)
    ]


def recursive_boundary_chunks(
    text: str,
    maximum_words: int,
    overlap_words: int,
) -> list[str]:
    """Split text recursively while retaining an exact word overlap when possible."""
    if maximum_words <= 0:
        raise ValueError("maximum_words must be positive")
    if overlap_words < 0 or overlap_words >= maximum_words:
        raise ValueError(
            "overlap_words must be nonnegative and smaller than maximum_words"
        )
    if not text.strip():
        return []

    units = _recursive_units(text, maximum_words)
    chunks: list[str] = []
    current_parts: list[str] = []
    current_words = 0

    def emit_current() -> list[str]:
        nonlocal current_parts, current_words
        chunk = "\n\n".join(part.strip() for part in current_parts if part.strip())
        chunks.append(chunk)
        overlap = WORD_PATTERN.findall(chunk)[-overlap_words:] if overlap_words else []
        current_parts = [" ".join(overlap)] if overlap else []
        current_words = len(overlap)
        return overlap

    for unit in units:
        remaining = WORD_PATTERN.findall(unit)
        while remaining:
            capacity = maximum_words - current_words
            if len(remaining) <= capacity:
                current_parts.append(" ".join(remaining))
                current_words += len(remaining)
                remaining = []
                continue

            if current_words > overlap_words:
                # Prefer the current paragraph/line/sentence boundary even
                # though that leaves this chunk below the hard maximum.
                emit_current()
                continue

            # The next intact boundary unit cannot fit after the overlap.
            # Split only that oversized unit at the required word boundary.
            current_parts.append(" ".join(remaining[:capacity]))
            remaining = remaining[capacity:]
            current_words += capacity
            emit_current()

    if current_words > overlap_words or not chunks:
        chunks.append(
            "\n\n".join(part.strip() for part in current_parts if part.strip())
        )
    return chunks


def chunk_extraction_recursive(
    extraction: dict[str, Any],
    chunk_size: int,
    chunk_overlap: int,
) -> dict[str, Any]:
    """Chunk each saved page independently using local recursive boundaries."""
    chunks = []
    skipped_pages = []
    course = extraction.get("course")
    course_key = normalize_course(course) if course else None

    for page in extraction["pages"]:
        page_number = page["page_number"]
        page_chunks = recursive_boundary_chunks(
            page["text"],
            maximum_words=chunk_size,
            overlap_words=chunk_overlap,
        )
        if not page_chunks:
            skipped_pages.append(page_number)
            continue
        for chunk_index, chunk_text in enumerate(page_chunks, start=1):
            chunks.append(
                {
                    "chunk_id": (
                        f"{extraction['document_id']}:"
                        f"p{page_number:04d}:r{chunk_index:04d}"
                    ),
                    "document_id": extraction["document_id"],
                    "filename": extraction["filename"],
                    "course": course,
                    "course_key": course_key,
                    "page_number": page_number,
                    "chunk_index": chunk_index,
                    "text": chunk_text,
                    "word_count": _word_count(chunk_text),
                    "chunking_strategy": "recursive_boundary_aware",
                }
            )

    return {
        "document_id": extraction["document_id"],
        "filename": extraction["filename"],
        "course": extraction["course"],
        "course_key": course_key,
        "chunk_size": chunk_size,
        "chunk_overlap": chunk_overlap,
        "unit": "recursive paragraphs, lines, sentences, words, characters",
        "total_pages": extraction["total_pages"],
        "total_chunks": len(chunks),
        "skipped_pages": skipped_pages,
        "chunks": chunks,
    }
