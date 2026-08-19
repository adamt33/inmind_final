"""Deterministic native-text children with authoritative page citations."""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from typing import Any

from app.chunking import normalize_course

MIN_FRAGMENT_WORDS = 12
TARGET_MIN_WORDS = 25
TARGET_MAX_WORDS = 90
HARD_MAX_WORDS = 110
MAX_EXCERPTS_PER_PAGE = 3
PARENT_SCORE_FORMULA = (
    "parent_score = max_child_score + "
    "0.10 * mean(top_three_child_scores_for_parent)"
)

_WORD = re.compile(r"\S+")
_SENTENCE_BREAK = re.compile(
    r"(?<=[.!?;:])\s+(?=[A-Z0-9\u2022\-\u2013])"
)


def _clean_source_text(text: str) -> str:
    return "\n".join(
        re.sub(r"[ \t]+", " ", line).strip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
    ).strip()


def _word_count(text: str) -> int:
    return len(_WORD.findall(text))


def _split_unit(text: str, start: int, end: int) -> list[tuple[int, int]]:
    unit = text[start:end]
    if _word_count(unit) <= HARD_MAX_WORDS:
        spans = []
        cursor = 0
        for piece in _SENTENCE_BREAK.split(unit):
            piece_start = unit.find(piece, cursor)
            piece_end = piece_start + len(piece)
            cursor = piece_end
            if piece.strip():
                spans.append((start + piece_start, start + piece_end))
        return spans or [(start, end)]
    words = list(_WORD.finditer(unit))
    return [
        (
            start + words[index].start(),
            start + words[min(index + TARGET_MAX_WORDS, len(words)) - 1].end(),
        )
        for index in range(0, len(words), TARGET_MAX_WORDS)
    ]


def _source_units(text: str) -> list[tuple[int, int]]:
    units: list[tuple[int, int]] = []
    offset = 0
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if stripped:
            leading = len(line) - len(line.lstrip())
            start = offset + leading
            end = start + len(stripped)
            units.extend(_split_unit(text, start, end))
        offset += len(line)
    return units


def atomic_text_spans(source_text: str) -> tuple[str, list[tuple[int, int]]]:
    """Return normalized source and deterministic 25-90 word child spans."""
    text = _clean_source_text(source_text)
    units = _source_units(text)
    if not units:
        return text, []

    spans: list[tuple[int, int]] = []
    current_start: int | None = None
    current_end: int | None = None
    current_words = 0
    for start, end in units:
        count = _word_count(text[start:end])
        if current_start is None:
            current_start, current_end, current_words = start, end, count
            continue
        combined_words = current_words + count
        if combined_words <= TARGET_MAX_WORDS:
            current_end = end
            current_words = combined_words
            continue
        if current_words < TARGET_MIN_WORDS and combined_words <= HARD_MAX_WORDS:
            current_end = end
            current_words = combined_words
            continue
        spans.append((current_start, current_end))
        current_start, current_end, current_words = start, end, count
    if current_start is not None and current_end is not None:
        if (
            current_words < MIN_FRAGMENT_WORDS
            and spans
            and _word_count(text[spans[-1][0] : current_end]) <= HARD_MAX_WORDS
        ):
            spans[-1] = (spans[-1][0], current_end)
        else:
            spans.append((current_start, current_end))
    return text, spans


def _best_parent_chunk_id(
    child_text: str,
    parent_chunks: list[dict[str, Any]],
) -> str | None:
    child_folded = " ".join(child_text.casefold().split())
    best: tuple[float, int, str] | None = None
    child_tokens = set(child_folded.split())
    for index, parent in enumerate(parent_chunks):
        parent_folded = " ".join(str(parent["text"]).casefold().split())
        if child_folded in parent_folded:
            score = 1.0
        else:
            parent_tokens = set(parent_folded.split())
            score = (
                len(child_tokens & parent_tokens) / len(child_tokens)
                if child_tokens
                else 0.0
            )
        candidate = (score, -index, str(parent["chunk_id"]))
        if best is None or candidate > best:
            best = candidate
    return best[2] if best is not None and best[0] > 0 else None


def atomic_children_for_page(
    *,
    document_id: str,
    filename: str,
    course: str,
    page_number: int,
    source_text: str,
    parent_chunks: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    normalized, spans = atomic_text_spans(source_text)
    parent_page_id = f"{document_id}:p{page_number:04d}"
    children = []
    seen_text: set[str] = set()
    for start, end in spans:
        child_text = _clean_source_text(normalized[start:end])
        folded = " ".join(child_text.casefold().split())
        if not folded or folded in seen_text:
            continue
        seen_text.add(folded)
        digest = hashlib.sha256(
            (
                f"{document_id}\0{page_number}\0{start}\0{end}\0{child_text}"
            ).encode("utf-8")
        ).hexdigest()
        child_id = f"{parent_page_id}:native-atomic:{digest[:24]}"
        children.append(
            {
                "chunk_id": child_id,
                "child_id": child_id,
                "child_index": len(children) + 1,
                "document_id": document_id,
                "filename": filename,
                "course": course,
                "course_key": normalize_course(course),
                "file_type": "pdf",
                "citation_unit": "page",
                "unit_number": page_number,
                "page_number": page_number,
                "parent_page_id": parent_page_id,
                "parent_chunk_id": _best_parent_chunk_id(
                    child_text,
                    parent_chunks,
                ),
                "source_start_character": start,
                "source_end_character": end,
                "text": child_text,
                "word_count": _word_count(child_text),
                "content_type": "native_atomic",
                "representation_type": "pdf_page_native_atomic",
                "atomic_text_version": "native-atomic-v1",
            }
        )
    return children


def _page_key(match: dict[str, Any]) -> tuple[str, int]:
    document_id = match.get("document_id")
    page_number = match.get("page_number")
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("Atomic evidence requires document_id")
    if not isinstance(page_number, int) or page_number < 1:
        raise ValueError("Atomic evidence requires a 1-based page")
    return document_id, page_number


def aggregate_atomic_parent_pages(
    matches: list[dict[str, Any]],
    *,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """Score child evidence and expose at most three excerpts per page."""
    if not 1 <= top_k <= 5:
        raise ValueError("top_k must be between 1 and 5")
    grouped: OrderedDict[tuple[str, int], list[dict[str, Any]]] = OrderedDict()
    for match in matches:
        grouped.setdefault(_page_key(match), []).append(match)

    parents = []
    for page_matches in grouped.values():
        ordered = sorted(
            page_matches,
            key=lambda item: (
                -float(item["score"]),
                str(item.get("child_id", item["chunk_id"])),
            ),
        )
        top_scores = [float(item["score"]) for item in ordered[:3]]
        parent_score = max(top_scores) + 0.10 * (
            sum(top_scores) / len(top_scores)
        )
        excerpts = []
        seen_text = set()
        for item in ordered:
            folded = " ".join(str(item["text"]).casefold().split())
            if folded in seen_text:
                continue
            seen_text.add(folded)
            excerpts.append(item)
            if len(excerpts) == MAX_EXCERPTS_PER_PAGE:
                break
        best = ordered[0]
        text = "\n\n".join(
            f"[Evidence excerpt {index}]\n{item['text']}"
            for index, item in enumerate(excerpts, start=1)
        )
        parents.append(
            {
                **best,
                "chunk_id": best.get("parent_page_id", best["chunk_id"]),
                "score": parent_score,
                "parent_score": parent_score,
                "parent_score_formula": PARENT_SCORE_FORMULA,
                "content_type": "native_atomic_parent",
                "matched_content_types": sorted(
                    {
                        str(item.get("content_type", "native_atomic"))
                        for item in ordered
                    }
                ),
                "matched_child_ids": [
                    item.get("child_id", item["chunk_id"])
                    for item in excerpts
                ],
                "evidence_excerpt_count": len(excerpts),
                "text": text,
            }
        )
    parents.sort(
        key=lambda item: (
            -float(item["parent_score"]),
            item["filename"].casefold(),
            item["page_number"],
        )
    )
    return parents[:top_k]
