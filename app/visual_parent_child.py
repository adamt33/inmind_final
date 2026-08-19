"""Atomic visual children and parent-page retrieval for visual evidence."""

from __future__ import annotations

import hashlib
import re
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any, Protocol

from app.chunking import normalize_course
from app.multimodal import VisionPageResult, searchable_visual_text

ATOMIC_VISUAL_VERSION = "atomic-visual-v1"
DEFAULT_ATOMIC_CANDIDATE_POOL = 50
DEFAULT_PARENT_RERANK_POOL = 20
MAX_RETURNED_PARENTS = 5
RERANK_RRF_K = 60
CROSS_ENCODER_RANK_WEIGHT = 1.25

_SPACE_PATTERN = re.compile(r"\s+")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?;:])\s+|\n+")
_CODE_CALL_PATTERN = re.compile(
    r"(?:layers\.)?"
    r"(?:Conv2D|MaxPooling2D|Flatten|Dense|Dropout|BatchNormalization|"
    r"Embedding|LSTM|GRU|SimpleRNN|Attention|Input)"
    r"\s*\([^)]*\)",
    flags=re.IGNORECASE,
)
_EQUATION_PATTERN = re.compile(
    r"(?:=|≈|≠|≤|≥|→|<-|->|\bP\s*\(|\bsum\b|\bsoftmax\b)",
    flags=re.IGNORECASE,
)
_SCHEMA_PATTERN = re.compile(
    r"\b(?:entity|relationship|attribute|primary key|foreign key|"
    r"cardinality|schema|table|column|row)\b",
    flags=re.IGNORECASE,
)
_STRUCTURAL_VISUAL_INTENT_PATTERN = re.compile(
    r"\b(?:"
    r"figure|diagram|table|schema|architecture|code|chart|workflow|"
    r"layout|equation|row|column|shown|visible|connect(?:s|ed|ion)?|"
    r"follow(?:s|ing)?|after|before|order|sequence|"
    r"gate(?:s)?|input shape|filter counts?|optimizer|loss function|"
    r"output activation|evaluation metric"
    r")\b",
    flags=re.IGNORECASE,
)


class RelevanceScorer(Protocol):
    """Small interface shared by local cross-encoder implementations."""

    def predict(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]:
        """Return one direct relevance score for each question/evidence pair."""


def has_structural_visual_intent(question: str) -> bool:
    """Conservatively detect queries that need atomic visual relationships."""
    return bool(_STRUCTURAL_VISUAL_INTENT_PATTERN.search(question))


def _normalized_text(text: str) -> str:
    return _SPACE_PATTERN.sub(" ", text).strip()


def _token_windows(
    text: str,
    *,
    size: int = 42,
    overlap: int = 10,
) -> list[str]:
    words = text.split()
    if not words:
        return []
    if len(words) <= size:
        return [_normalized_text(text)]
    windows = []
    start = 0
    while start < len(words):
        windows.append(" ".join(words[start : start + size]))
        if start + size >= len(words):
            break
        start += size - overlap
    return windows


def _consecutive_windows(
    values: Sequence[str],
    width: int,
) -> list[str]:
    if len(values) < width:
        return []
    return [
        "\n".join(values[start : start + width])
        for start in range(len(values) - width + 1)
    ]


def _meaningful_lines(text: str) -> list[str]:
    return [
        normalized
        for part in _SENTENCE_BOUNDARY.split(text)
        if (normalized := _normalized_text(part))
    ]


def _candidate_atomic_texts(
    result: VisionPageResult,
) -> list[tuple[str, str]]:
    relationships = [
        value
        for relationship in result.relationships
        if (value := _normalized_text(relationship))
    ]
    candidates: list[tuple[str, str]] = []
    candidates.extend(("relationship", value) for value in relationships)
    for width in (2, 3):
        candidates.extend(
            (f"relationship_window_{width}", value)
            for value in _consecutive_windows(relationships, width)
        )

    visible_lines = _meaningful_lines(result.visible_text)
    if result.page_kind in {"table", "schema"}:
        candidates.extend(("table_row", value) for value in visible_lines)
        candidates.extend(
            ("table_row_window", value)
            for value in _consecutive_windows(visible_lines, 2)
        )

    code_steps = _CODE_CALL_PATTERN.findall(result.visible_text)
    candidates.extend(
        ("code_or_architecture_step", _normalized_text(value))
        for value in code_steps
    )
    for width in (2, 3):
        candidates.extend(
            (f"code_or_architecture_window_{width}", value)
            for value in _consecutive_windows(code_steps, width)
        )

    equation_lines = [
        value for value in visible_lines if _EQUATION_PATTERN.search(value)
    ]
    candidates.extend(("equation_or_schema_relation", value) for value in equation_lines)
    schema_lines = [
        value for value in visible_lines if _SCHEMA_PATTERN.search(value)
    ]
    candidates.extend(("equation_or_schema_relation", value) for value in schema_lines)

    candidates.extend(
        ("visible_text_window", value)
        for value in _token_windows(result.visible_text)
    )
    candidates.extend(
        ("description_window", value)
        for value in _token_windows(result.visual_description)
    )
    candidates.extend(
        ("content_summary", value)
        for value in _token_windows(result.content_summary, size=32, overlap=8)
    )
    return candidates


def atomic_visual_children_from_record(
    record: dict[str, Any],
) -> list[dict[str, Any]]:
    """Create deterministic searchable children for one successful Vision page."""
    if record.get("status") != "vision_succeeded":
        return []
    result = VisionPageResult.model_validate(record["result"])
    if not result.has_meaningful_content:
        return []

    parent_visual_point_id = (
        f"{record['document_id']}:p{record['page_number']:04d}:"
        f"visual:{record['prompt_version']}"
    )
    parent_text = searchable_visual_text(result)
    if not parent_text.strip():
        return []

    children = []
    seen_text: dict[str, set[str]] = {}
    structural_row_types = {
        "table_row",
        "table_row_window",
        "equation_or_schema_relation",
    }
    type_counts: dict[str, int] = {}
    for child_type, text in _candidate_atomic_texts(result):
        normalized = _normalized_text(text)
        fingerprint_text = normalized.casefold()
        prior_types = seen_text.get(fingerprint_text, set())
        preserve_structural_variant = (
            child_type in structural_row_types
            and bool(prior_types)
            and prior_types <= structural_row_types
            and child_type not in prior_types
        )
        if not normalized or (prior_types and not preserve_structural_variant):
            continue
        seen_text.setdefault(fingerprint_text, set()).add(child_type)
        type_counts[child_type] = type_counts.get(child_type, 0) + 1
        ordinal = type_counts[child_type]
        text_hash = hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]
        child_id = (
            f"{parent_visual_point_id}:atomic:{child_type}:"
            f"{ordinal:04d}:{text_hash}"
        )
        children.append(
            {
                "atomic_child_id": child_id,
                "chunk_id": child_id,
                "document_id": record["document_id"],
                "filename": record["filename"],
                "course": record["course"],
                "course_key": normalize_course(record["course"]),
                "file_type": "pdf",
                "citation_unit": "page",
                "unit_number": record["page_number"],
                "page_number": record["page_number"],
                "chunk_index": ordinal,
                "word_count": len(normalized.split()),
                "text": normalized,
                "content_type": "visual_atomic_child",
                "representation_type": "pdf_page_vision_atomic_child",
                "visual_content_type": result.page_kind,
                "atomic_child_type": child_type,
                "atomic_child_version": ATOMIC_VISUAL_VERSION,
                "parent_visual_point_id": parent_visual_point_id,
                "parent_visual_text": parent_text,
                "native_extraction_status": record.get(
                    "native_extraction_status"
                ),
                "vision_status": record["status"],
                "vision_model": record["vision_model"],
                "prompt_version": record["prompt_version"],
                "vision_cache_key": record["cache_key"],
                "document_hash": record.get("document_hash"),
            }
        )
    return children


def _authoritative_parent_key(
    match: dict[str, Any],
) -> tuple[str, str, str, int]:
    unit = match.get("unit_number", match.get("page_number"))
    if not isinstance(unit, int) or unit < 1:
        raise ValueError("Parent-page evidence requires a 1-based citation unit")
    course = match.get("course")
    course_key = match.get("course_key")
    if not course_key and isinstance(course, str) and course.strip():
        course_key = normalize_course(course)
    return (
        str(course_key or ""),
        str(match.get("document_id") or match["filename"].strip().casefold()),
        str(match.get("citation_unit", "page")),
        unit,
    )


def group_atomic_matches_to_parents(
    matches: list[dict[str, Any]],
    *,
    limit: int = DEFAULT_PARENT_RERANK_POOL,
    max_atomic_matches: int = 3,
) -> list[dict[str, Any]]:
    """Group dense child hits and return authoritative page-level evidence."""
    grouped: OrderedDict[
        tuple[str, str, str, int],
        dict[str, Any],
    ] = OrderedDict()
    for dense_rank, match in enumerate(matches, start=1):
        key = _authoritative_parent_key(match)
        content_type = match.get("content_type", "native_text")
        if key not in grouped:
            grouped[key] = {
                "best": match,
                "best_score": float(match["score"]),
                "best_dense_rank": dense_rank,
                "native_text": None,
                "parent_visual_text": None,
                "atomic_matches": [],
                "matched_content_types": [],
            }
        group = grouped[key]
        if content_type not in group["matched_content_types"]:
            group["matched_content_types"].append(content_type)
        if content_type == "visual_atomic_child":
            group["parent_visual_text"] = (
                group["parent_visual_text"]
                or match.get("parent_visual_text")
            )
            if len(group["atomic_matches"]) < max_atomic_matches:
                group["atomic_matches"].append(
                    {
                        "atomic_child_id": match["atomic_child_id"],
                        "atomic_child_type": match["atomic_child_type"],
                        "text": match["text"],
                        "score": match["score"],
                        "dense_rank": dense_rank,
                    }
                )
        elif content_type == "visual_description":
            group["parent_visual_text"] = (
                group["parent_visual_text"] or match["text"]
            )
        else:
            group["native_text"] = group["native_text"] or match["text"]

    parents = []
    for group in grouped.values():
        best = group["best"]
        atomic_matches = group["atomic_matches"]
        sections = []
        if atomic_matches:
            sections.append(
                "[Strongest matching atomic evidence]\n"
                + "\n".join(item["text"] for item in atomic_matches)
            )
        if group["parent_visual_text"]:
            sections.append(
                "[Parent visual description]\n"
                + group["parent_visual_text"]
            )
        if group["native_text"]:
            sections.append("[Native text]\n" + group["native_text"])
        text = "\n\n".join(sections) or best["text"]
        is_visual_parent = bool(
            best.get("citation_unit", "page") == "page"
            and (group["parent_visual_text"] or atomic_matches)
        )
        result = {
            **best,
            "score": group["best_score"],
            "dense_parent_rank": len(parents) + 1,
            "best_child_dense_rank": group["best_dense_rank"],
            "text": text,
            "matched_content_types": group["matched_content_types"],
        }
        if is_visual_parent:
            result.update(
                {
                    "chunk_id": best.get(
                        "parent_visual_point_id",
                        best["chunk_id"],
                    ),
                    "content_type": "visual_description",
                    "representation_type": "pdf_page_vision_parent",
                    "matched_atomic_children": atomic_matches,
                    "parent_visual_point_id": best.get(
                        "parent_visual_point_id",
                        best["chunk_id"],
                    ),
                }
            )
        for key in (
            "atomic_child_id",
            "atomic_child_type",
            "atomic_child_version",
            "parent_visual_text",
        ):
            result.pop(key, None)
        parents.append(result)
        if len(parents) == limit:
            break
    return parents


def rerank_parent_pages(
    *,
    question: str,
    parents: list[dict[str, Any]],
    scorer: RelevanceScorer,
    top_k: int = MAX_RETURNED_PARENTS,
) -> list[dict[str, Any]]:
    """Rerank unique parent pages using direct question/evidence relevance."""
    if top_k <= 0 or not parents:
        return []
    pairs = [(question, parent["text"]) for parent in parents]
    cross_scores = [float(value) for value in scorer.predict(pairs)]
    if len(cross_scores) != len(parents):
        raise RuntimeError("The relevance reranker returned the wrong score count")
    cross_order = sorted(
        range(len(parents)),
        key=lambda index: (-cross_scores[index], index),
    )
    cross_ranks = {
        parent_index: rank
        for rank, parent_index in enumerate(cross_order, start=1)
    }
    scored = []
    for index, parent in enumerate(parents):
        dense_rank = int(parent["dense_parent_rank"])
        cross_rank = cross_ranks[index]
        combined_score = (
            1.0 / (RERANK_RRF_K + dense_rank)
            + CROSS_ENCODER_RANK_WEIGHT
            / (RERANK_RRF_K + cross_rank)
        )
        scored.append(
            (
                parent,
                cross_scores[index],
                cross_rank,
                combined_score,
            )
        )
    ranked = sorted(
        scored,
        key=lambda item: (
            -item[3],
            item[0]["dense_parent_rank"],
        ),
    )
    return [
        {
            **parent,
            "cross_encoder_score": cross_score,
            "cross_encoder_rank": cross_rank,
            "rerank_score": combined_score,
            "rerank_rank": rank,
        }
        for rank, (
            parent,
            cross_score,
            cross_rank,
            combined_score,
        ) in enumerate(ranked[:top_k], start=1)
    ]


def retrieve_parent_pages(
    *,
    question: str,
    dense_retriever: Callable[[int], list[dict[str, Any]]],
    top_k: int = MAX_RETURNED_PARENTS,
    candidate_pool_size: int = DEFAULT_ATOMIC_CANDIDATE_POOL,
    parent_pool_size: int = DEFAULT_PARENT_RERANK_POOL,
    scorer: RelevanceScorer | None = None,
) -> list[dict[str, Any]]:
    """Retrieve atomic/native children, group pages, and optionally rerank."""
    if not 1 <= top_k <= MAX_RETURNED_PARENTS:
        raise ValueError("top_k must be between 1 and 5")
    matches = dense_retriever(candidate_pool_size)
    parents = group_atomic_matches_to_parents(
        matches,
        limit=max(parent_pool_size, top_k),
    )
    if scorer is None:
        return parents[:top_k]
    return rerank_parent_pages(
        question=question,
        parents=parents,
        scorer=scorer,
        top_k=top_k,
    )
