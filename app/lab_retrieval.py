"""Scoped exact-identifier plus dense retrieval for the Lab course."""

from __future__ import annotations

import re
from collections import OrderedDict
from typing import Any

from qdrant_client import QdrantClient, models

from app.core.config import Settings
from app.vector_store import (
    QUERY_PREFIX,
    collapse_to_unique_pages,
    retrieve_dense_matches,
)

LAB_COURSE = "Lab"
LAB_COURSE_KEY = "lab"
LAB_DENSE_COLLECTION = "coursepilot_lab_dense"
LAB_EXACT_DENSE_COLLECTION = "coursepilot_lab_exact_dense"
LAB_RETRIEVAL_STRATEGY = "lab_exact_identifier_plus_dense"
LAB_DENSE_STRATEGY = "lab_dense"

_COMPONENT_REFERENCE = re.compile(
    r"(?<![A-Za-z0-9])(?:U|R|C|Y|J|JP|FB|L|D|Q|SW|RN)\d+(?::[A-D])?(?![A-Za-z0-9])",
    re.IGNORECASE,
)
_TECHNICAL_NAME = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"[A-Za-z]{1,8}\d[A-Za-z0-9]*(?:/[A-Za-z0-9*]+)+|"
    r"[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+|"
    r"\d+[A-Za-z]+\d+[A-Za-z0-9]*|"
    r"[A-Za-z]{2,}\d+[A-Za-z0-9]*"
    r")(?![A-Za-z0-9])"
)
_VALUE = re.compile(
    r"(?<![A-Za-z0-9])\d+(?:\.\d+)?\s*(?:"
    r"pF|nF|uF|µF|MHz|kHz|Hz|kΩ|MΩ|ohm|V|mV"
    r")(?![A-Za-z])",
    re.IGNORECASE,
)
_ALL_CAPS_LABEL = re.compile(r"(?<![A-Za-z0-9])[A-Z][A-Z0-9]{1,15}(?![A-Za-z0-9])")


def normalize_exact_token(value: str) -> str:
    """Normalize a visible identifier without erasing its technical separators."""
    return (
        re.sub(r"\s+", "", value)
        .replace("µ", "u")
        .replace("Ω", "ohm")
        .replace("ω", "ohm")
        .casefold()
    )


def detect_technical_identifiers(text: str) -> list[str]:
    """Return ordered, deterministic technical identifiers from a query or page."""
    matches: list[tuple[int, int, str]] = []
    for pattern in (
        _COMPONENT_REFERENCE,
        _TECHNICAL_NAME,
        _VALUE,
        _ALL_CAPS_LABEL,
    ):
        matches.extend(
            (match.start(), match.end(), match.group(0))
            for match in pattern.finditer(text)
        )
    ordered: OrderedDict[str, None] = OrderedDict()
    accepted_spans: list[tuple[int, int]] = []
    for start, end, raw in sorted(
        matches,
        key=lambda item: (item[0], -(item[1] - item[0])),
    ):
        if any(start >= left and end <= right for left, right in accepted_spans):
            continue
        token = normalize_exact_token(raw)
        if token and token not in {"which", "what", "how", "mcu", "pdf"}:
            ordered.setdefault(token, None)
            accepted_spans.append((start, end))
    return list(ordered)


def add_exact_search_fields(record: dict[str, Any]) -> dict[str, Any]:
    """Attach deterministic exact-token fields to an indexed evidence record."""
    return {
        **record,
        "exact_searchable_tokens": detect_technical_identifiers(record["text"]),
        "exact_search_version": "lab-exact-token-v1",
    }


def _citation_key(record: dict[str, Any]) -> tuple[str, int]:
    unit = record.get("unit_number", record.get("page_number"))
    if not isinstance(unit, int) or unit < 1:
        raise ValueError("Lab evidence requires a 1-based citation unit")
    return str(record["document_id"]), unit


def _valid_metadata(record: dict[str, Any]) -> bool:
    return bool(
        record.get("filename")
        and record.get("document_id")
        and record.get("course") == LAB_COURSE
        and record.get("citation_unit") == "page"
        and isinstance(record.get("page_number"), int)
        and record["page_number"] >= 1
    )


def _decorate(
    matches: list[dict[str, Any]],
    *,
    collection_name: str,
    settings: Settings,
    source: str,
) -> list[dict[str, Any]]:
    return [
        {
            **match,
            "score": float(match["score"]),
            "backend_score": float(match["score"]),
            "original_backend_score": float(match["score"]),
            "common_rerank_score": None,
            "collection_name": collection_name,
            "embedding_model": settings.ollama_embed_model,
            "embedding_backend": "nomic",
            "backend_rank": rank,
            "retrieval_sources": [source],
        }
        for rank, match in enumerate(matches, start=1)
        if _valid_metadata(match)
    ]


def retrieve_lab_dense(
    *,
    question: str,
    settings: Settings,
    collection_name: str = LAB_DENSE_COLLECTION,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    matches = retrieve_dense_matches(
        question=question,
        limit=max(25, top_k * 5),
        qdrant_path=settings.qdrant_path,
        collection_name=collection_name,
        ollama_base_url=settings.ollama_base_url,
        model=settings.ollama_embed_model,
        batch_size=settings.embedding_batch_size,
        course_key=LAB_COURSE_KEY,
        query_prefix=QUERY_PREFIX,
    )
    return _decorate(
        collapse_to_unique_pages(matches, min(top_k, 5)),
        collection_name=collection_name,
        settings=settings,
        source="dense",
    )


def _exact_page_matches(
    *,
    identifiers: list[str],
    settings: Settings,
    collection_name: str,
) -> list[dict[str, Any]]:
    if not identifiers:
        return []
    query_tokens = set(identifiers)
    client = QdrantClient(path=settings.qdrant_path)
    try:
        points: list[Any] = []
        offset = None
        while True:
            batch, offset = client.scroll(
                collection_name=collection_name,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="course_key",
                            match=models.MatchValue(value=LAB_COURSE_KEY),
                        )
                    ]
                ),
                limit=256,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            points.extend(batch)
            if offset is None:
                break
    finally:
        client.close()

    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    for order, point in enumerate(points):
        payload = dict(point.payload or {})
        if not _valid_metadata(payload):
            continue
        page_tokens = set(payload.get("exact_searchable_tokens", []))
        matched = query_tokens & page_tokens
        if not matched:
            continue
        key = _citation_key(payload)
        score = len(matched) / len(query_tokens)
        current = grouped.get(key)
        candidate = {
            **payload,
            "score": score,
            "exact_match_count": len(matched),
            "exact_query_token_count": len(query_tokens),
            "matched_exact_tokens": sorted(matched),
            "_scroll_order": order,
        }
        if current is None or (
            candidate["exact_match_count"],
            candidate["score"],
            -candidate["_scroll_order"],
        ) > (
            current["exact_match_count"],
            current["score"],
            -current["_scroll_order"],
        ):
            grouped[key] = candidate
    return sorted(
        grouped.values(),
        key=lambda item: (
            -item["exact_match_count"],
            -item["score"],
            item["filename"].casefold(),
            item["page_number"],
            item["_scroll_order"],
        ),
    )


def retrieve_lab_exact_dense(
    *,
    question: str,
    settings: Settings,
    collection_name: str = LAB_EXACT_DENSE_COLLECTION,
    top_k: int = 5,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Reserve exact identifier pages, then fill with the unchanged dense order."""
    limited_top_k = min(top_k, 5)
    dense = retrieve_lab_dense(
        question=question,
        settings=settings,
        collection_name=collection_name,
        top_k=5,
    )
    identifiers = detect_technical_identifiers(question)
    exact = _exact_page_matches(
        identifiers=identifiers,
        settings=settings,
        collection_name=collection_name,
    )
    if not exact:
        return dense[:limited_top_k], {
            "strategy": LAB_DENSE_STRATEGY,
            "technical_identifiers": identifiers,
            "exact_match_pages": 0,
            "dense_fallback": True,
        }

    dense_by_key = {_citation_key(item): item for item in dense}
    merged: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for exact_match in exact:
        key = _citation_key(exact_match)
        dense_match = dense_by_key.get(key)
        merged.append(
            {
                **exact_match,
                "score": (
                    dense_match["score"]
                    if dense_match is not None
                    else exact_match["score"]
                ),
                "backend_score": (
                    dense_match["backend_score"]
                    if dense_match is not None
                    else exact_match["score"]
                ),
                "original_backend_score": (
                    dense_match["original_backend_score"]
                    if dense_match is not None
                    else exact_match["score"]
                ),
                "common_rerank_score": None,
                "collection_name": collection_name,
                "embedding_model": settings.ollama_embed_model,
                "embedding_backend": "nomic",
                "backend_rank": len(merged) + 1,
                "retrieval_sources": ["exact_identifier", "dense"]
                if dense_match
                else ["exact_identifier"],
            }
        )
        seen.add(key)
        if len(merged) == limited_top_k:
            break
    for dense_match in dense:
        if len(merged) >= limited_top_k:
            break
        key = _citation_key(dense_match)
        if key in seen:
            continue
        merged.append(dense_match)
        seen.add(key)
    for rank, item in enumerate(merged, start=1):
        item["backend_rank"] = rank
        item.pop("_scroll_order", None)
    return merged, {
        "strategy": LAB_RETRIEVAL_STRATEGY,
        "technical_identifiers": identifiers,
        "exact_match_pages": len(exact),
        "dense_fallback": False,
        "merge_method": (
            "exact pages sorted by identifier coverage; remaining slots "
            "filled in dense order"
        ),
    }
