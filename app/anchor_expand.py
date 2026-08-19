"""Isolated anchor-and-expand candidate for adjacent lecture pages."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from app.visual_parent_child import group_atomic_matches_to_parents

MAX_RETURNED_PAGES = 5


@dataclass(frozen=True)
class AnchorExpandConfig:
    anchor_count: int = 3
    radius: int = 2
    neighbor_similarity_weight: float = 0.65
    anchor_strength_weight: float = 0.25
    distance_bonus_weight: float = 0.05
    same_document_bonus: float = 0.05


FIXED_CONFIG = AnchorExpandConfig()
SCORING_FORMULA = (
    "expanded_score = 0.65 * neighbour_query_similarity "
    "+ 0.25 * anchor_dense_score "
    "+ 0.05 * ((radius + 1 - distance) / radius) "
    "+ 0.05 * same_document; radius=2"
)

PageKey = tuple[str, int]
PageLoader = Callable[[str, int], list[dict[str, Any]]]


def authoritative_page_key(page: Mapping[str, Any]) -> PageKey:
    document_id = page.get("document_id")
    page_number = page.get("page_number")
    if not isinstance(document_id, str) or not document_id:
        raise ValueError("Adjacent-page retrieval requires a document ID")
    if not isinstance(page_number, int) or page_number < 1:
        raise ValueError("Adjacent-page retrieval requires a 1-based PDF page")
    if page.get("citation_unit", "page") != "page":
        raise ValueError("Adjacent-page retrieval supports PDF pages only")
    return document_id, page_number


def has_valid_page_metadata(page: Mapping[str, Any]) -> bool:
    try:
        authoritative_page_key(page)
    except ValueError:
        return False
    unit_number = page.get("unit_number", page.get("page_number"))
    return bool(
        isinstance(page.get("filename"), str)
        and page["filename"]
        and isinstance(page.get("course"), str)
        and page["course"]
        and unit_number == page["page_number"]
    )


def adjacent_page_numbers(
    *,
    anchor_page: int,
    available_pages: Sequence[int] | set[int],
    radius: int = FIXED_CONFIG.radius,
) -> list[int]:
    """Return existing neighbours in stable distance/page order."""
    if anchor_page < 1:
        raise ValueError("anchor_page must be 1-based")
    if radius < 1:
        raise ValueError("radius must be positive")
    available = {page for page in available_pages if page >= 1}
    return sorted(
        (
            page
            for page in available
            if page != anchor_page and abs(page - anchor_page) <= radius
        ),
        key=lambda page: (abs(page - anchor_page), page),
    )


def score_expanded_page(
    *,
    neighbour_query_similarity: float,
    anchor_dense_score: float,
    distance: int,
    same_document: bool,
    config: AnchorExpandConfig = FIXED_CONFIG,
) -> float:
    """Apply the frozen deterministic expansion formula."""
    if not 1 <= distance <= config.radius:
        raise ValueError("distance exceeds the configured expansion radius")
    distance_factor = (config.radius + 1 - distance) / config.radius
    return (
        config.neighbor_similarity_weight * neighbour_query_similarity
        + config.anchor_strength_weight * anchor_dense_score
        + config.distance_bonus_weight * distance_factor
        + config.same_document_bonus * int(same_document)
    )


def _direct_page(page: dict[str, Any], rank: int) -> dict[str, Any]:
    return {
        **page,
        "anchor_expand_score": float(page["score"]),
        "anchor_expand_source": "direct_dense",
        "direct_dense_rank": rank,
        "anchor_document_id": None,
        "anchor_page_number": None,
        "anchor_distance": 0,
    }


def anchor_and_expand(
    *,
    direct_parent_pages: list[dict[str, Any]],
    page_catalog: Mapping[str, set[int]],
    load_page_matches: PageLoader,
    top_k: int = MAX_RETURNED_PAGES,
    config: AnchorExpandConfig = FIXED_CONFIG,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Expand three parent-page anchors and return five unique parent pages."""
    if not 1 <= top_k <= MAX_RETURNED_PAGES:
        raise ValueError("top_k must be between 1 and 5")
    if not direct_parent_pages:
        return [], {
            "anchor_count": 0,
            "expanded_candidate_count": 0,
            "page_lookup_count": 0,
        }

    direct: list[dict[str, Any]] = []
    direct_keys: set[PageKey] = set()
    for page in direct_parent_pages:
        key = authoritative_page_key(page)
        if key in direct_keys:
            continue
        if not has_valid_page_metadata(page):
            raise ValueError("Direct page contains invalid citation metadata")
        direct_keys.add(key)
        direct.append(_direct_page(page, len(direct) + 1))

    anchors = direct[: config.anchor_count]
    expanded: dict[PageKey, dict[str, Any]] = {}
    page_lookup_count = 0
    for anchor in anchors:
        anchor_document, anchor_page = authoritative_page_key(anchor)
        for page_number in adjacent_page_numbers(
            anchor_page=anchor_page,
            available_pages=page_catalog.get(anchor_document, set()),
            radius=config.radius,
        ):
            page_lookup_count += 1
            raw_matches = load_page_matches(anchor_document, page_number)
            # Atomic visual children are grouped into their authoritative parent
            # before any expanded page is scored or returned.
            parents = group_atomic_matches_to_parents(raw_matches, limit=1)
            if not parents:
                continue
            neighbour = parents[0]
            key = authoritative_page_key(neighbour)
            if key in direct_keys:
                continue
            if key[0] != anchor_document or not has_valid_page_metadata(neighbour):
                continue
            distance = abs(page_number - anchor_page)
            score = score_expanded_page(
                neighbour_query_similarity=float(neighbour["score"]),
                anchor_dense_score=float(anchor["score"]),
                distance=distance,
                same_document=True,
                config=config,
            )
            candidate = {
                **neighbour,
                "anchor_expand_score": score,
                "anchor_expand_source": "adjacent_page",
                "direct_dense_rank": None,
                "anchor_document_id": anchor_document,
                "anchor_page_number": anchor_page,
                "anchor_distance": distance,
                "neighbour_query_similarity": float(neighbour["score"]),
                "anchor_dense_score": float(anchor["score"]),
            }
            current = expanded.get(key)
            if current is None or (
                score,
                -distance,
                -anchor_page,
            ) > (
                current["anchor_expand_score"],
                -current["anchor_distance"],
                -current["anchor_page_number"],
            ):
                expanded[key] = candidate

    union = [*direct, *expanded.values()]
    strongest_direct_key = authoritative_page_key(direct[0])
    remainder = [
        page for page in union if authoritative_page_key(page) != strongest_direct_key
    ]
    remainder.sort(
        key=lambda page: (
            -float(page["anchor_expand_score"]),
            0 if page["anchor_expand_source"] == "direct_dense" else 1,
            page.get("direct_dense_rank") or 10_000,
            page["filename"].casefold(),
            page["page_number"],
        )
    )
    selected = [direct[0], *remainder[: top_k - 1]]
    for rank, page in enumerate(selected, start=1):
        page["anchor_expand_rank"] = rank
        page["score"] = float(page["anchor_expand_score"])
    return selected, {
        "anchor_count": len(anchors),
        "expanded_candidate_count": len(expanded),
        "page_lookup_count": page_lookup_count,
        "direct_candidate_count": len(direct),
        "union_candidate_count": len(union),
        "scoring_formula": SCORING_FORMULA,
        "configuration": config.__dict__,
    }
