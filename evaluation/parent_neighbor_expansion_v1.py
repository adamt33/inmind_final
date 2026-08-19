"""Deterministic parent/neighbor context construction for the V1 experiment.

This module is deliberately evaluation-only.  It resolves the already-indexed
Corpus v2 chunks to immutable local page/slide/section records and never writes
to Qdrant or changes production retrieval.
"""

from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


MAX_UNIQUE_UNITS = 10
MAX_CONTEXT_CHARACTERS = 120_000
ESTIMATED_CHARACTERS_PER_TOKEN = 4
DEEP_DENSE_POINT_LIMIT = 50
BASELINE_SEED_COUNT = 5

ARABIC_COURSE = "Arabic Narrative Elements"
ARABIC_MODEL = "bge-m3:latest"
ARABIC_COLLECTION = "coursepilot_corpus_v2_arabic_bge_m3"
ARABIC_DIMENSION = 1_024
NOMIC_MODEL = "nomic-embed-text:latest"
NOMIC_COLLECTION = "coursepilot_corpus_v2_nomic"
NOMIC_DIMENSION = 768

_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


class ExperimentValidationError(ValueError):
    """Raised when a frozen input or hierarchy invariant is violated."""


def canonical_unit_id(
    document_id: str,
    citation_unit: str,
    unit_number: int,
) -> str:
    """Return an unambiguous provenance-based evidence-unit identity."""

    if not document_id or citation_unit not in {"page", "slide", "section"}:
        raise ExperimentValidationError("invalid canonical evidence-unit identity")
    if isinstance(unit_number, bool) or not isinstance(unit_number, int) or unit_number < 1:
        raise ExperimentValidationError("unit number must be a positive integer")
    return f"{document_id}:{citation_unit}:{unit_number:04d}"


def unit_id_from_mapping(value: Mapping[str, Any]) -> str:
    return canonical_unit_id(
        str(value.get("document_id") or ""),
        str(value.get("citation_unit") or ""),
        int(value.get("unit_number") or 0),
    )


@dataclass(frozen=True)
class HierarchyUnit:
    canonical_unit_id: str
    document_id: str
    course: str
    filename: str
    file_type: str
    citation_unit: str
    unit_number: int
    page_number: int | None
    text: str
    canonical_sha256: str
    source_sha256: str
    original_filename: str | None
    original_extension: str | None
    normalization_status: str

    def safe_metadata(self) -> dict[str, Any]:
        return {
            "canonical_unit_id": self.canonical_unit_id,
            "document_id": self.document_id,
            "course": self.course,
            "filename": self.filename,
            "file_type": self.file_type,
            "citation_unit": self.citation_unit,
            "unit_number": self.unit_number,
            "page_number": self.page_number,
            "character_count": len(self.text),
            "canonical_sha256": self.canonical_sha256,
            "source_sha256": self.source_sha256,
            "original_filename": self.original_filename,
            "original_extension": self.original_extension,
            "normalization_status": self.normalization_status,
        }


@dataclass
class HierarchyCatalog:
    units: dict[str, HierarchyUnit]
    chunks: dict[str, dict[str, Any]]
    chunks_by_unit: dict[str, list[str]]
    ordered_unit_ids: dict[tuple[str, str], list[str]]

    def parent_for_chunk(self, chunk_id: str) -> HierarchyUnit:
        chunk = self.chunks.get(chunk_id)
        if chunk is None:
            raise ExperimentValidationError("retrieved chunk is absent from local metadata")
        unit_id = str(chunk["canonical_unit_id"])
        parent = self.units.get(unit_id)
        if parent is None:
            raise ExperimentValidationError("retrieved chunk has no authoritative parent")
        return parent

    def is_complete_parent_chunk(self, chunk_id: str) -> bool:
        chunk = self.chunks.get(chunk_id)
        if chunk is None:
            raise ExperimentValidationError("retrieved chunk is absent from local metadata")
        return len(self.chunks_by_unit[str(chunk["canonical_unit_id"])]) == 1

    def neighbor(self, unit_id: str, offset: int) -> HierarchyUnit | None:
        if offset not in {-1, 1}:
            raise ExperimentValidationError("neighbor offset must be -1 or 1")
        unit = self.units[unit_id]
        ordered = self.ordered_unit_ids[(unit.document_id, unit.citation_unit)]
        index = ordered.index(unit_id)
        target = index + offset
        if target < 0 or target >= len(ordered):
            return None
        return self.units[ordered[target]]


def build_hierarchy_catalog(
    *,
    extracted_documents: Sequence[Mapping[str, Any]],
    chunk_documents: Sequence[Mapping[str, Any]],
) -> HierarchyCatalog:
    """Build a strict hierarchy from canonical metadata, never filenames."""

    units: dict[str, HierarchyUnit] = {}
    ordered: dict[tuple[str, str], list[str]] = {}
    for document in extracted_documents:
        document_id = str(document.get("document_id") or "")
        citation_unit = str(document.get("citation_unit") or "")
        values = document.get("pages") if isinstance(document.get("pages"), list) else None
        if values is None:
            values = document.get("units")
        if not isinstance(values, list):
            raise ExperimentValidationError("extracted document has no canonical units")
        ids: list[str] = []
        for expected_number, value in enumerate(values, start=1):
            number = value.get("unit_number", value.get("page_number"))
            if number != expected_number:
                raise ExperimentValidationError("canonical unit ordering is not contiguous")
            value_citation = str(value.get("citation_unit") or citation_unit)
            unit_id = canonical_unit_id(document_id, value_citation, int(number))
            if unit_id in units:
                raise ExperimentValidationError("duplicate canonical evidence unit")
            page_number = value.get("page_number")
            units[unit_id] = HierarchyUnit(
                canonical_unit_id=unit_id,
                document_id=document_id,
                course=str(value.get("course") or document.get("course") or ""),
                filename=str(document.get("filename") or ""),
                file_type=str(document.get("file_type") or ""),
                citation_unit=value_citation,
                unit_number=int(number),
                page_number=(int(page_number) if isinstance(page_number, int) else None),
                text=str(value.get("text") or ""),
                canonical_sha256=str(value.get("canonical_sha256") or ""),
                source_sha256=str(value.get("source_sha256") or ""),
                original_filename=(str(value["original_filename"]) if value.get("original_filename") else None),
                original_extension=(str(value["original_extension"]) if value.get("original_extension") else None),
                normalization_status=str(value.get("normalization_status") or "native"),
            )
            ids.append(unit_id)
        ordered[(document_id, citation_unit)] = ids

    chunks: dict[str, dict[str, Any]] = {}
    chunks_by_unit: dict[str, list[str]] = {}
    for document in chunk_documents:
        values = document.get("chunks")
        if not isinstance(values, list):
            raise ExperimentValidationError("chunk document has no chunks")
        for value in values:
            chunk_id = str(value.get("chunk_id") or "")
            if not chunk_id or chunk_id in chunks:
                raise ExperimentValidationError("missing or duplicate chunk ID")
            unit_id = unit_id_from_mapping(value)
            if unit_id not in units:
                raise ExperimentValidationError("chunk has no canonical extracted parent")
            safe = dict(value)
            safe["canonical_unit_id"] = unit_id
            chunks[chunk_id] = safe
            chunks_by_unit.setdefault(unit_id, []).append(chunk_id)

    for unit_id, chunk_ids in chunks_by_unit.items():
        chunk_ids.sort(key=lambda value: int(chunks[value].get("chunk_index") or 0))
        if not units[unit_id].text.strip():
            raise ExperimentValidationError("indexed chunk maps to an empty parent unit")
    return HierarchyCatalog(units, chunks, chunks_by_unit, ordered)


def route_for_case(expected_courses: Sequence[str]) -> dict[str, Any]:
    """Return the immutable production-equivalent embedding route."""

    if list(expected_courses) == [ARABIC_COURSE]:
        return {
            "embedding_model": ARABIC_MODEL,
            "collection_name": ARABIC_COLLECTION,
            "vector_dimension": ARABIC_DIMENSION,
            "query_prefix": "",
            "course_filter": ARABIC_COURSE,
            "route_status": "active_course_specific_embedding",
        }
    return {
        "embedding_model": NOMIC_MODEL,
        "collection_name": NOMIC_COLLECTION,
        "vector_dimension": NOMIC_DIMENSION,
        "query_prefix": "search_query: ",
        "course_filter": expected_courses[0] if len(expected_courses) == 1 else None,
        "route_status": "active_promoted_corpus_v2",
    }


def _tokens(value: str) -> set[str]:
    return {token.casefold() for token in _TOKEN_RE.findall(value) if len(token) > 1}


def _course_matches(value: Any, expected_courses: set[str]) -> bool:
    cleaned = " ".join(str(value or "").strip().split()).casefold()
    return cleaned in {
        " ".join(str(course).strip().split()).casefold()
        for course in expected_courses
    }


def _coverage(text: str, fact: str) -> float:
    fact_tokens = _tokens(fact)
    if not fact_tokens:
        return 0.0
    return len(_tokens(text) & fact_tokens) / len(fact_tokens)


def fact_unit_map(case: Mapping[str, Any]) -> list[set[str]]:
    result: list[set[str]] = []
    for mapping in case.get("fact_to_evidence_mappings") or []:
        units = {
            unit_id_from_mapping(unit)
            for unit in mapping.get("evidence_units") or []
        }
        if not units:
            raise ExperimentValidationError("required fact has no evidence mapping")
        result.append(units)
    if not result:
        raise ExperimentValidationError("case has no fact-to-evidence mappings")
    return result


def _make_dense_item(
    match: Mapping[str, Any],
    catalog: HierarchyCatalog,
) -> dict[str, Any]:
    chunk_id = str(match.get("chunk_id") or "")
    parent = catalog.parent_for_chunk(chunk_id)
    local_chunk = catalog.chunks[chunk_id]
    for key in ("document_id", "citation_unit", "unit_number", "course"):
        expected = local_chunk.get(key)
        actual = match.get(key)
        if expected != actual:
            raise ExperimentValidationError("Qdrant payload disagrees with frozen chunk metadata")
    is_parent = catalog.is_complete_parent_chunk(chunk_id)
    text = parent.text if is_parent else str(match.get("text") or "")
    return {
        "canonical_unit_id": parent.canonical_unit_id,
        "document_id": parent.document_id,
        "course": parent.course,
        "filename": parent.filename,
        "file_type": parent.file_type,
        "citation_unit": parent.citation_unit,
        "unit_number": parent.unit_number,
        "page_number": parent.page_number,
        "chunk_id": chunk_id,
        "content_mode": "complete_parent" if is_parent else "dense_child",
        "_text": text,
        "character_count": len(text),
        "estimated_tokens": math.ceil(len(text) / ESTIMATED_CHARACTERS_PER_TOKEN),
        "provenance": ["seed"],
        "score": float(match.get("score") or 0.0),
        "citation_valid": True,
    }


def collapse_dense_ranking(
    matches: Sequence[Mapping[str, Any]],
    catalog: HierarchyCatalog,
) -> tuple[list[dict[str, Any]], int]:
    """Preserve dense order while retaining one seed per authoritative unit."""

    results: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    for match in matches:
        item = _make_dense_item(match, catalog)
        unit_id = str(item["canonical_unit_id"])
        if unit_id in seen:
            duplicates += 1
            continue
        seen.add(unit_id)
        results.append(item)
    return results, duplicates


def _budget_total(items: Iterable[Mapping[str, Any]]) -> int:
    return sum(int(item["character_count"]) for item in items)


def build_arms(
    dense_ranking: Sequence[dict[str, Any]],
    catalog: HierarchyCatalog,
    *,
    max_units: int = MAX_UNIQUE_UNITS,
    max_characters: int = MAX_CONTEXT_CHARACTERS,
    allow_exhaustive_fewer_than_five: bool = False,
) -> dict[str, Any]:
    if not dense_ranking:
        raise ExperimentValidationError("deep ranking contains no authoritative units")
    if len(dense_ranking) < BASELINE_SEED_COUNT and not allow_exhaustive_fewer_than_five:
        raise ExperimentValidationError("deep ranking contains fewer than five unique units")
    baseline_count = min(BASELINE_SEED_COUNT, len(dense_ranking))
    baseline = [dict(item) for item in dense_ranking[:baseline_count]]
    if _budget_total(baseline) > max_characters:
        raise ExperimentValidationError("the unchanged five-seed baseline exceeds the context budget")

    candidate = [dict(item) for item in baseline]
    rejected: list[dict[str, str]] = []
    parent_additions = 0
    parent_no_ops = 0
    deduplicated = 0

    # Upgrade smaller seed chunks in place.  The canonical citation remains the
    # same, so the parent merge is a content replacement rather than a second
    # duplicate citation unit.
    for item in candidate:
        if item["content_mode"] == "complete_parent":
            parent_no_ops += 1
            continue
        parent = catalog.units[str(item["canonical_unit_id"])]
        delta = len(parent.text) - int(item["character_count"])
        if _budget_total(candidate) + delta > max_characters:
            rejected.append(
                {
                    "canonical_unit_id": parent.canonical_unit_id,
                    "provenance": f"parent_of:{item['chunk_id']}",
                    "reason": "character_budget",
                }
            )
            continue
        item["_text"] = parent.text
        item["content_mode"] = "complete_parent"
        item["character_count"] = len(parent.text)
        item["estimated_tokens"] = math.ceil(
            len(parent.text) / ESTIMATED_CHARACTERS_PER_TOKEN
        )
        item["provenance"] = [
            *item["provenance"],
            f"parent_of:{item['chunk_id']}",
        ]
        parent_additions += 1

    existing = {str(item["canonical_unit_id"]): item for item in candidate}
    neighbor_counts = {"previous": 0, "next": 0}
    for seed in baseline:
        for offset, label in ((-1, "previous"), (1, "next")):
            neighbor = catalog.neighbor(str(seed["canonical_unit_id"]), offset)
            if neighbor is None or not neighbor.text.strip():
                continue
            provenance = f"{label}_neighbor_of:{seed['chunk_id']}"
            if neighbor.canonical_unit_id in existing:
                existing[neighbor.canonical_unit_id]["provenance"].append(provenance)
                deduplicated += 1
                continue
            if len(candidate) >= max_units:
                rejected.append(
                    {
                        "canonical_unit_id": neighbor.canonical_unit_id,
                        "provenance": provenance,
                        "reason": "unit_budget",
                    }
                )
                continue
            if _budget_total(candidate) + len(neighbor.text) > max_characters:
                rejected.append(
                    {
                        "canonical_unit_id": neighbor.canonical_unit_id,
                        "provenance": provenance,
                        "reason": "character_budget",
                    }
                )
                continue
            entry = {
                **neighbor.safe_metadata(),
                "chunk_id": None,
                "content_mode": "complete_parent",
                "_text": neighbor.text,
                "estimated_tokens": math.ceil(
                    len(neighbor.text) / ESTIMATED_CHARACTERS_PER_TOKEN
                ),
                "provenance": [provenance],
                "score": None,
                "citation_valid": True,
            }
            candidate.append(entry)
            existing[neighbor.canonical_unit_id] = entry
            neighbor_counts[label] += 1

    control: list[dict[str, Any]] = []
    control_rejected: list[dict[str, str]] = []
    target_units = min(len(candidate), max_units)
    for item in dense_ranking:
        if len(control) >= target_units:
            break
        if _budget_total(control) + int(item["character_count"]) > max_characters:
            control_rejected.append(
                {
                    "canonical_unit_id": str(item["canonical_unit_id"]),
                    "provenance": "dense_continuation",
                    "reason": "character_budget",
                }
            )
            continue
        clone = dict(item)
        clone["provenance"] = ["dense_continuation"]
        control.append(clone)

    return {
        "baseline": baseline,
        "dense_budget_control": control,
        "parent_neighbor_candidate": candidate,
        "construction": {
            "parent_additions": parent_additions,
            "parent_no_ops": parent_no_ops,
            "previous_neighbor_additions": neighbor_counts["previous"],
            "next_neighbor_additions": neighbor_counts["next"],
            "deduplicated_units": deduplicated,
            "candidate_budget_rejections": rejected,
            "control_budget_rejections": control_rejected,
            "max_unique_units": max_units,
            "max_characters": max_characters,
        },
    }


def classify_arm(
    *,
    case: Mapping[str, Any],
    items: Sequence[dict[str, Any]],
    audited_chunk_labels: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Classify context with frozen mappings plus conservative text signals."""

    mappings = list(case.get("fact_to_evidence_mappings") or [])
    mapped_units = fact_unit_map(case)
    audit = audited_chunk_labels or {}
    covered: set[int] = set()
    public_items: list[dict[str, Any]] = []
    expected_courses = set(case.get("expected_courses") or [])
    for item in items:
        unit_id = str(item["canonical_unit_id"])
        text = str(item.get("_text") or "")
        chunk_label = audit.get(str(item.get("chunk_id") or ""))
        item_covered: list[int] = []
        for index, (mapping, allowed_units) in enumerate(zip(mappings, mapped_units, strict=True)):
            if unit_id not in allowed_units:
                continue
            if item.get("content_mode") == "complete_parent":
                item_covered.append(index)
            elif chunk_label == "required" or _coverage(
                text, str(mapping.get("required_fact") or "")
            ) >= 0.30:
                item_covered.append(index)
        covered.update(item_covered)
        if item_covered:
            label = "required"
        elif chunk_label in {"required", "supporting"}:
            label = "supporting"
        elif unit_id in set().union(*mapped_units):
            label = "supporting"
        else:
            fact_overlap = max(
                (
                    _coverage(text, str(mapping.get("required_fact") or ""))
                    for mapping in mappings
                ),
                default=0.0,
            )
            answer_overlap = _coverage(text, str(case.get("concise_reference_answer") or ""))
            label = (
                "supporting"
                if _course_matches(item.get("course"), expected_courses)
                and fact_overlap >= 0.35
                and answer_overlap >= 0.15
                else "irrelevant"
            )
        public_items.append(
            {
                key: value
                for key, value in item.items()
                if key != "_text"
            }
            | {
                "classification": label,
                "covered_fact_indexes": item_covered,
            }
        )
    labels = Counter(item["classification"] for item in public_items)
    return {
        "items": public_items,
        "required_fact_count": len(mappings),
        "covered_fact_indexes": sorted(covered),
        "required_fact_coverage": len(covered) / len(mappings),
        "complete_evidence": len(covered) == len(mappings),
        "label_counts": {
            label: labels.get(label, 0)
            for label in ("required", "supporting", "irrelevant")
        },
        "unit_count": len(public_items),
        "character_count": sum(int(item["character_count"]) for item in public_items),
        "estimated_tokens": sum(int(item["estimated_tokens"]) for item in public_items),
        "cross_course_leakage": sum(
            not _course_matches(item.get("course"), expected_courses)
            for item in public_items
        ),
        "citation_provenance_valid": all(
            bool(item.get("citation_valid")) for item in public_items
        ),
    }


def ranking_metrics(case: Mapping[str, Any], ranking: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    required = {unit_id_from_mapping(unit) for unit in case.get("required_units") or []}
    top_five = list(ranking[:5])
    top_ten = list(ranking[:10])
    hits = [str(item["canonical_unit_id"]) in required for item in top_ten]
    hit_count = sum(hits[:5])
    first_rank = next((index for index, hit in enumerate(hits, start=1) if hit), None)
    dcg = sum((1 / math.log2(index + 1)) for index, hit in enumerate(hits[:5], 1) if hit)
    ideal = sum(1 / math.log2(index + 1) for index in range(1, min(5, len(required)) + 1))
    expected_courses = set(case.get("expected_courses") or [])
    wrong_course = sum(
        not _course_matches(item.get("course"), expected_courses)
        for item in top_five
    )
    return {
        "precision_at_5": hit_count / 5,
        "recall_at_5": hit_count / len(required),
        "mrr_at_10": 1 / first_rank if first_rank else 0.0,
        "ndcg_at_5": dcg / ideal if ideal else 0.0,
        "complete_evidence_at_5": required.issubset(
            {str(item["canonical_unit_id"]) for item in top_five}
        ),
        "course_purity_at_5": (len(top_five) - wrong_course) / len(top_five),
        "wrong_course_results_at_5": wrong_course,
        "first_required_rank": first_rank,
    }


def percentile(values: Sequence[float], percentage: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentage * len(ordered)) - 1)
    return float(ordered[index])


def aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"query_count": 0}
    ranking_names = (
        "precision_at_5",
        "recall_at_5",
        "mrr_at_10",
        "ndcg_at_5",
        "course_purity_at_5",
    )
    result: dict[str, Any] = {
        "query_count": len(rows),
        "ranking": {
            name: statistics.fmean(float(row["ranking_metrics"][name]) for row in rows)
            for name in ranking_names
        },
    }
    result["ranking"].update(
        {
            "complete_evidence_cases_at_5": sum(
                bool(row["ranking_metrics"]["complete_evidence_at_5"]) for row in rows
            ),
            "complete_evidence_rate_at_5": statistics.fmean(
                bool(row["ranking_metrics"]["complete_evidence_at_5"]) for row in rows
            ),
            "wrong_course_results_at_5": sum(
                int(row["ranking_metrics"]["wrong_course_results_at_5"]) for row in rows
            ),
        }
    )
    arms: dict[str, Any] = {}
    for arm_name in ("baseline", "dense_budget_control", "parent_neighbor_candidate"):
        values = [row["arms"][arm_name] for row in rows]
        total_items = sum(int(value["unit_count"]) for value in values)
        label_counts = Counter()
        for value in values:
            label_counts.update(value["label_counts"])
        chars = [float(value["character_count"]) for value in values]
        tokens = [float(value["estimated_tokens"]) for value in values]
        units = [float(value["unit_count"]) for value in values]
        useful = label_counts["required"] + label_counts["supporting"]
        arms[arm_name] = {
            "required_fact_coverage": statistics.fmean(
                float(value["required_fact_coverage"]) for value in values
            ),
            "complete_evidence_cases": sum(bool(value["complete_evidence"]) for value in values),
            "complete_evidence_rate": statistics.fmean(
                bool(value["complete_evidence"]) for value in values
            ),
            "useful_context_rate": useful / total_items if total_items else 0.0,
            "context_precision": useful / total_items if total_items else 0.0,
            "label_counts": {
                label: label_counts[label]
                for label in ("required", "supporting", "irrelevant")
            },
            "unit_count": {
                "mean": statistics.fmean(units),
                "median": statistics.median(units),
                "p95": percentile(units, 0.95),
            },
            "character_count": {
                "mean": statistics.fmean(chars),
                "median": statistics.median(chars),
                "p95": percentile(chars, 0.95),
            },
            "estimated_tokens": {
                "mean": statistics.fmean(tokens),
                "median": statistics.median(tokens),
                "p95": percentile(tokens, 0.95),
            },
            "cross_course_leakage": sum(int(value["cross_course_leakage"]) for value in values),
            "citation_provenance_validity": statistics.fmean(
                bool(value["citation_provenance_valid"]) for value in values
            ),
        }
    result["arms"] = arms
    retrieval = [float(row["latency_ms"]["retrieval"]) for row in rows]
    expansion = [float(row["latency_ms"]["expansion"]) for row in rows]
    total = [float(row["latency_ms"]["total"]) for row in rows]
    result["latency_ms"] = {
        "retrieval_mean": statistics.fmean(retrieval),
        "retrieval_p95": percentile(retrieval, 0.95),
        "expansion_mean": statistics.fmean(expansion),
        "expansion_p95": percentile(expansion, 0.95),
        "total_mean": statistics.fmean(total),
        "total_p95": percentile(total, 0.95),
    }
    construction = Counter()
    rejected = Counter()
    for row in rows:
        current = row["construction"]
        for key in (
            "parent_additions",
            "parent_no_ops",
            "previous_neighbor_additions",
            "next_neighbor_additions",
            "deduplicated_units",
            "cross_document_leakage",
        ):
            construction[key] += int(current[key])
        for value in current["candidate_budget_rejections"]:
            rejected[str(value["reason"])] += 1
    result["candidate_construction"] = {
        **dict(construction),
        "budget_rejections": dict(sorted(rejected.items())),
    }
    return result


def comparison_counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    changed: list[dict[str, Any]] = []
    for row in rows:
        baseline = row["arms"]["baseline"]
        candidate = row["arms"]["parent_neighbor_candidate"]
        delta = float(candidate["required_fact_coverage"]) - float(
            baseline["required_fact_coverage"]
        )
        status = "improved" if delta > 1e-12 else "worsened" if delta < -1e-12 else "unchanged"
        counts[status] += 1
        if status != "unchanged":
            changed.append(
                {
                    "query_id": row["query_id"],
                    "status": status,
                    "required_fact_coverage_delta": delta,
                    "complete_evidence_changed": (
                        bool(baseline["complete_evidence"])
                        != bool(candidate["complete_evidence"])
                    ),
                    "candidate_added_required_units": [
                        {
                            "canonical_unit_id": item["canonical_unit_id"],
                            "provenance": item["provenance"],
                            "covered_fact_indexes": item["covered_fact_indexes"],
                        }
                        for item in candidate["items"]
                        if item["covered_fact_indexes"]
                        and item["canonical_unit_id"]
                        not in {
                            baseline_item["canonical_unit_id"]
                            for baseline_item in baseline["items"]
                            if baseline_item["covered_fact_indexes"]
                        }
                    ],
                }
            )
    return {**{key: counts[key] for key in ("improved", "worsened", "unchanged")}, "changed_cases": changed}


def evaluate_gates(
    rows: Sequence[Mapping[str, Any]],
    aggregate: Mapping[str, Any],
) -> dict[str, Any]:
    arms = aggregate["arms"]
    baseline = arms["baseline"]
    control = arms["dense_budget_control"]
    candidate = arms["parent_neighbor_candidate"]
    baseline_complete = int(baseline["complete_evidence_cases"])
    candidate_complete = int(candidate["complete_evidence_cases"])
    complete_delta = candidate_complete - baseline_complete
    rate_delta = float(candidate["complete_evidence_rate"]) - float(
        baseline["complete_evidence_rate"]
    )
    within = [row for row in rows if row["source_scope"] == "within_course_multi_document"]
    within_improvements = sum(
        row["arms"]["parent_neighbor_candidate"]["required_fact_coverage"]
        > row["arms"]["baseline"]["required_fact_coverage"]
        for row in within
    )
    within_regressions = sum(
        row["arms"]["parent_neighbor_candidate"]["required_fact_coverage"]
        < row["arms"]["baseline"]["required_fact_coverage"]
        for row in within
    )
    single_regressions = sum(
        row["arms"]["baseline"]["complete_evidence"]
        and not row["arms"]["parent_neighbor_candidate"]["complete_evidence"]
        for row in rows
        if row["source_scope"] == "single_source"
    )
    gates = [
        ("complete_evidence_gain", complete_delta >= 3 or rate_delta >= 0.05, {"case_delta": complete_delta, "rate_delta": rate_delta}),
        ("beats_dense_budget_control", candidate_complete > int(control["complete_evidence_cases"]) or float(candidate["required_fact_coverage"]) > float(control["required_fact_coverage"]), {"candidate_complete": candidate_complete, "control_complete": int(control["complete_evidence_cases"]), "candidate_coverage": candidate["required_fact_coverage"], "control_coverage": control["required_fact_coverage"]}),
        ("within_course_multi_document_improvement_without_regression", within_improvements >= 1 and within_regressions == 0, {"improved_cases": within_improvements, "regressed_cases": within_regressions}),
        ("no_single_source_complete_evidence_regression", single_regressions == 0, {"regressed_cases": single_regressions}),
        ("course_purity_100_percent", float(aggregate["ranking"]["course_purity_at_5"]) == 1.0 and int(candidate["cross_course_leakage"]) == 0, {"ranking_course_purity": aggregate["ranking"]["course_purity_at_5"], "candidate_wrong_course_units": candidate["cross_course_leakage"]}),
        ("cross_course_leakage_zero", int(candidate["cross_course_leakage"]) == 0, {"leaked_units": candidate["cross_course_leakage"]}),
        ("useful_context_rate_drop_within_five_points", float(candidate["useful_context_rate"]) >= float(baseline["useful_context_rate"]) - 0.05, {"delta": float(candidate["useful_context_rate"]) - float(baseline["useful_context_rate"])}),
        ("mean_context_size_at_most_twice_baseline", float(candidate["character_count"]["mean"]) <= 2 * float(baseline["character_count"]["mean"]), {"candidate_mean_characters": candidate["character_count"]["mean"], "baseline_mean_characters": baseline["character_count"]["mean"], "ratio": float(candidate["character_count"]["mean"]) / max(1.0, float(baseline["character_count"]["mean"]))}),
        ("mean_expansion_latency_below_500_ms", float(aggregate["latency_ms"]["expansion_mean"]) < 500.0, {"mean_expansion_latency_ms": aggregate["latency_ms"]["expansion_mean"]}),
        ("citation_provenance_100_percent", float(candidate["citation_provenance_validity"]) == 1.0, {"validity": candidate["citation_provenance_validity"]}),
    ]
    records = [{"gate": name, "passed": passed, "observed": observed} for name, passed, observed in gates]
    return {
        "gates": records,
        "all_mandatory_gates_passed": all(item["passed"] for item in records),
        "decision": "PASS_FOR_GENERATION_EVALUATION" if all(item["passed"] for item in records) else "REJECT",
    }
