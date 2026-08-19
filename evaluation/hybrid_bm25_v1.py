"""Deterministic evaluation-only BM25 and RRF primitives for Hybrid V1."""

from __future__ import annotations

import math
import re
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from rank_bm25 import BM25Okapi

from evaluation.parent_neighbor_expansion_v1 import (
    HierarchyCatalog,
    canonical_unit_id,
    percentile,
    unit_id_from_mapping,
)


SCHEMA_VERSION = "coursepilot-hybrid-bm25-v1"
DENSE_CANDIDATE_LIMIT = 20
BM25_CANDIDATE_LIMIT = 20
FINAL_TOP_K = 5
RRF_CONSTANT = 60
BM25_K1 = 1.5
BM25_B = 0.75
BM25_EPSILON = 0.25

_ARABIC_TATWEEL = "\u0640"
_ARABIC_PUNCTUATION = str.maketrans({"،": " ", "؛": " ", "؟": " "})
_TOKEN_RE = re.compile(
    r"[^\W_]+(?:[._:/-][^\W_]+)*|[=<>+\-*/^]+",
    flags=re.UNICODE,
)


class HybridValidationError(ValueError):
    """Raised when a frozen hybrid-evaluation invariant fails."""


def normalize_lexical_text(value: str) -> str:
    """Apply bounded multilingual normalization without stemming or translation."""

    normalized = unicodedata.normalize("NFKC", value).casefold()
    # Tatweel is an intra-word elongation mark, so removing it must not split
    # the surrounding Arabic token.
    normalized = normalized.replace(_ARABIC_TATWEEL, "")
    normalized = normalized.translate(_ARABIC_PUNCTUATION)
    normalized = "".join(
        character
        for character in normalized
        if not unicodedata.category(character).startswith("M")
    )
    return " ".join(normalized.split())


def lexical_tokens(value: str) -> list[str]:
    return _TOKEN_RE.findall(normalize_lexical_text(value))


def normalized_course(value: Any) -> str:
    return " ".join(str(value or "").strip().split()).casefold()


@dataclass(frozen=True)
class BM25Document:
    canonical_unit_id: str
    document_id: str
    course: str
    filename: str
    file_type: str
    citation_unit: str
    unit_number: int
    page_number: int | None
    text: str
    content_sha256: str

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
            "content_sha256": self.content_sha256,
            "character_count": len(self.text),
            "token_count": len(lexical_tokens(self.text)),
        }


@dataclass(frozen=True)
class CanonicalBM25Index:
    documents: tuple[BM25Document, ...]
    tokenized_documents: tuple[tuple[str, ...], ...]
    scorer: BM25Okapi

    @classmethod
    def from_catalog(cls, catalog: HierarchyCatalog) -> "CanonicalBM25Index":
        documents: list[BM25Document] = []
        tokenized: list[tuple[str, ...]] = []
        for unit_id in sorted(catalog.chunks_by_unit):
            unit = catalog.units[unit_id]
            if not unit.text.strip():
                raise HybridValidationError("eligible BM25 unit contains no text")
            tokens = tuple(lexical_tokens(unit.text))
            if not tokens:
                raise HybridValidationError("eligible BM25 unit contains no lexical tokens")
            import hashlib

            documents.append(
                BM25Document(
                    canonical_unit_id=unit.canonical_unit_id,
                    document_id=unit.document_id,
                    course=unit.course,
                    filename=unit.filename,
                    file_type=unit.file_type,
                    citation_unit=unit.citation_unit,
                    unit_number=unit.unit_number,
                    page_number=unit.page_number,
                    text=unit.text,
                    content_sha256=hashlib.sha256(unit.text.encode("utf-8")).hexdigest(),
                )
            )
            tokenized.append(tokens)
        scorer = BM25Okapi(
            tokenized,
            k1=BM25_K1,
            b=BM25_B,
            epsilon=BM25_EPSILON,
        )
        return cls(tuple(documents), tuple(tokenized), scorer)

    def search(
        self,
        query: str,
        *,
        limit: int = BM25_CANDIDATE_LIMIT,
        course_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        tokens = lexical_tokens(query)
        if not tokens:
            return []
        scores = self.scorer.get_scores(tokens)
        expected_course = normalized_course(course_filter) if course_filter else None
        candidates = [
            (float(score), document)
            for score, document in zip(scores, self.documents, strict=True)
            if float(score) > 0
            and (
                expected_course is None
                or normalized_course(document.course) == expected_course
            )
        ]
        candidates.sort(
            key=lambda item: (-item[0], item[1].canonical_unit_id)
        )
        return [
            {
                **document.safe_metadata(),
                "score": score,
                "bm25_rank": rank,
                "retrieval_sources": ["bm25"],
                "citation_valid": True,
            }
            for rank, (score, document) in enumerate(candidates[:limit], start=1)
        ]


def dense_unit_ranking(
    matches: Sequence[Mapping[str, Any]],
    catalog: HierarchyCatalog,
    *,
    limit: int = DENSE_CANDIDATE_LIMIT,
) -> tuple[list[dict[str, Any]], int]:
    """Collapse raw chunk hits to their first-ranked canonical unit."""

    result: list[dict[str, Any]] = []
    seen: set[str] = set()
    duplicates = 0
    for match in matches:
        chunk_id = str(match.get("chunk_id") or "")
        parent = catalog.parent_for_chunk(chunk_id)
        if parent.canonical_unit_id in seen:
            duplicates += 1
            continue
        seen.add(parent.canonical_unit_id)
        result.append(
            {
                **parent.safe_metadata(),
                "chunk_id": chunk_id,
                "score": float(match.get("score") or 0.0),
                "dense_rank": len(result) + 1,
                "retrieval_sources": ["dense"],
                "citation_valid": True,
            }
        )
        if len(result) == limit:
            break
    return result, duplicates


def reciprocal_rank_fusion(
    dense: Sequence[Mapping[str, Any]],
    bm25: Sequence[Mapping[str, Any]],
    *,
    rrf_constant: int = RRF_CONSTANT,
    limit: int = DENSE_CANDIDATE_LIMIT,
) -> list[dict[str, Any]]:
    if rrf_constant < 1 or limit < 1:
        raise HybridValidationError("RRF constant and limit must be positive")
    entries: dict[str, dict[str, Any]] = {}
    for source, ranking in (("dense", dense), ("bm25", bm25)):
        seen: set[str] = set()
        for rank, item in enumerate(ranking, start=1):
            unit_id = str(item.get("canonical_unit_id") or "")
            if not unit_id or unit_id in seen:
                continue
            seen.add(unit_id)
            entry = entries.setdefault(
                unit_id,
                {
                    "metadata": dict(item),
                    "dense_rank": None,
                    "bm25_rank": None,
                    "rrf_score": 0.0,
                    "retrieval_sources": [],
                },
            )
            # Prefer BM25's complete canonical-unit metadata when both sources
            # retrieve the same unit; no text is persisted in either case.
            if source == "bm25":
                entry["metadata"] = dict(item)
            entry[f"{source}_rank"] = rank
            entry["rrf_score"] += 1.0 / (rrf_constant + rank)
            entry["retrieval_sources"].append(source)
    ordered = sorted(
        entries.items(),
        key=lambda pair: (
            -float(pair[1]["rrf_score"]),
            min(
                rank
                for rank in (
                    pair[1]["dense_rank"],
                    pair[1]["bm25_rank"],
                )
                if rank is not None
            ),
            pair[1]["dense_rank"] if pair[1]["dense_rank"] is not None else 10**9,
            pair[1]["bm25_rank"] if pair[1]["bm25_rank"] is not None else 10**9,
            pair[0],
        ),
    )
    return [
        {
            **entry["metadata"],
            "canonical_unit_id": unit_id,
            "dense_rank": entry["dense_rank"],
            "bm25_rank": entry["bm25_rank"],
            "rrf_score": entry["rrf_score"],
            "retrieval_sources": entry["retrieval_sources"],
            "citation_valid": True,
        }
        for unit_id, entry in ordered[:limit]
    ]


def required_units(case: Mapping[str, Any]) -> set[str]:
    values = {unit_id_from_mapping(unit) for unit in case.get("required_units") or []}
    if not values:
        raise HybridValidationError("case has no required units")
    return values


def fact_unit_sets(case: Mapping[str, Any]) -> list[set[str]]:
    result = [
        {unit_id_from_mapping(unit) for unit in mapping.get("evidence_units") or []}
        for mapping in case.get("fact_to_evidence_mappings") or []
    ]
    if not result or any(not values for values in result):
        raise HybridValidationError("case has incomplete fact-to-evidence mappings")
    return result


def classify_ranking(
    *,
    case: Mapping[str, Any],
    ranking: Sequence[Mapping[str, Any]],
    audited_unit_labels: Mapping[str, str],
) -> dict[str, Any]:
    gold = required_units(case)
    facts = fact_unit_sets(case)
    expected_courses = {normalized_course(value) for value in case["expected_courses"]}
    items: list[dict[str, Any]] = []
    covered: set[int] = set()
    for item in ranking[:FINAL_TOP_K]:
        unit_id = str(item["canonical_unit_id"])
        item_facts = [index for index, units in enumerate(facts) if unit_id in units]
        covered.update(item_facts)
        if unit_id in gold:
            label = "required"
        elif audited_unit_labels.get(unit_id) in {"required", "supporting"}:
            # Non-gold content audited as useful remains supporting; only the
            # corrected fact mappings define required evidence.
            label = "supporting"
        else:
            label = "irrelevant"
        items.append(
            {
                **dict(item),
                "classification": label,
                "covered_fact_indexes": item_facts,
            }
        )
    labels = Counter(item["classification"] for item in items)
    wrong_course = sum(
        normalized_course(item.get("course")) not in expected_courses
        for item in items
    )
    return {
        "items": items,
        "returned_count": len(items),
        "required_result_count": labels["required"],
        "supporting_result_count": labels["supporting"],
        "irrelevant_result_count": labels["irrelevant"],
        "useful_context_rate_at_5": (
            (labels["required"] + labels["supporting"]) / FINAL_TOP_K
        ),
        "required_fact_coverage": len(covered) / len(facts),
        "covered_fact_indexes": sorted(covered),
        "complete_evidence": len(covered) == len(facts),
        "course_purity": (
            (len(items) - wrong_course) / len(items) if items else 1.0
        ),
        "cross_course_leakage": wrong_course,
        "citation_provenance_valid": all(
            bool(item.get("citation_valid"))
            and item.get("document_id")
            and item.get("citation_unit") in {"page", "slide", "section"}
            and isinstance(item.get("unit_number"), int)
            for item in items
        ),
    }


def arm_metrics(
    *,
    case: Mapping[str, Any],
    ranking: Sequence[Mapping[str, Any]],
    classified: Mapping[str, Any],
) -> dict[str, Any]:
    gold = required_units(case)
    top_ten = list(ranking[:10])
    hits = [str(item["canonical_unit_id"]) in gold for item in top_ten]
    hits_at_five = sum(hits[:5])
    first_rank = next((rank for rank, hit in enumerate(hits, start=1) if hit), None)
    dcg = sum(
        1 / math.log2(rank + 1)
        for rank, hit in enumerate(hits[:5], start=1)
        if hit
    )
    ideal = sum(
        1 / math.log2(rank + 1)
        for rank in range(1, min(FINAL_TOP_K, len(gold)) + 1)
    )
    return {
        "precision_at_5": hits_at_five / FINAL_TOP_K,
        "recall_at_5": hits_at_five / len(gold),
        "mrr_at_10": 1 / first_rank if first_rank else 0.0,
        "ndcg_at_5": dcg / ideal if ideal else 0.0,
        "complete_evidence_success": bool(classified["complete_evidence"]),
        "required_fact_coverage": classified["required_fact_coverage"],
        "useful_context_rate_at_5": classified["useful_context_rate_at_5"],
        "required_result_count": classified["required_result_count"],
        "supporting_result_count": classified["supporting_result_count"],
        "irrelevant_result_count": classified["irrelevant_result_count"],
        "course_purity": classified["course_purity"],
        "cross_course_leakage": classified["cross_course_leakage"],
        "citation_provenance_valid": classified["citation_provenance_valid"],
        "first_required_rank": first_rank,
    }


def aggregate_arm(rows: Sequence[Mapping[str, Any]], arm: str) -> dict[str, Any]:
    if not rows:
        return {"query_count": 0}
    metric_names = (
        "precision_at_5",
        "recall_at_5",
        "mrr_at_10",
        "ndcg_at_5",
        "required_fact_coverage",
        "useful_context_rate_at_5",
        "course_purity",
    )
    latency = [float(row["latency_ms"][arm]) for row in rows]
    metrics = {
        name: statistics.fmean(float(row["arms"][arm]["metrics"][name]) for row in rows)
        for name in metric_names
    }
    metrics.update(
        {
            "query_count": len(rows),
            "complete_evidence_cases": sum(
                bool(row["arms"][arm]["metrics"]["complete_evidence_success"])
                for row in rows
            ),
            "complete_evidence_rate": statistics.fmean(
                bool(row["arms"][arm]["metrics"]["complete_evidence_success"])
                for row in rows
            ),
            "required_result_count": sum(
                int(row["arms"][arm]["metrics"]["required_result_count"])
                for row in rows
            ),
            "supporting_result_count": sum(
                int(row["arms"][arm]["metrics"]["supporting_result_count"])
                for row in rows
            ),
            "irrelevant_result_count": sum(
                int(row["arms"][arm]["metrics"]["irrelevant_result_count"])
                for row in rows
            ),
            "cross_course_leakage": sum(
                int(row["arms"][arm]["metrics"]["cross_course_leakage"])
                for row in rows
            ),
            "citation_provenance_validity": statistics.fmean(
                bool(row["arms"][arm]["metrics"]["citation_provenance_valid"])
                for row in rows
            ),
            "latency_ms": {
                "mean": statistics.fmean(latency),
                "median": statistics.median(latency),
                "p95": percentile(latency, 0.95),
            },
        }
    )
    return metrics


def aggregate_rows(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "query_count": len(rows),
        "dense": aggregate_arm(rows, "dense"),
        "bm25": aggregate_arm(rows, "bm25"),
        "hybrid": aggregate_arm(rows, "hybrid"),
    }


def compare_hybrid(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter()
    changed: list[dict[str, Any]] = []
    contributions = Counter()
    for row in rows:
        dense = row["arms"]["dense"]
        bm25 = row["arms"]["bm25"]
        hybrid = row["arms"]["hybrid"]
        dense_coverage = float(dense["metrics"]["required_fact_coverage"])
        hybrid_coverage = float(hybrid["metrics"]["required_fact_coverage"])
        status = (
            "improved"
            if hybrid_coverage > dense_coverage
            else "worsened"
            if hybrid_coverage < dense_coverage
            else "unchanged"
        )
        counts[status] += 1
        dense_top = {item["canonical_unit_id"] for item in dense["ranking"][:5]}
        hybrid_top = {item["canonical_unit_id"] for item in hybrid["ranking"][:5]}
        dense_twenty = {item["canonical_unit_id"] for item in dense["ranking"]}
        bm25_twenty = {item["canonical_unit_id"] for item in bm25["ranking"]}
        contributions["dense_only_top20"] += len(dense_twenty - bm25_twenty)
        contributions["bm25_only_top20"] += len(bm25_twenty - dense_twenty)
        contributions["shared_top20"] += len(dense_twenty & bm25_twenty)
        gold = required_units(row["case_contract"])
        supporting = {
            item["canonical_unit_id"]
            for item in hybrid["classified"]["items"]
            if item["classification"] == "supporting"
        }
        dense_supporting = {
            item["canonical_unit_id"]
            for item in dense["classified"]["items"]
            if item["classification"] == "supporting"
        }
        contributions["required_units_added_by_hybrid"] += len((hybrid_top - dense_top) & gold)
        contributions["required_units_dropped_by_hybrid"] += len((dense_top - hybrid_top) & gold)
        contributions["supporting_units_added_by_hybrid"] += len(supporting - dense_supporting)
        contributions["supporting_units_dropped_by_hybrid"] += len(dense_supporting - supporting)
        hybrid_irrelevant = {
            item["canonical_unit_id"]
            for item in hybrid["classified"]["items"]
            if item["classification"] == "irrelevant"
        }
        dense_irrelevant = {
            item["canonical_unit_id"]
            for item in dense["classified"]["items"]
            if item["classification"] == "irrelevant"
        }
        contributions["irrelevant_units_added_by_hybrid"] += len(hybrid_irrelevant - dense_irrelevant)
        contributions["irrelevant_units_dropped_by_hybrid"] += len(dense_irrelevant - hybrid_irrelevant)
        if status != "unchanged":
            changed.append(
                {
                    "query_id": row["query_id"],
                    "status": status,
                    "required_fact_coverage_delta": hybrid_coverage - dense_coverage,
                    "dense_complete": dense["metrics"]["complete_evidence_success"],
                    "hybrid_complete": hybrid["metrics"]["complete_evidence_success"],
                    "required_units_added": sorted((hybrid_top - dense_top) & gold),
                    "required_units_dropped": sorted((dense_top - hybrid_top) & gold),
                }
            )
    return {
        "improved": counts["improved"],
        "worsened": counts["worsened"],
        "unchanged": counts["unchanged"],
        "changed_cases": changed,
        "contributions": dict(sorted(contributions.items())),
    }
