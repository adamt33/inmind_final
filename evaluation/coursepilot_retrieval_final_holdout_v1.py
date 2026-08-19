"""Pure blinding, validation, and scoring for Retrieval Final Holdout V1."""

from __future__ import annotations

import hashlib
import math
import random
import statistics
from collections import Counter
from typing import Any, Mapping, Sequence


SCHEMA_VERSION = "coursepilot-retrieval-final-holdout-v1-execution"
EXPECTED_QUESTIONS = 60
FINAL_K = 5
BLIND_SEED = 20260819


class FinalHoldoutValidationError(ValueError):
    """Raised when a frozen final-evaluation invariant is violated."""


def normalized_course(value: Any) -> str:
    return " ".join(str(value or "").strip().split()).casefold()


def canonical_unit_id(value: Mapping[str, Any]) -> str:
    document_id = str(value.get("document_id") or "")
    citation_unit = str(
        value.get("citation_unit") or value.get("source_citation_unit") or ""
    )
    number = value.get("authoritative_unit_number", value.get("unit_number"))
    if not document_id or not citation_unit or isinstance(number, bool):
        raise FinalHoldoutValidationError("retrieved evidence has incomplete provenance")
    try:
        unit_number = int(number)
    except (TypeError, ValueError) as exc:
        raise FinalHoldoutValidationError("retrieved evidence has invalid unit number") from exc
    if unit_number < 1:
        raise FinalHoldoutValidationError("retrieved evidence has invalid unit number")
    return f"{document_id}:{citation_unit}:{unit_number:04d}"


def evidence_key(query_id: str, value: Mapping[str, Any]) -> str:
    identity = "|".join(
        (
            query_id,
            canonical_unit_id(value),
            str(value.get("chunk_id") or ""),
        )
    )
    return hashlib.sha256(identity.encode("utf-8")).hexdigest()


def validate_population(dataset: Mapping[str, Any]) -> list[dict[str, Any]]:
    questions = dataset.get("questions")
    if not isinstance(questions, list) or len(questions) != EXPECTED_QUESTIONS:
        raise FinalHoldoutValidationError("final holdout must contain exactly 60 questions")
    ids = [str(item.get("query_id") or "") for item in questions]
    if not all(ids) or len(ids) != len(set(ids)):
        raise FinalHoldoutValidationError("final holdout IDs are missing or duplicated")
    if any(item.get("answerability") != "answerable" for item in questions):
        raise FinalHoldoutValidationError("all frozen holdout cases must remain answerable")
    return [dict(item) for item in questions]


def build_blind_packet(
    dataset: Mapping[str, Any], checkpoint: Mapping[str, Any]
) -> dict[str, Any]:
    """Hide rank, score, route, and configuration identity from the AI judge."""

    cases = validate_population(dataset)
    completed = checkpoint.get("completed_cases") or {}
    if set(completed) != {case["query_id"] for case in cases}:
        raise FinalHoldoutValidationError("retrieval checkpoint is not complete")
    blind_cases = []
    for case in cases:
        query_id = str(case["query_id"])
        row = completed[query_id]
        if row.get("status") != "success":
            candidates = []
        else:
            candidates = []
            for evidence in row.get("evidence") or []:
                text = str(evidence.get("text") or "").strip()
                if not text:
                    raise FinalHoldoutValidationError(
                        f"{query_id} contains empty retrieved evidence"
                    )
                candidates.append(
                    {
                        "evidence_key": evidence_key(query_id, evidence),
                        "course": evidence.get("course"),
                        "filename": evidence.get("filename"),
                        "document_id": evidence.get("document_id"),
                        "citation_unit": evidence.get("citation_unit"),
                        "unit_number": evidence.get("authoritative_unit_number"),
                        "candidate_text": text,
                    }
                )
            random.Random(f"{BLIND_SEED}:{query_id}").shuffle(candidates)
        blind_cases.append(
            {
                "query_id": query_id,
                "course": case["primary_course"],
                "difficulty": case["difficulty"],
                "source_scope": case["source_scope"],
                "language": case["language"],
                "visual_dependency": bool(case["visual_dependency"]),
                "question": case["question"],
                "reference_answer": case["reference_answer"],
                "required_facts": list(case["required_facts"]),
                "candidates": candidates,
            }
        )
    return {
        "schema_version": f"{SCHEMA_VERSION}-blind-context-review",
        "judge": "Codex contextual-relevance review",
        "judge_blinding": {
            "configuration_identity_hidden": True,
            "retrieval_scores_hidden": True,
            "ranks_hidden": True,
            "candidate_order_randomized": True,
            "qwen_or_external_judge_used": False,
        },
        "rubric": dataset["frozen_metric_policy"],
        "case_count": len(blind_cases),
        "cases": blind_cases,
    }


def validate_labels(
    packet: Mapping[str, Any], labels: Mapping[str, Any]
) -> dict[str, dict[str, dict[str, Any]]]:
    packet_cases = {str(case["query_id"]): case for case in packet.get("cases") or []}
    label_cases = labels.get("cases")
    if not isinstance(label_cases, list) or len(label_cases) != len(packet_cases):
        raise FinalHoldoutValidationError("contextual labels must cover every case")
    result: dict[str, dict[str, dict[str, Any]]] = {}
    for row in label_cases:
        query_id = str(row.get("query_id") or "")
        if query_id not in packet_cases or query_id in result:
            raise FinalHoldoutValidationError("unknown or duplicate contextual label case")
        candidates = packet_cases[query_id]["candidates"]
        expected_keys = {str(item["evidence_key"]) for item in candidates}
        decisions = row.get("decisions")
        if not isinstance(decisions, list) or len(decisions) != len(expected_keys):
            raise FinalHoldoutValidationError(f"{query_id} label count mismatch")
        by_key: dict[str, dict[str, Any]] = {}
        fact_count = len(packet_cases[query_id]["required_facts"])
        for decision in decisions:
            key = str(decision.get("evidence_key") or "")
            if key not in expected_keys or key in by_key:
                raise FinalHoldoutValidationError(
                    f"{query_id} has unknown or duplicate evidence label"
                )
            if not isinstance(decision.get("relevant"), bool):
                raise FinalHoldoutValidationError(f"{query_id} relevance must be boolean")
            indices = decision.get("supported_fact_indices")
            if not isinstance(indices, list) or any(
                isinstance(index, bool)
                or not isinstance(index, int)
                or index < 0
                or index >= fact_count
                for index in indices
            ):
                raise FinalHoldoutValidationError(f"{query_id} fact indices are invalid")
            if len(indices) != len(set(indices)):
                raise FinalHoldoutValidationError(f"{query_id} fact indices are duplicated")
            reason = str(decision.get("reason") or "").strip()
            if not reason or len(reason) > 300:
                raise FinalHoldoutValidationError(f"{query_id} requires a concise reason")
            if not decision["relevant"] and indices:
                raise FinalHoldoutValidationError(
                    f"{query_id} irrelevant evidence cannot support a required fact"
                )
            by_key[key] = {
                "relevant": bool(decision["relevant"]),
                "supported_fact_indices": sorted(indices),
                "reason": reason,
            }
        result[query_id] = by_key
    if set(result) != set(packet_cases):
        raise FinalHoldoutValidationError("contextual labels have incomplete case coverage")
    return result


def _strict_required_ids(case: Mapping[str, Any]) -> set[str]:
    return {canonical_unit_id(unit) for unit in case.get("required_units") or []}


def _ndcg(values: Sequence[bool]) -> float:
    dcg = sum(
        (1.0 if relevant else 0.0) / math.log2(rank + 1)
        for rank, relevant in enumerate(values, start=1)
    )
    relevant_count = sum(values)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, relevant_count + 1))
    return dcg / idcg if idcg else 0.0


def score_case(
    case: Mapping[str, Any],
    retrieval: Mapping[str, Any],
    decisions: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    query_id = str(case["query_id"])
    evidence = list(retrieval.get("evidence") or []) if retrieval.get("status") == "success" else []
    relevant: list[bool] = []
    covered_facts: set[int] = set()
    judged = []
    seen_units: set[str] = set()
    expected_courses = {normalized_course(value) for value in case["expected_courses"]}
    wrong_course = 0
    citation_valid_count = 0
    strict_hits: set[str] = set()
    strict_required = _strict_required_ids(case)
    for rank, item in enumerate(evidence[:FINAL_K], start=1):
        key = evidence_key(query_id, item)
        decision = decisions[key]
        unit_id = canonical_unit_id(item)
        duplicate = unit_id in seen_units
        seen_units.add(unit_id)
        is_relevant = bool(decision["relevant"]) and not duplicate
        relevant.append(is_relevant)
        if is_relevant:
            covered_facts.update(decision["supported_fact_indices"])
        if normalized_course(item.get("course")) not in expected_courses:
            wrong_course += 1
        citation_valid = bool(
            item.get("document_id")
            and item.get("filename")
            and item.get("citation_unit")
            and item.get("authoritative_unit_number")
        )
        citation_valid_count += citation_valid
        if unit_id in strict_required:
            strict_hits.add(unit_id)
        judged.append(
            {
                "rank": rank,
                "evidence_key": key,
                "canonical_unit_id": unit_id,
                "relevant": is_relevant,
                "duplicate_wasted_position": duplicate,
                "supported_fact_indices": decision["supported_fact_indices"] if is_relevant else [],
                "reason": decision["reason"],
            }
        )
    missing_positions = FINAL_K - len(relevant)
    returned_result_count = len(evidence[:FINAL_K])
    relevant.extend([False] * missing_positions)
    first = next((rank for rank, value in enumerate(relevant, start=1) if value), None)
    fact_count = len(case["required_facts"])
    return {
        "query_id": query_id,
        "status": retrieval.get("status"),
        "expected_courses": list(case["expected_courses"]),
        "primary_course": case["primary_course"],
        "difficulty": case["difficulty"],
        "source_scope": case["source_scope"],
        "language": case["language"],
        "visual_dependency": bool(case["visual_dependency"]),
        "contextual_precision_at_5": sum(relevant) / FINAL_K,
        "required_fact_recall_at_5": len(covered_facts) / fact_count,
        "mrr_at_5": 1.0 / first if first else 0.0,
        "ndcg_at_5": _ndcg(relevant),
        "complete_evidence": len(covered_facts) == fact_count,
        # Precision deliberately treats an unfilled slot as irrelevant.  Purity and
        # citation validity describe the evidence that was actually returned; an
        # absent result is neither wrong-course evidence nor an invalid citation.
        "course_purity_at_5": (
            (returned_result_count - wrong_course) / returned_result_count
            if returned_result_count
            else 0.0
        ),
        "wrong_course_results": wrong_course,
        "citation_validity_at_5": (
            citation_valid_count / returned_result_count if returned_result_count else 0.0
        ),
        "result_fill_rate_at_5": returned_result_count / FINAL_K,
        "strict_authoritative_unit_precision_at_5": len(strict_hits) / FINAL_K,
        "returned_result_count": returned_result_count,
        "covered_fact_indices": sorted(covered_facts),
        "required_fact_count": fact_count,
        "route": retrieval.get("routing"),
        "latency_ms": retrieval.get("latency_ms"),
        "judgments": judged,
    }


def aggregate(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"questions": 0}
    return {
        "questions": len(rows),
        "ai_judged_contextual_precision_at_5": statistics.fmean(
            float(row["contextual_precision_at_5"]) for row in rows
        ),
        "required_fact_recall_at_5": statistics.fmean(
            float(row["required_fact_recall_at_5"]) for row in rows
        ),
        "mrr_at_5": statistics.fmean(float(row["mrr_at_5"]) for row in rows),
        "ndcg_at_5": statistics.fmean(float(row["ndcg_at_5"]) for row in rows),
        "complete_evidence_count": sum(bool(row["complete_evidence"]) for row in rows),
        "complete_evidence_rate": statistics.fmean(
            bool(row["complete_evidence"]) for row in rows
        ),
        "course_purity_at_5": statistics.fmean(
            float(row["course_purity_at_5"]) for row in rows
        ),
        "wrong_course_result_count": sum(int(row["wrong_course_results"]) for row in rows),
        "citation_validity_at_5": statistics.fmean(
            float(row["citation_validity_at_5"]) for row in rows
        ),
        "result_fill_rate_at_5": statistics.fmean(
            float(row["result_fill_rate_at_5"]) for row in rows
        ),
        "strict_authoritative_unit_precision_at_5_secondary": statistics.fmean(
            float(row["strict_authoritative_unit_precision_at_5"]) for row in rows
        ),
        "retrieval_success_count": sum(row["status"] == "success" for row in rows),
        "mean_latency_ms": statistics.fmean(float(row["latency_ms"] or 0) for row in rows),
        "median_latency_ms": statistics.median(float(row["latency_ms"] or 0) for row in rows),
        "p95_latency_ms": sorted(float(row["latency_ms"] or 0) for row in rows)[
            max(0, math.ceil(0.95 * len(rows)) - 1)
        ],
    }


def split_metrics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {
        "overall": list(rows),
        "single_source": [row for row in rows if row["source_scope"] == "single_source"],
        "within_course_multi_document": [
            row for row in rows if row["source_scope"] == "within_course_multi_document"
        ],
        "cross_course": [row for row in rows if row["source_scope"] == "cross_course"],
        "english": [row for row in rows if row["language"] == "english"],
        "arabic": [row for row in rows if row["language"] == "arabic"],
        "visual": [row for row in rows if row["visual_dependency"]],
        "non_visual": [row for row in rows if not row["visual_dependency"]],
    }
    for difficulty in ("easy", "medium", "hard"):
        groups[f"difficulty:{difficulty}"] = [
            row for row in rows if row["difficulty"] == difficulty
        ]
    for course in sorted({str(row["primary_course"]) for row in rows}):
        groups[f"course:{course}"] = [
            row for row in rows if row["primary_course"] == course
        ]
    return {name: aggregate(values) for name, values in groups.items()}


def score_holdout(
    dataset: Mapping[str, Any],
    checkpoint: Mapping[str, Any],
    packet: Mapping[str, Any],
    labels: Mapping[str, Any],
) -> dict[str, Any]:
    cases = validate_population(dataset)
    decisions = validate_labels(packet, labels)
    completed = checkpoint.get("completed_cases") or {}
    rows = [
        score_case(case, completed[str(case["query_id"])], decisions[str(case["query_id"])])
        for case in cases
    ]
    return {
        "schema_version": f"{SCHEMA_VERSION}-metrics",
        "headline_metric": "AI-judged contextual Precision@5",
        "overall": aggregate(rows),
        "splits": split_metrics(rows),
        "route_counts": dict(
            Counter(
                str((row.get("route") or {}).get("final_embedding_model") or "failed")
                for row in rows
            )
        ),
        "per_case": rows,
    }
