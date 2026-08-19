"""Document-scoped retrieval for explicit cross-document questions.

The route is deliberately narrow. Ordinary questions continue through the
existing production retriever without catalog loading or extra searches.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Any

from qdrant_client import QdrantClient

from app.catalog import build_coursepilot_catalog
from app.chunking import normalize_course
from app.core.config import Settings
from app.document_routing import (
    CollectionBackend,
    _deduplicate_candidates,
    _rank_backend_matches,
    _score_candidates_in_common_bge_space,
    active_collection_backends,
)

DOCUMENT_COMPARISON_STRATEGY = (
    "document_scoped_query_decomposed_coverage_aware"
)
MAX_RESULTS = 5
INTERNAL_CANDIDATES_PER_DOCUMENT = 15

_COMPARISON_PATTERN = re.compile(
    r"\b(?:compare|comparison|contrast|versus|vs\.?|difference|differ|"
    r"synthesi[sz]e|synthesis|across|evidence\s+from\s+(?:both|all))\b",
    flags=re.IGNORECASE,
)
_DOCUMENT_SIGNAL_PATTERN = re.compile(
    r"(?:\.(?:pdf|txt|docx|pptx)\b|\b(?:document|lecture|chapter)\b|"
    r"\b[0-9a-f]{8}-[0-9a-f-]{27,36}\b)",
    flags=re.IGNORECASE,
)
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_TRAILING_COPY_NUMBER = re.compile(r"(?:\s*\(\d+\))+\s*$")
_DOCUMENT_PLACEHOLDER = re.compile(r"\bdocument\s+\d+\b")
_PRONOUN_PREFIX = re.compile(r"^(?:they|their|these|the documents?)\b")
_GENERAL_VERBS = {
    "address",
    "addresses",
    "apply",
    "applies",
    "build",
    "builds",
    "connect",
    "connects",
    "control",
    "controls",
    "differ",
    "differs",
    "encode",
    "encodes",
    "handle",
    "handles",
    "implement",
    "implements",
    "preserve",
    "preserves",
    "process",
    "processes",
    "represent",
    "represents",
    "show",
    "shows",
    "store",
    "stores",
    "use",
    "uses",
}


@dataclass(frozen=True)
class DocumentSource:
    document_id: str
    filename: str
    course: str
    file_type: str
    backend: CollectionBackend
    aliases: tuple[str, ...]


def _normalize(value: str) -> str:
    return " ".join(_NON_ALNUM.sub(" ", value.casefold()).split())


def is_potential_cross_document_question(question: str) -> bool:
    """Return whether a question is worth a catalog-resolution attempt."""

    return bool(
        _COMPARISON_PATTERN.search(question)
        and _DOCUMENT_SIGNAL_PATTERN.search(question)
    )


def _document_aliases(
    *,
    document_id: str,
    filename: str,
    extra_values: list[str],
) -> tuple[str, ...]:
    stem = Path(filename).stem
    without_copy = _TRAILING_COPY_NUMBER.sub("", stem)
    values = [document_id, filename, stem, without_copy, *extra_values]
    normalized = {
        alias
        for value in values
        if isinstance(value, str)
        and (alias := _normalize(value))
        and (len(alias) >= 5 or alias == document_id.casefold())
    }
    return tuple(sorted(normalized, key=lambda value: (-len(value), value)))


def _registry_aliases(settings: Settings) -> dict[str, list[str]]:
    path = Path(settings.routing_registry_path)
    if not path.exists():
        return {}
    try:
        records = json.loads(path.read_text(encoding="utf-8")).get(
            "documents", {}
        )
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    aliases: dict[str, list[str]] = {}
    for document_id, record in records.items():
        values = [
            record.get("filename"),
            record.get("title"),
            record.get("document_title"),
        ]
        values.extend(record.get("aliases") or [])
        aliases[document_id] = [
            value for value in values if isinstance(value, str) and value.strip()
        ]
    return aliases


def build_document_catalog(
    settings: Settings,
    *,
    qdrant_client: QdrantClient | None = None,
) -> list[DocumentSource]:
    """Resolve safe catalog records to their adopted indexed backends."""

    safe_catalog = build_coursepilot_catalog(
        registry_path=Path(settings.routing_registry_path),
        chunks_directory=Path(settings.chunks_dir),
    )
    safe_by_id = {
        str(record["document_id"]): record
        for record in safe_catalog.get("documents", [])
        if isinstance(record, dict) and record.get("document_id")
    }
    registry_aliases = _registry_aliases(settings)
    client = qdrant_client or QdrantClient(path=settings.qdrant_path)
    owns_client = qdrant_client is None
    sources: dict[str, DocumentSource] = {}
    try:
        available = {
            item.name for item in client.get_collections().collections
        }
        backends = active_collection_backends(settings, available)
        for backend in backends:
            if backend.collection_name not in available:
                continue
            offset = None
            while True:
                points, offset = client.scroll(
                    collection_name=backend.collection_name,
                    limit=256,
                    offset=offset,
                    with_payload=True,
                    with_vectors=False,
                )
                for point in points:
                    payload = point.payload or {}
                    document_id = str(payload.get("document_id") or "").strip()
                    safe_record = safe_by_id.get(document_id)
                    if safe_record is None or document_id in sources:
                        continue
                    filename = str(safe_record.get("filename") or "").strip()
                    course = str(safe_record.get("course") or "").strip()
                    if not filename or not course:
                        continue
                    extra_aliases = list(registry_aliases.get(document_id, []))
                    for field in ("document_title", "title"):
                        value = payload.get(field)
                        if isinstance(value, str) and value.strip():
                            extra_aliases.append(value)
                    payload_aliases = payload.get("aliases")
                    if isinstance(payload_aliases, list):
                        extra_aliases.extend(
                            value
                            for value in payload_aliases
                            if isinstance(value, str) and value.strip()
                        )
                    sources[document_id] = DocumentSource(
                        document_id=document_id,
                        filename=filename,
                        course=course,
                        file_type=str(safe_record.get("file_type") or "pdf"),
                        backend=backend,
                        aliases=_document_aliases(
                            document_id=document_id,
                            filename=filename,
                            extra_values=extra_aliases,
                        ),
                    )
                if offset is None:
                    break
    finally:
        if owns_client:
            client.close()
    return sorted(
        sources.values(),
        key=lambda source: (source.filename.casefold(), source.document_id),
    )


def resolve_explicit_documents(
    question: str,
    catalog: list[DocumentSource],
) -> dict[str, Any]:
    """Resolve two to five explicit names to canonical document IDs."""

    if not is_potential_cross_document_question(question):
        return {
            "triggered": False,
            "resolved_documents": [],
            "reason": "not_an_explicit_cross_document_request",
        }
    normalized_question = _normalize(question)
    padded_question = f" {normalized_question} "
    alias_owners: dict[str, set[str]] = {}
    by_id = {source.document_id: source for source in catalog}
    for source in catalog:
        for alias in source.aliases:
            alias_owners.setdefault(alias, set()).add(source.document_id)

    matched: dict[str, tuple[int, str, int]] = {}
    ambiguous_aliases: list[str] = []
    for alias, owners in alias_owners.items():
        marker = f" {alias} "
        if marker not in padded_question:
            continue
        if len(owners) != 1:
            ambiguous_aliases.append(alias)
            continue
        document_id = next(iter(owners))
        position = normalized_question.index(alias)
        current = matched.get(document_id)
        if current is None or len(alias) > current[0]:
            matched[document_id] = (len(alias), alias, position)

    if ambiguous_aliases:
        return {
            "triggered": False,
            "resolved_documents": [],
            "reason": "ambiguous_document_name",
        }
    if len(matched) < 2:
        return {
            "triggered": False,
            "resolved_documents": [],
            "reason": "fewer_than_two_documents_resolved",
        }
    if len(matched) > MAX_RESULTS:
        return {
            "triggered": False,
            "resolved_documents": [],
            "reason": "too_many_documents_for_five_result_contract",
        }

    ordered = sorted(matched, key=lambda document_id: matched[document_id][2])
    resolved = [
        {
            "order": order,
            "document_id": document_id,
            "filename": by_id[document_id].filename,
            "matched_alias": matched[document_id][1],
        }
        for order, document_id in enumerate(ordered, start=1)
    ]
    return {
        "triggered": True,
        "reason": "explicit_known_documents_with_cross_document_intent",
        "resolved_documents": resolved,
        "_sources": [by_id[document_id] for document_id in ordered],
    }


def _comparison_context(
    question: str,
    resolved_documents: list[dict[str, Any]],
) -> str:
    context = _normalize(question)
    for document in sorted(
        resolved_documents,
        key=lambda item: len(item["matched_alias"]),
        reverse=True,
    ):
        context = re.sub(
            rf"\b{re.escape(document['matched_alias'])}\b",
            f"document {document['order']}",
            context,
            count=1,
        )
    return " ".join(context.split())


def _looks_like_verb(token: str) -> bool:
    return (
        token in _GENERAL_VERBS
        or token.endswith("ing")
        or token.endswith("ed")
    )


def _ordered_aspects(
    context: str,
    document_count: int,
) -> tuple[list[str], str] | None:
    match = re.search(r"\bin how\s+(.+?)(?:[?.]|$)", context)
    if match is None:
        return None
    tail = match.group(1).strip()
    if _PRONOUN_PREFIX.match(tail):
        return None
    parts = re.split(r"\s+(?:and|versus|vs)\s+", tail)
    if len(parts) != document_count:
        return None
    last_tokens = parts[-1].split()
    boundary = next(
        (
            index
            for index, token in enumerate(last_tokens[1:], start=1)
            if _looks_like_verb(token)
        ),
        None,
    )
    if boundary is None:
        return None
    aspects = [*parts[:-1], " ".join(last_tokens[:boundary])]
    predicate = " ".join(last_tokens[boundary:])
    if not predicate or any(not aspect.strip() for aspect in aspects):
        return None
    return aspects, predicate


def _shared_focus(context: str) -> str:
    placeholders = list(_DOCUMENT_PLACEHOLDER.finditer(context))
    if placeholders:
        prefix = context[: placeholders[0].start()]
        prefix = re.sub(
            r"^\s*(?:compare|contrast|synthesize)\s+(?:the\s+)?",
            "",
            prefix,
        ).strip(" ,:;-\t")
        prefix = re.sub(r"\b(?:in|from|between)\s*$", "", prefix).strip()
        suffix = context[placeholders[-1].end() :]
        suffix = re.sub(r"^[\s,:;-]*(?:in\s+)?", "", suffix).strip()
        focus = "; ".join(part for part in (prefix, suffix) if part)
    else:
        focus = context
    focus = re.sub(
        r"^(?:how\s+(?:they|these documents?)\s+|what\s+)",
        "",
        focus,
    ).strip()
    return focus or context


def _claim_count(focus: str) -> int:
    if "," in focus or re.search(r"\b(?:and|as well as)\b", focus):
        return 2
    return 1


def decompose_document_queries(
    question: str,
    detection: dict[str, Any],
) -> list[dict[str, Any]]:
    """Build one deterministic, focused query per resolved document."""

    resolved = detection["resolved_documents"]
    context = _comparison_context(question, resolved)
    split = _ordered_aspects(context, len(resolved))
    shared_focus = _shared_focus(context)
    queries = []
    for index, document in enumerate(resolved):
        if split is None:
            focus = shared_focus
            required_claim_count = _claim_count(focus)
        else:
            aspects, predicate = split
            focus = f"{aspects[index]} {predicate}".strip()
            required_claim_count = 1
        queries.append(
            {
                "order": document["order"],
                "document_id": document["document_id"],
                "filename": document["filename"],
                "focus": focus,
                "required_claim_count": required_claim_count,
                "subquery": (
                    f"How do {focus}? This focused query covers document "
                    f"{document['order']}'s side of the requested comparison."
                    if split is not None
                    else (
                        "Evidence needed from this document for the requested "
                        f"comparison: {focus}."
                    )
                ),
            }
        )
    return queries


def _citation_key(item: dict[str, Any]) -> tuple[str, str, str, int]:
    unit_number = item.get("unit_number", item.get("page_number"))
    if not isinstance(unit_number, int) or unit_number < 1:
        raise ValueError("Retrieved evidence has invalid citation metadata")
    document_id = str(item.get("document_id") or "")
    filename = str(item.get("filename") or "")
    course = str(item.get("course") or "")
    if not document_id or not filename or not course:
        raise ValueError("Retrieved evidence has incomplete source metadata")
    return (
        document_id,
        filename,
        str(item.get("citation_unit") or "page"),
        unit_number,
    )


def _search_source(
    *,
    subquery: str,
    source: DocumentSource,
    settings: Settings,
    qdrant_client: QdrantClient,
) -> list[dict[str, Any]]:
    candidates = _rank_backend_matches(
        question=subquery,
        backend=source.backend,
        settings=settings,
        course_key=normalize_course(source.course),
        document_id=source.document_id,
        parent_child_allowed=source.file_type.casefold() == "pdf",
        candidate_limit=INTERNAL_CANDIDATES_PER_DOCUMENT,
        qdrant_client=qdrant_client,
    )
    deduplicated = _deduplicate_candidates(candidates)
    reranked = _score_candidates_in_common_bge_space(
        question=subquery,
        candidates=deduplicated,
        settings=settings,
        candidate_limit=INTERNAL_CANDIDATES_PER_DOCUMENT,
    )
    return [
        {
            **candidate,
            "comparison_document_rank": rank,
            "document_rerank_score": candidate["common_rerank_score"],
        }
        for rank, candidate in enumerate(reranked, start=1)
    ]


def _merge_document_rankings(
    rankings: list[list[dict[str, Any]]],
    *,
    required_claim_counts: list[int],
    top_k: int,
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, int]] = set()
    next_indexes = [0 for _ in rankings]

    def take_next(document_index: int) -> bool:
        ranking = rankings[document_index]
        while next_indexes[document_index] < len(ranking):
            item = ranking[next_indexes[document_index]]
            next_indexes[document_index] += 1
            key = _citation_key(item)
            if key in seen:
                continue
            selected.append(
                {
                    **item,
                    "comparison_document_order": document_index + 1,
                }
            )
            seen.add(key)
            return True
        return False

    # First guarantee one authoritative citation for every available source.
    for document_index in range(len(rankings)):
        if len(selected) >= top_k:
            return selected
        take_next(document_index)

    # Prefer a second citation only where the question asks that document for
    # multiple distinct claims.
    for document_index, claim_count in enumerate(required_claim_counts):
        if len(selected) >= top_k:
            return selected
        if claim_count > 1:
            take_next(document_index)

    additional: list[tuple[float, int, int, dict[str, Any]]] = []
    for document_index, ranking in enumerate(rankings):
        for item in ranking[next_indexes[document_index] :]:
            key = _citation_key(item)
            if key in seen:
                continue
            additional.append(
                (
                    -float(item["document_rerank_score"]),
                    document_index,
                    int(item["comparison_document_rank"]),
                    item,
                )
            )
    additional.sort(key=lambda value: (value[0], value[1], value[2]))
    for _, document_index, _, item in additional:
        if len(selected) >= top_k:
            break
        key = _citation_key(item)
        if key in seen:
            continue
        selected.append(
            {
                **item,
                "comparison_document_order": document_index + 1,
            }
        )
        seen.add(key)
    return selected


def try_document_scoped_comparison(
    *,
    question: str,
    course: str | None,
    top_k: int,
    settings: Settings,
    retrieval_strategy: str | None = None,
    document_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Return candidate evidence, or ``None`` for the unchanged baseline path."""

    if document_id is not None or retrieval_strategy not in (None, "dense"):
        return None
    if not is_potential_cross_document_question(question):
        return None

    client = QdrantClient(path=settings.qdrant_path)
    started = perf_counter()
    try:
        catalog = build_document_catalog(settings, qdrant_client=client)
        detection = resolve_explicit_documents(question, catalog)
        if not detection["triggered"]:
            return None
        sources: list[DocumentSource] = detection.pop("_sources")
        if len(sources) > min(top_k, MAX_RESULTS):
            return None
        decomposed = decompose_document_queries(question, detection)
        rankings: list[list[dict[str, Any]]] = []
        for source, query in zip(sources, decomposed, strict=True):
            rankings.append(
                _search_source(
                    subquery=query["subquery"],
                    source=source,
                    settings=settings,
                    qdrant_client=client,
                )
            )
    finally:
        client.close()

    missing = [
        {
            "document_id": source.document_id,
            "filename": source.filename,
            "reason": "no_sufficiently_relevant_evidence",
        }
        for source, ranking in zip(sources, rankings, strict=True)
        if not ranking
    ]
    results = _merge_document_rankings(
        rankings,
        required_claim_counts=[
            int(query["required_claim_count"]) for query in decomposed
        ],
        top_k=min(top_k, MAX_RESULTS),
    )
    queried_backends = [
        {
            **asdict(source.backend),
            "document_id": source.document_id,
            "filename": source.filename,
            "candidate_count": len(ranking),
            "parent_child_triggered": any(
                item.get("parent_child_triggered") for item in ranking
            ),
        }
        for source, ranking in zip(sources, rankings, strict=True)
    ]
    return results, {
        "strategy": DOCUMENT_COMPARISON_STRATEGY,
        "route": DOCUMENT_COMPARISON_STRATEGY,
        "comparison_detection": detection,
        "resolved_document_ids": [source.document_id for source in sources],
        "resolved_documents": detection["resolved_documents"],
        "document_queries": decomposed,
        "searches_concurrent": False,
        "shared_qdrant_client": True,
        "search_count": len(sources),
        "query_decomposition_used": True,
        "internal_candidates_per_document": INTERNAL_CANDIDATES_PER_DOCUMENT,
        "first_stage_query_embedding_count": len(sources),
        "course_filter": course,
        "document_id_filter": None,
        "queried_backends": queried_backends,
        "raw_scores_compared_across_models": False,
        "common_reranking_model": settings.bge_embed_model,
        "final_embedding_model": settings.bge_embed_model,
        "merge_strategy": "required_document_coverage_then_common_score",
        "candidate_count_before_deduplication": sum(
            len(ranking) for ranking in rankings
        ),
        "candidate_count_after_deduplication": len(results),
        "missing_required_documents": missing,
        "required_document_coverage_complete": not missing,
        "latency_seconds": perf_counter() - started,
    }
