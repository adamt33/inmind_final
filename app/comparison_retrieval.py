"""Experiment-only conditional retrieval for explicit comparison questions."""

from __future__ import annotations

import re
from dataclasses import asdict
from time import perf_counter
from typing import Any

from app import vector_store
from app.chunking import normalize_course
from app.core.config import Settings
from app.document_routing import (
    MAX_COMMON_RERANK_CANDIDATES,
    CollectionBackend,
    DocumentRouteNotFoundError,
    _backend_from_route,
    _cosine_similarity,
    _existing_collection_names,
    _rank_backend_matches,
    active_collection_backends,
    get_document_route,
    retrieve_active_documents,
    validate_document_id_filter,
)

COMPARISON_STRATEGY = "experiment_conditional_comparison_decomposition_v2"
MIN_ASPECTS = 2
MAX_ASPECTS = 4
_DIMENSION_VERBS = (
    "process",
    "handle",
    "represent",
    "learn",
    "store",
    "generate",
    "update",
    "use",
    "model",
    "predict",
)
_TOKEN = re.compile(r"[a-z0-9]+")
_SUPPORT_STOPWORDS = {
    "a", "an", "and", "do", "does", "how", "in", "of", "the", "to", "with"
}
_GENERIC_CONCEPT_TOKENS = {
    "data",
    "information",
    "learning",
    "model",
    "network",
    "process",
    "processing",
    "sequence",
}
_PROCESS_EVIDENCE_TOKENS = {
    "apply",
    "attention",
    "context",
    "convolution",
    "extract",
    "feature",
    "hidden",
    "input",
    "memory",
    "pooling",
    "process",
    "recurrence",
    "sequential",
    "state",
}


def _base_detection(question: str) -> dict[str, Any]:
    return {
        "triggered": False,
        "pattern": None,
        "aspects": [],
        "comparison_dimension": None,
        "language": "en" if question.isascii() else "unsupported_or_uncertain",
        "fallback_reason": None,
    }


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip(" \t\r\n,;:.?!")


def _enumerated_concepts(value: str) -> list[str] | None:
    if any(marker in value.casefold() for marker in (" or ", "/", ";")):
        return None
    normalized = re.sub(r",?\s+and\s+", ",", value, flags=re.IGNORECASE)
    concepts = [_clean(part) for part in normalized.split(",")]
    if any(not concept or len(concept.split()) > 10 for concept in concepts):
        return None
    if len({concept.casefold() for concept in concepts}) != len(concepts):
        return None
    return concepts


def _plural_auxiliary(concept: str) -> str:
    token = concept.rstrip().split()[-1].casefold()
    return "do" if token.endswith("s") else "does"


def _build_aspects(
    concepts: list[str],
    dimension: str,
    *,
    dimension_kind: str,
) -> list[dict[str, Any]]:
    aspects = []
    for order, concept in enumerate(concepts, start=1):
        if dimension_kind == "predicate":
            query = (
                f"How {_plural_auxiliary(concept)} {concept} "
                f"{dimension}?"
            )
        elif dimension_kind == "terms":
            query = f"How does {concept} compare in terms of {dimension}?"
        else:
            query = f"What defines {concept}, and what does it mean?"
        aspects.append(
            {
                "concept": concept,
                "evidence_query": query,
                "order": order,
            }
        )
    return aspects


def _finalize_detection(
    base: dict[str, Any],
    *,
    pattern: str,
    concepts: list[str] | None,
    dimension: str,
    dimension_kind: str,
) -> dict[str, Any]:
    if concepts is None:
        return {**base, "fallback_reason": "ambiguous_enumeration"}
    if not MIN_ASPECTS <= len(concepts) <= MAX_ASPECTS:
        return {
            **base,
            "fallback_reason": (
                "too_many_aspects"
                if len(concepts) > MAX_ASPECTS
                else "fewer_than_two_aspects"
            ),
        }
    dimension = _clean(dimension)
    if not dimension:
        return {**base, "fallback_reason": "missing_comparison_dimension"}
    return {
        **base,
        "triggered": True,
        "pattern": pattern,
        "aspects": _build_aspects(
            concepts,
            dimension,
            dimension_kind=dimension_kind,
        ),
        "comparison_dimension": dimension,
        "fallback_reason": None,
    }


def detect_comparison_query(question: str) -> dict[str, Any]:
    """Extract an ordered list of two to four explicit comparison aspects."""
    cleaned = re.sub(r"\s+", " ", question).strip()
    base = _base_detection(cleaned)
    if not cleaned:
        return {**base, "fallback_reason": "blank_question"}
    if not cleaned.isascii():
        return {**base, "fallback_reason": "english_only_detector"}
    normalized = cleaned.rstrip("?.! ")

    how_match = re.fullmatch(
        r"compare\s+how\s+(?P<body>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if how_match:
        body = how_match.group("body")
        verb_match = re.fullmatch(
            rf"(?P<concepts>.+?)\s+(?P<dimension>"
            rf"(?:{'|'.join(_DIMENSION_VERBS)})\b.+)",
            body,
            flags=re.IGNORECASE,
        )
        if verb_match is None:
            return {**base, "fallback_reason": "missing_comparison_dimension"}
        return _finalize_detection(
            base,
            pattern="compare_how_enumeration",
            concepts=_enumerated_concepts(verb_match.group("concepts")),
            dimension=verb_match.group("dimension"),
            dimension_kind="predicate",
        )

    terms_match = re.fullmatch(
        r"compare\s+(?P<concepts>.+?)\s+in\s+terms\s+of\s+"
        r"(?P<dimension>.+)",
        normalized,
        flags=re.IGNORECASE,
    )
    if terms_match:
        return _finalize_detection(
            base,
            pattern="compare_in_terms_of",
            concepts=_enumerated_concepts(terms_match.group("concepts")),
            dimension=terms_match.group("dimension"),
            dimension_kind="terms",
        )

    two_patterns = (
        (
            "difference_between",
            r"(?:what\s+is|explain)\s+the\s+difference\s+between\s+"
            r"(?P<first>.+?)\s+and\s+(?P<second>.+)",
        ),
        (
            "compare_with",
            r"compare\s+(?P<first>.+?)\s+with\s+(?P<second>.+)",
        ),
        (
            "compare_and",
            r"compare\s+(?P<first>.+?)\s+and\s+(?P<second>.+)",
        ),
        (
            "differ_from",
            r"how\s+does\s+(?P<first>.+?)\s+differ\s+from\s+"
            r"(?P<second>.+)",
        ),
        (
            "versus",
            r"(?P<first>.+?)\s+(?:versus|vs\.?)\s+(?P<second>.+)",
        ),
    )
    for pattern_name, expression in two_patterns:
        match = re.fullmatch(expression, normalized, flags=re.IGNORECASE)
        if match:
            concepts = [_clean(match.group("first")), _clean(match.group("second"))]
            if any(
                not concept
                or "," in concept
                or " and " in concept.casefold()
                or " or " in concept.casefold()
                for concept in concepts
            ):
                return {**base, "fallback_reason": "ambiguous_enumeration"}
            return _finalize_detection(
                base,
                pattern=pattern_name,
                concepts=concepts,
                dimension="definition and meaning",
                dimension_kind="definition",
            )
    return {**base, "fallback_reason": "no_high_confidence_comparison_pattern"}


def _aspect_name(index: int) -> str:
    return f"aspect_{index + 1}"


def _unit_key(candidate: dict[str, Any]) -> tuple[str, str, str, int]:
    course = candidate.get("course_key") or str(
        candidate.get("course", "")
    ).strip().casefold()
    document = candidate.get("document_id") or str(
        candidate["filename"]
    ).strip().casefold()
    citation_unit = str(candidate.get("citation_unit", "page"))
    unit_number = candidate.get("unit_number", candidate.get("page_number"))
    if not isinstance(unit_number, int) or unit_number < 1:
        raise ValueError("Candidate requires a valid 1-based citation unit")
    return course, document, citation_unit, unit_number


def _merge_candidates(
    rankings: list[tuple[str, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    merged: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    order = []
    for query_name, ranking in rankings:
        for candidate in ranking:
            key = _unit_key(candidate)
            if key not in merged:
                merged[key] = {
                    **candidate,
                    "retrieved_by": [query_name],
                    "query_backend_ranks": {},
                }
                order.append(key)
            current = merged[key]
            if query_name not in current["retrieved_by"]:
                current["retrieved_by"].append(query_name)
            current["query_backend_ranks"][query_name] = {
                "rank": candidate["backend_rank"],
                "collection_name": candidate["collection_name"],
                "backend_score": candidate["backend_score"],
            }
    return [merged[key] for key in order]


def _bounded_round_robin(
    candidates: list[dict[str, Any]],
    aspect_count: int,
) -> list[dict[str, Any]]:
    selected, seen = [], set()
    for query_name in ("original", *(_aspect_name(i) for i in range(aspect_count))):
        for candidate in candidates:
            key = _unit_key(candidate)
            if query_name in candidate["retrieved_by"] and key not in seen:
                selected.append(candidate)
                seen.add(key)
                if len(selected) == MAX_COMMON_RERANK_CANDIDATES:
                    return selected
    return selected


def _common_scores(
    *,
    original: str,
    aspect_queries: list[str],
    candidates: list[dict[str, Any]],
    settings: Settings,
) -> list[dict[str, Any]]:
    query_count = 1 + len(aspect_queries)
    vectors = vector_store.embed_texts(
        [original, *aspect_queries, *(candidate["text"] for candidate in candidates)],
        model=settings.bge_embed_model,
        ollama_base_url=settings.ollama_base_url,
        prefix="",
        batch_size=settings.embedding_batch_size,
    )
    query_vectors = vectors[:query_count]
    reranked = []
    for order, (candidate, vector) in enumerate(
        zip(candidates, vectors[query_count:], strict=True)
    ):
        scores = [
            _cosine_similarity(query_vector, vector)
            for query_vector in query_vectors
        ]
        reranked.append(
            {
                **candidate,
                "score": scores[0],
                "common_rerank_score": scores[0],
                "original_question_common_score": scores[0],
                "aspect_common_scores": scores[1:],
                "_candidate_order": order,
            }
        )
    reranked.sort(
        key=lambda item: (
            -item["original_question_common_score"],
            item["backend_rank"],
            item["_candidate_order"],
        )
    )
    return reranked


def _support_tokens(value: str) -> set[str]:
    tokens = set()
    for token in _TOKEN.findall(value.casefold()):
        if token in _SUPPORT_STOPWORDS:
            continue
        if token.endswith("ing") and len(token) > 5:
            token = token[:-3]
        elif token.endswith("ed") and len(token) > 4:
            token = token[:-2]
        elif token.endswith("s") and len(token) > 3:
            token = token[:-1]
        tokens.add(token)
    return tokens


def _supports_aspect(
    candidate: dict[str, Any],
    aspect: dict[str, Any],
    dimension: str,
) -> bool:
    text_tokens = _support_tokens(candidate["text"])
    concept_tokens = _support_tokens(aspect["concept"])
    distinctive = concept_tokens - _GENERIC_CONCEPT_TOKENS
    required_concept_tokens = distinctive or concept_tokens
    if not required_concept_tokens or not (
        required_concept_tokens & text_tokens
    ):
        return False
    if dimension == "definition and meaning":
        return True
    dimension_tokens = _support_tokens(dimension)
    if dimension_tokens & text_tokens:
        return True
    if "process" in dimension_tokens:
        return bool(_PROCESS_EVIDENCE_TOKENS & text_tokens)
    return False


def _coverage_select(
    candidates: list[dict[str, Any]],
    aspects: list[dict[str, Any]],
    dimension: str,
    top_k: int,
) -> list[dict[str, Any]] | None:
    reserved = []
    used = set()
    for index, aspect in enumerate(aspects):
        query_name = _aspect_name(index)
        eligible = [
            candidate
            for candidate in candidates
            if query_name in candidate["retrieved_by"]
            and _unit_key(candidate) not in used
            and _supports_aspect(candidate, aspect, dimension)
        ]
        eligible.sort(
            key=lambda item: (
                -item["aspect_common_scores"][index],
                item["backend_rank"],
                item["_candidate_order"],
            )
        )
        if not eligible:
            return None
        chosen = eligible[0]
        reserved.append(chosen)
        used.add(_unit_key(chosen))

    selected = list(reserved)
    for candidate in candidates:
        if len(selected) >= min(top_k, 5):
            break
        if _unit_key(candidate) not in used:
            selected.append(candidate)
            used.add(_unit_key(candidate))
    return [
        {
            key: value
            for key, value in candidate.items()
            if key != "_candidate_order"
        }
        for candidate in selected
    ]


def _candidate_backends(
    settings: Settings,
    document_id: str | None,
) -> tuple[list[CollectionBackend], str | None]:
    available = _existing_collection_names(settings.qdrant_path)
    if document_id is None:
        return [
            backend
            for backend in active_collection_backends(settings)
            if backend.collection_name in available
        ], None
    validated = validate_document_id_filter(document_id)
    route = get_document_route(settings, validated)
    if route is None:
        raise DocumentRouteNotFoundError
    backend = _backend_from_route(route, settings)
    if backend.collection_name not in available:
        raise RuntimeError("The routed document collection is unavailable")
    return [backend], validated


def retrieve_comparison_candidate(
    *,
    question: str,
    course: str | None,
    top_k: int,
    settings: Settings,
    document_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Run the isolated candidate, falling back to the live dense baseline."""
    detection = detect_comparison_query(question)
    if not detection["triggered"]:
        return retrieve_active_documents(
            question=question,
            course=course,
            top_k=top_k,
            settings=settings,
            document_id=document_id,
        )
    started = perf_counter()
    try:
        if top_k < len(detection["aspects"]):
            raise ValueError("top_k cannot reserve one citation per aspect")
        backends, validated_document_id = _candidate_backends(settings, document_id)
        course_key = normalize_course(course) if course else None
        aspect_queries = [
            aspect["evidence_query"] for aspect in detection["aspects"]
        ]
        queries = [question, *aspect_queries]
        query_names = [
            "original",
            *(_aspect_name(index) for index in range(len(aspect_queries))),
        ]
        rankings = []
        queried_backends = []
        first_stage_embedding_count = 0
        for backend in backends:
            query_vectors = vector_store.embed_texts(
                queries,
                model=backend.embedding_model,
                ollama_base_url=settings.ollama_base_url,
                prefix=backend.query_prefix,
                batch_size=settings.embedding_batch_size,
            )
            first_stage_embedding_count += len(query_vectors)
            backend_total = 0
            for query_name, query, vector in zip(
                query_names, queries, query_vectors, strict=True
            ):
                ranking = _rank_backend_matches(
                    question=query,
                    backend=backend,
                    settings=settings,
                    course_key=course_key,
                    document_id=validated_document_id,
                    query_vector=vector,
                )
                rankings.append((query_name, ranking))
                backend_total += len(ranking)
            queried_backends.append(
                {**asdict(backend), "candidate_count": backend_total}
            )
        merged = _merge_candidates(rankings)
        bounded = _bounded_round_robin(merged, len(aspect_queries))
        scored = _common_scores(
            original=question,
            aspect_queries=aspect_queries,
            candidates=bounded,
            settings=settings,
        )
        results = _coverage_select(
            scored,
            detection["aspects"],
            detection["comparison_dimension"],
            top_k,
        )
        if results is None:
            raise ValueError("No distinct content-supported citation for every aspect")
        return results, {
            "strategy": COMPARISON_STRATEGY,
            "comparison_detection": detection,
            "original_question": question,
            "aspect_queries": aspect_queries,
            "aspect_count": len(aspect_queries),
            "first_stage_candidates_per_collection_per_query": 5,
            "candidate_pool_limit": MAX_COMMON_RERANK_CANDIDATES,
            "candidate_count_before_deduplication": sum(
                len(ranking) for _, ranking in rankings
            ),
            "candidate_count_after_deduplication": len(merged),
            "candidate_count_reranked": len(bounded),
            "first_stage_query_embedding_count": first_stage_embedding_count,
            "common_space_query_embedding_count": len(queries),
            "common_space_candidate_embedding_count": len(bounded),
            "common_reranking_model": settings.bge_embed_model,
            "final_embedding_model": settings.bge_embed_model,
            "course_filter": course,
            "document_id_filter": validated_document_id,
            "queried_backends": queried_backends,
            "raw_scores_compared_across_models": False,
            "latency_seconds": perf_counter() - started,
            "fallback_used": False,
        }
    except (RuntimeError, ValueError):
        results, routing = retrieve_active_documents(
            question=question,
            course=course,
            top_k=top_k,
            settings=settings,
            document_id=document_id,
        )
        return results, {
            **routing,
            "comparison_detection": detection,
            "comparison_candidate_fallback": True,
            "fallback_reason": "missing_content_supported_aspect_evidence",
        }
