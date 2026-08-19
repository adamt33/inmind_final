import json
import re
import tempfile
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path
from threading import Lock
from typing import Any

from qdrant_client import QdrantClient, models

from app import vector_store
from app.qdrant_connection import create_qdrant_client
from app.arabic_narrative import (
    COURSE as ARABIC_NARRATIVE_COURSE,
    selected_backend as selected_arabic_backend,
)
from app.arabic_bge_m3 import (
    ARABIC_BGE_DIMENSION,
    ARABIC_BGE_MODEL,
    ARABIC_BGE_ROUTE_STATUS,
)
from app.chunking import normalize_course
from app.core.config import Settings
from app.multilingual_embeddings import BGE_M3_COLLECTION
from app.smart_energy import SMART_ENERGY_BGE_M3_COLLECTION
from app.vector_store import (
    QUERY_PREFIX,
    collapse_to_unique_pages,
    retrieve_dense_matches,
)
from app.visual_parent_child import (
    group_atomic_matches_to_parents,
    has_structural_visual_intent,
)

GENERAL_NOMIC_BACKEND = "nomic"
GENERAL_BGE_BACKEND = "bge_m3"
LANGUAGE_DETECTOR_VERSION = "local-unicode-stopwords-v1"
GLOBAL_RERANK_STRATEGY = "dense_multi_backend_bge_common_rerank"
SINGLE_CORPUS_STRATEGY = "dense_single_corpus"
DOCUMENT_SCOPED_STRATEGY = "dense_document_scoped"
TARGETED_CATALOG_SCOPED_STRATEGY = "dense_targeted_catalog_document_scoped"
VISUAL_PARENT_CHILD_STRATEGY = "dense_visual_parent_child"
ARABIC_NARRATIVE_STRATEGY = "dense_arabic_narrative_course_route"
FIRST_STAGE_CANDIDATES_PER_COLLECTION = 5
MAX_COMMON_RERANK_CANDIDATES = 25
_REGISTRY_LOCK = Lock()
_DOCUMENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")

_ARABIC_PATTERN = re.compile(
    r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff"
    r"\ufb50-\ufdff\ufe70-\ufeff]"
)
_LATIN_PATTERN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]")
_TOKEN_PATTERN = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ']+")
_FRENCH_MARKERS = {
    "au",
    "aux",
    "avec",
    "dans",
    "de",
    "des",
    "du",
    "elle",
    "entre",
    "est",
    "et",
    "la",
    "le",
    "les",
    "pour",
    "que",
    "qui",
    "sont",
    "une",
}
_ENGLISH_MARKERS = {
    "a",
    "and",
    "are",
    "as",
    "at",
    "for",
    "from",
    "in",
    "is",
    "of",
    "on",
    "that",
    "the",
    "this",
    "to",
    "with",
}


class DocumentRouteNotFoundError(LookupError):
    """Raised when a document-scoped query has no active routing record."""


def validate_document_id_filter(document_id: str) -> str:
    cleaned = document_id.strip()
    if (
        not _DOCUMENT_ID_PATTERN.fullmatch(cleaned)
        or cleaned in {".", ".."}
        or "/" in cleaned
        or "\\" in cleaned
    ):
        raise ValueError("document_id is invalid")
    return cleaned


@dataclass(frozen=True)
class CollectionBackend:
    collection_name: str
    backend: str
    embedding_model: str
    query_prefix: str
    source: str


def detect_document_language(text: str) -> tuple[list[str], dict[str, Any]]:
    arabic_letters = len(_ARABIC_PATTERN.findall(text))
    latin_letters = len(_LATIN_PATTERN.findall(text))
    other_letters = sum(
        character.isalpha()
        and not _ARABIC_PATTERN.fullmatch(character)
        and not _LATIN_PATTERN.fullmatch(character)
        for character in text
    )
    tokens = [token.casefold() for token in _TOKEN_PATTERN.findall(text)]
    french_markers = sum(token in _FRENCH_MARKERS for token in tokens)
    english_markers = sum(token in _ENGLISH_MARKERS for token in tokens)
    french_diacritics = sum(
        character in "ÀÂÆÇÉÈÊËÎÏÔŒÙÛÜŸàâæçéèêëîïôœùûüÿ"
        for character in text
    )

    if arabic_letters and latin_letters:
        languages = ["ar", "fr" if french_markers >= 2 else "en"]
        classification = "mixed"
        confidence = "high"
    elif arabic_letters:
        languages = ["ar"]
        classification = "arabic"
        confidence = "high" if arabic_letters >= 10 else "medium"
    elif other_letters:
        languages = ["other"]
        classification = "other_non_english"
        confidence = "medium"
    elif french_diacritics or french_markers >= 2:
        languages = ["fr"]
        classification = "french"
        confidence = "high" if french_diacritics or french_markers >= 3 else "medium"
    elif latin_letters >= 20 and len(tokens) >= 4 and english_markers >= 1:
        languages = ["en"]
        classification = "english"
        confidence = "high"
    else:
        languages = []
        classification = "uncertain"
        confidence = "low"

    profile = {
        "method": LANGUAGE_DETECTOR_VERSION,
        "classification": classification,
        "confidence": confidence,
        "arabic_letters": arabic_letters,
        "latin_letters": latin_letters,
        "other_letters": other_letters,
        "token_count": len(tokens),
        "english_marker_count": english_markers,
        "french_marker_count": french_markers,
        "french_diacritic_count": french_diacritics,
    }
    return languages, profile


def select_embedding_backend(
    text: str,
    settings: Settings,
) -> tuple[list[str], dict[str, Any], CollectionBackend]:
    languages, profile = detect_document_language(text)
    confidently_english = (
        languages == ["en"]
        and profile["classification"] == "english"
        and profile["confidence"] == "high"
    )
    if confidently_english:
        backend = CollectionBackend(
            collection_name=settings.nomic_documents_collection,
            backend=GENERAL_NOMIC_BACKEND,
            embedding_model=settings.ollama_embed_model,
            query_prefix=QUERY_PREFIX,
            source="content_language_detection",
        )
    else:
        backend = CollectionBackend(
            collection_name=settings.bge_documents_collection,
            backend=GENERAL_BGE_BACKEND,
            embedding_model=settings.bge_embed_model,
            query_prefix="",
            source="content_language_detection",
        )
    return languages, profile, backend


def _read_registry(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"schema_version": 1, "documents": {}}
    try:
        registry = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise RuntimeError("Document routing registry is unreadable") from error
    if not isinstance(registry.get("documents"), dict):
        raise RuntimeError("Document routing registry is malformed")
    return registry


def _write_registry(path: Path, registry: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            prefix="document-routes-",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(registry, temporary, ensure_ascii=False, indent=2)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def register_document_route(
    settings: Settings,
    route_record: dict[str, Any],
) -> None:
    path = Path(settings.routing_registry_path)
    with _REGISTRY_LOCK:
        registry = _read_registry(path)
        registry["documents"][route_record["document_id"]] = route_record
        _write_registry(path, registry)


def remove_document_route(settings: Settings, document_id: str) -> bool:
    path = Path(settings.routing_registry_path)
    with _REGISTRY_LOCK:
        registry = _read_registry(path)
        if document_id not in registry["documents"]:
            return False
        del registry["documents"][document_id]
        _write_registry(path, registry)
        return True


def get_document_route(
    settings: Settings,
    document_id: str,
) -> dict[str, Any] | None:
    with _REGISTRY_LOCK:
        return _read_registry(Path(settings.routing_registry_path))[
            "documents"
        ].get(document_id)


def _compatibility_backends(
    settings: Settings,
    available_collection_names: set[str] | None = None,
) -> list[CollectionBackend]:
    if settings.corpus_version == "v2":
        return [
            CollectionBackend(
                collection_name=settings.qdrant_collection,
                backend=GENERAL_NOMIC_BACKEND,
                embedding_model=settings.ollama_embed_model,
                query_prefix=QUERY_PREFIX,
                source="promoted_corpus_v2",
            )
        ]
    available = (
        available_collection_names
        if available_collection_names is not None
        else (
            _settings_collection_names(settings)
            if settings.visual_parent_child_enabled
            else set()
        )
    )
    english_collection = (
        settings.visual_parent_child_collection
        if settings.visual_parent_child_collection in available
        else settings.multimodal_collection
    )
    return [
        CollectionBackend(
            collection_name=english_collection,
            backend=GENERAL_NOMIC_BACKEND,
            embedding_model=settings.ollama_embed_model,
            query_prefix=QUERY_PREFIX,
            source="existing_adopted_english_collection",
        ),
        CollectionBackend(
            collection_name=BGE_M3_COLLECTION,
            backend=GENERAL_BGE_BACKEND,
            embedding_model=settings.bge_embed_model,
            query_prefix="",
            source="existing_adopted_ai_terminology_collection",
        ),
        CollectionBackend(
            collection_name=SMART_ENERGY_BGE_M3_COLLECTION,
            backend=GENERAL_BGE_BACKEND,
            embedding_model=settings.bge_embed_model,
            query_prefix="",
            source="existing_adopted_smart_energy_collection",
        ),
        CollectionBackend(
            collection_name=settings.nomic_documents_collection,
            backend=GENERAL_NOMIC_BACKEND,
            embedding_model=settings.ollama_embed_model,
            query_prefix=QUERY_PREFIX,
            source="general_document_collection",
        ),
        CollectionBackend(
            collection_name=settings.bge_documents_collection,
            backend=GENERAL_BGE_BACKEND,
            embedding_model=settings.bge_embed_model,
            query_prefix="",
            source="general_document_collection",
        ),
    ]


def active_collection_backends(
    settings: Settings,
    available_collection_names: set[str] | None = None,
) -> list[CollectionBackend]:
    backends = _compatibility_backends(
        settings,
        available_collection_names,
    )
    registry = _read_registry(Path(settings.routing_registry_path))
    for record in registry["documents"].values():
        collection = record.get("collection_name")
        model = record.get("embedding_model")
        if not collection or not model:
            continue
        is_nomic = model == settings.ollama_embed_model
        backends.append(
            CollectionBackend(
                collection_name=collection,
                backend=(
                    GENERAL_NOMIC_BACKEND if is_nomic else GENERAL_BGE_BACKEND
                ),
                embedding_model=model,
                query_prefix=QUERY_PREFIX if is_nomic else "",
                source="document_routing_registry",
            )
        )
    unique = {}
    for backend in backends:
        unique.setdefault(backend.collection_name, backend)
    return list(unique.values())


def _existing_collection_names(
    qdrant_path: str,
    qdrant_url: str | None = None,
    qdrant_timeout_seconds: float = 10.0,
) -> set[str]:
    client = create_qdrant_client(
        path=qdrant_path,
        url=qdrant_url,
        timeout_seconds=qdrant_timeout_seconds,
    )
    try:
        return {
            collection.name
            for collection in client.get_collections().collections
        }
    finally:
        client.close()


def _backend_from_route(
    route: dict[str, Any],
    settings: Settings,
) -> CollectionBackend:
    collection_name = route.get("collection_name")
    embedding_model = route.get("embedding_model")
    if not isinstance(collection_name, str) or not collection_name:
        raise RuntimeError("Stored document routing metadata is incomplete")
    if not isinstance(embedding_model, str) or not embedding_model:
        raise RuntimeError("Stored document routing metadata is incomplete")
    is_nomic = embedding_model == settings.ollama_embed_model
    return CollectionBackend(
        collection_name=collection_name,
        backend=GENERAL_NOMIC_BACKEND if is_nomic else GENERAL_BGE_BACKEND,
        embedding_model=embedding_model,
        query_prefix=QUERY_PREFIX if is_nomic else "",
        source="document_routing_registry",
    )


def _normalized_catalog_filename(value: str) -> str:
    """Normalize a catalog filename for exact, case-insensitive matching."""

    cleaned = " ".join(value.strip().split()).casefold()
    return cleaned[:-4] if cleaned.endswith(".pdf") else cleaned


def resolve_catalog_document(
    *,
    settings: Settings,
    document_id: str | None = None,
    filename: str | None = None,
) -> dict[str, Any]:
    """Resolve one exact searchable document from the safe local catalog."""

    from app.catalog import build_coursepilot_catalog

    cleaned_document_id = (
        validate_document_id_filter(document_id)
        if document_id is not None
        else None
    )
    cleaned_filename = " ".join(str(filename or "").strip().split()) or None
    if cleaned_document_id is None and cleaned_filename is None:
        raise DocumentRouteNotFoundError(
            "Targeted recovery requires a catalog document ID or filename"
        )
    catalog = build_coursepilot_catalog(
        registry_path=Path(settings.routing_registry_path),
        chunks_directory=Path(settings.chunks_dir),
    )
    matches = []
    for record in catalog.get("documents") or []:
        if not isinstance(record, dict) or not record.get("searchable"):
            continue
        record_id = str(record.get("document_id") or "").strip()
        record_filename = str(record.get("filename") or "").strip()
        if not record_id or not record_filename:
            continue
        id_matches = (
            cleaned_document_id is None
            or record_id.casefold() == cleaned_document_id.casefold()
        )
        filename_matches = (
            cleaned_filename is None
            or _normalized_catalog_filename(record_filename)
            == _normalized_catalog_filename(cleaned_filename)
        )
        if id_matches and filename_matches:
            matches.append(record)
    if len(matches) != 1:
        raise DocumentRouteNotFoundError(
            "Targeted document did not resolve uniquely in the CoursePilot catalog"
        )
    return dict(matches[0])


def _collection_contains_document(
    *,
    settings: Settings,
    collection_name: str,
    document_id: str,
) -> bool:
    """Check exact payload membership without retrieving document content."""

    client = create_qdrant_client(
        path=settings.qdrant_path,
        url=settings.qdrant_url,
        timeout_seconds=settings.qdrant_timeout_seconds,
    )
    try:
        result = client.count(
            collection_name=collection_name,
            count_filter=models.Filter(
                must=[
                    models.FieldCondition(
                        key="document_id",
                        match=models.MatchValue(value=document_id),
                    )
                ]
            ),
            exact=True,
        )
        return bool(result.count)
    finally:
        client.close()


def _settings_collection_names(settings: Settings) -> set[str]:
    """Preserve the local test seam while enabling server-mode selection."""

    if settings.qdrant_url:
        return _existing_collection_names(
            settings.qdrant_path,
            settings.qdrant_url,
            settings.qdrant_timeout_seconds,
        )
    return _existing_collection_names(settings.qdrant_path)


def _catalog_backend(
    *,
    settings: Settings,
    document_id: str,
) -> CollectionBackend:
    """Resolve the adopted indexed backend for one cataloged document."""

    available = _settings_collection_names(settings)
    for backend in active_collection_backends(settings):
        if backend.collection_name not in available:
            continue
        if _collection_contains_document(
            settings=settings,
            collection_name=backend.collection_name,
            document_id=document_id,
        ):
            return backend
    raise DocumentRouteNotFoundError(
        "Cataloged document is not present in an active adopted collection"
    )


def retrieve_targeted_catalog_document(
    *,
    question: str,
    course: str | None,
    top_k: int,
    settings: Settings,
    document_id: str | None = None,
    filename: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Retrieve one exact catalog document for bounded evidence recovery only."""

    record = resolve_catalog_document(
        settings=settings,
        document_id=document_id,
        filename=filename,
    )
    canonical_document_id = validate_document_id_filter(record["document_id"])
    canonical_course = str(record.get("course") or "").strip() or None
    if course is not None and canonical_course is not None:
        if normalize_course(course) != normalize_course(canonical_course):
            raise DocumentRouteNotFoundError(
                "Targeted document does not belong to the requested course"
            )
    selected_course = canonical_course or course

    # Explicit uploaded-document routes remain authoritative. The Arabic
    # course route is also already exact-document capable without a registry.
    if get_document_route(settings, canonical_document_id) is not None or (
        selected_course == ARABIC_NARRATIVE_COURSE
    ):
        results, routing = retrieve_active_documents(
            question=question,
            course=selected_course,
            top_k=top_k,
            settings=settings,
            retrieval_strategy="dense",
            document_id=canonical_document_id,
        )
    else:
        backend = _catalog_backend(
            settings=settings,
            document_id=canonical_document_id,
        )
        candidates = _rank_backend_matches(
            question=question,
            backend=backend,
            settings=settings,
            course_key=(normalize_course(selected_course) if selected_course else None),
            document_id=canonical_document_id,
            parent_child_allowed=record.get("file_type") == "pdf",
        )
        deduplicated = _deduplicate_candidates(candidates)
        results = [
            {**candidate, "common_rerank_score": None}
            for candidate in deduplicated[: min(top_k, 5)]
        ]
        routing = {
            "strategy": TARGETED_CATALOG_SCOPED_STRATEGY,
            "first_stage_candidates_per_collection": (
                FIRST_STAGE_CANDIDATES_PER_COLLECTION
            ),
            "candidate_pool_limit": MAX_COMMON_RERANK_CANDIDATES,
            "candidate_count_before_deduplication": len(candidates),
            "candidate_count_after_deduplication": len(deduplicated),
            "candidate_count_reranked": 0,
            "first_stage_query_embedding_count": 1,
            "common_reranking_model": None,
            "final_embedding_model": backend.embedding_model,
            "course_filter": selected_course,
            "document_id_filter": canonical_document_id,
            "queried_backends": [
                {**asdict(backend), "candidate_count": len(candidates)}
            ],
            "raw_scores_compared_across_models": False,
        }
    return results, {
        **routing,
        "targeted_catalog_fallback": (
            routing.get("strategy") == TARGETED_CATALOG_SCOPED_STRATEGY
        ),
        "resolved_document_id": canonical_document_id,
        "resolved_filename": record["filename"],
        "resolved_course": selected_course,
    }


def _rank_backend_matches(
    *,
    question: str,
    backend: CollectionBackend,
    settings: Settings,
    course_key: str | None,
    document_id: str | None,
    query_vector: list[float] | None = None,
    parent_child_allowed: bool = True,
    candidate_limit: int | None = None,
    qdrant_client: QdrantClient | None = None,
) -> list[dict[str, Any]]:
    parent_child_triggered = (
        parent_child_allowed
        and settings.visual_parent_child_enabled
        and backend.backend == GENERAL_NOMIC_BACKEND
        and has_structural_visual_intent(question)
    )
    requested_limit = candidate_limit or FIRST_STAGE_CANDIDATES_PER_COLLECTION
    matches = retrieve_dense_matches(
        question=question,
        limit=(
            max(settings.visual_parent_child_candidate_pool, requested_limit)
            if parent_child_triggered
            else requested_limit
        ),
        qdrant_path=settings.qdrant_path,
        collection_name=backend.collection_name,
        ollama_base_url=settings.ollama_base_url,
        model=backend.embedding_model,
        batch_size=settings.embedding_batch_size,
        course_key=course_key,
        document_id=document_id,
        query_prefix=backend.query_prefix,
        query_vector=query_vector,
        exclude_content_types=(
            None
            if parent_child_triggered
            else (
                {"visual_atomic_child"}
                if settings.visual_parent_child_enabled
                else None
            )
        ),
        qdrant_client=qdrant_client,
        qdrant_url=settings.qdrant_url,
        qdrant_timeout_seconds=settings.qdrant_timeout_seconds,
    )
    if parent_child_triggered:
        matches = group_atomic_matches_to_parents(
            matches,
            limit=requested_limit,
        )
    return [
        {
            **match,
            "score": match["score"],
            "backend_score": match["score"],
            "original_backend_score": match["score"],
            "collection_name": backend.collection_name,
            "embedding_model": backend.embedding_model,
            "embedding_backend": backend.backend,
            "backend_rank": rank,
            "retrieval_sources": ["dense"],
            "parent_child_triggered": parent_child_triggered,
        }
        for rank, match in enumerate(matches, start=1)
    ]


def _deduplicate_candidates(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not candidates:
        return []
    return collapse_to_unique_pages(candidates, top_k=len(candidates))


def _combine_arabic_section_candidates(
    candidates: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group retrieved chunks into clean authoritative DOCX sections."""
    grouped: dict[tuple[str, int], dict[str, Any]] = {}
    order: list[tuple[str, int]] = []
    for candidate in candidates:
        key = (
            candidate["document_id"],
            candidate["unit_number"],
        )
        if key not in grouped:
            grouped[key] = {
                **candidate,
                "_texts": [],
                "_chunk_ids": [],
            }
            order.append(key)
        group = grouped[key]
        if candidate["text"] not in group["_texts"]:
            group["_texts"].append(candidate["text"])
        group["_chunk_ids"].append(candidate["chunk_id"])

    results = []
    for key in order:
        group = grouped[key]
        texts = group.pop("_texts")
        chunk_ids = group.pop("_chunk_ids")
        group["text"] = "\n\n".join(texts)
        group["matched_chunk_ids"] = chunk_ids
        group["matched_content_types"] = ["native_text"]
        results.append(group)
    return results


def _cosine_similarity(
    first: list[float],
    second: list[float],
) -> float:
    if len(first) != len(second) or not first:
        raise RuntimeError(
            "Common-space reranking returned incompatible vectors"
        )
    first_norm = sqrt(sum(value * value for value in first))
    second_norm = sqrt(sum(value * value for value in second))
    if first_norm == 0 or second_norm == 0:
        raise RuntimeError(
            "Common-space reranking returned a zero-length vector"
        )
    return (
        sum(
            first_value * second_value
            for first_value, second_value in zip(
                first,
                second,
                strict=True,
            )
        )
        / (first_norm * second_norm)
    )


def _score_candidates_in_common_bge_space(
    *,
    question: str,
    candidates: list[dict[str, Any]],
    settings: Settings,
    candidate_limit: int = MAX_COMMON_RERANK_CANDIDATES,
) -> list[dict[str, Any]]:
    bounded = candidates[:candidate_limit]
    if not bounded:
        return []
    vectors = vector_store.embed_texts(
        [question, *(candidate["text"] for candidate in bounded)],
        model=settings.bge_embed_model,
        ollama_base_url=settings.ollama_base_url,
        prefix="",
        batch_size=settings.embedding_batch_size,
    )
    query_vector = vectors[0]
    reranked = []
    for candidate_order, (candidate, candidate_vector) in enumerate(
        zip(bounded, vectors[1:], strict=True)
    ):
        common_score = _cosine_similarity(query_vector, candidate_vector)
        reranked.append(
            {
                **candidate,
                "score": common_score,
                "common_rerank_score": common_score,
                "_candidate_order": candidate_order,
            }
        )
    reranked.sort(
        key=lambda candidate: (
            -candidate["common_rerank_score"],
            candidate["backend_rank"],
            candidate["_candidate_order"],
        )
    )
    return [
        {
            key: value
            for key, value in candidate.items()
            if key != "_candidate_order"
        }
        for candidate in reranked
    ]


def _rerank_in_common_bge_space(
    *,
    question: str,
    candidates: list[dict[str, Any]],
    settings: Settings,
    top_k: int,
) -> list[dict[str, Any]]:
    reranked = _score_candidates_in_common_bge_space(
        question=question,
        candidates=candidates,
        settings=settings,
    )
    return reranked[: min(top_k, 5)]


def _global_candidates(
    *,
    question: str,
    course_key: str | None,
    settings: Settings,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    available = _settings_collection_names(settings)
    candidates = []
    queried = []
    backends = [
        backend
        for backend in active_collection_backends(settings)
        if backend.collection_name in available
    ]
    query_vectors: dict[tuple[str, str], list[float]] = {}
    for backend in backends:
        vector_key = (backend.embedding_model, backend.query_prefix)
        if vector_key not in query_vectors:
            query_vectors[vector_key] = vector_store.embed_texts(
                [question],
                model=backend.embedding_model,
                ollama_base_url=settings.ollama_base_url,
                prefix=backend.query_prefix,
                batch_size=settings.embedding_batch_size,
            )[0]
        ranking = _rank_backend_matches(
            question=question,
            backend=backend,
            settings=settings,
            course_key=course_key,
            document_id=None,
            query_vector=query_vectors[vector_key],
        )
        candidates.extend(ranking)
        queried.append(
            {
                **asdict(backend),
                "candidate_count": len(ranking),
            }
        )
    return candidates, queried


def retrieve_active_documents(
    *,
    question: str,
    course: str | None,
    top_k: int,
    settings: Settings,
    retrieval_strategy: str | None = None,
    document_id: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    strategy = retrieval_strategy or "dense"
    if strategy != "dense":
        raise ValueError(
            "General multi-backend retrieval currently supports dense retrieval only"
        )
    canonical_course = (
        {
            "database": "Database Systems",
            "llms": "Large Language Models",
        }.get(course.strip().casefold(), course)
        if course
        else None
    )
    course_key = normalize_course(canonical_course) if canonical_course else None
    validated_document_id = (
        validate_document_id_filter(document_id)
        if document_id is not None
        else None
    )

    if (
        settings.corpus_version == "v2"
        and settings.arabic_bge_m3_enabled
        and canonical_course == ARABIC_NARRATIVE_COURSE
    ):
        backend = CollectionBackend(
            collection_name=settings.arabic_bge_m3_collection,
            backend=GENERAL_BGE_BACKEND,
            embedding_model=ARABIC_BGE_MODEL,
            query_prefix="",
            source="corpus_v2_arabic_bge_m3",
        )
        if backend.collection_name not in _settings_collection_names(settings):
            raise RuntimeError("The Arabic BGE-M3 retrieval capability is unavailable")
        candidates = _rank_backend_matches(
            question=question,
            backend=backend,
            settings=settings,
            course_key=course_key,
            document_id=validated_document_id,
            parent_child_allowed=False,
        )
        deduplicated = _deduplicate_candidates(candidates)
        results = [
            {
                **candidate,
                "common_rerank_score": None,
            }
            for candidate in deduplicated[: min(top_k, 5)]
        ]
        queried = [
            {
                **asdict(backend),
                "candidate_count": len(candidates),
            }
        ]
        return results, {
            "strategy": "dense_course_specific_embedding",
            "first_stage_candidates_per_collection": (
                FIRST_STAGE_CANDIDATES_PER_COLLECTION
            ),
            "candidate_pool_limit": FIRST_STAGE_CANDIDATES_PER_COLLECTION,
            "candidate_count_before_deduplication": len(candidates),
            "candidate_count_after_deduplication": len(deduplicated),
            "candidate_count_reranked": 0,
            "first_stage_query_embedding_count": 1,
            "common_reranking_model": None,
            "final_embedding_model": backend.embedding_model,
            "course_filter": canonical_course,
            "active_course": canonical_course,
            "document_id_filter": validated_document_id,
            "queried_backends": queried,
            "raw_scores_compared_across_models": False,
            "corpus_version": settings.corpus_version,
            "vector_dimension": ARABIC_BGE_DIMENSION,
            "route_status": ARABIC_BGE_ROUTE_STATUS,
        }

    if (
        settings.corpus_version != "v2"
        and canonical_course == ARABIC_NARRATIVE_COURSE
    ):
        selected = selected_arabic_backend(
            nomic_model=settings.ollama_embed_model,
            bge_model=settings.bge_embed_model,
        )
        if selected is None:
            raise RuntimeError(
                "Arabic Narrative Elements retrieval decision is unavailable"
            )
        if selected.collection_name not in _settings_collection_names(settings):
            raise RuntimeError(
                "The Arabic Narrative Elements collection is unavailable"
            )
        backend = CollectionBackend(
            collection_name=selected.collection_name,
            backend=(
                GENERAL_NOMIC_BACKEND
                if selected.model_key == "nomic"
                else GENERAL_BGE_BACKEND
            ),
            embedding_model=selected.embedding_model,
            query_prefix=selected.query_prefix,
            source="frozen_arabic_narrative_course_route",
        )
        candidates = _rank_backend_matches(
            question=question,
            backend=backend,
            settings=settings,
            course_key=course_key,
            document_id=validated_document_id,
            parent_child_allowed=False,
        )
        grouped = _combine_arabic_section_candidates(candidates)
        results = [
            {
                **candidate,
                "common_rerank_score": None,
            }
            for candidate in grouped[: min(top_k, 5)]
        ]
        queried = [
            {
                **asdict(backend),
                "candidate_count": len(candidates),
            }
        ]
        return results, {
            "strategy": ARABIC_NARRATIVE_STRATEGY,
            "first_stage_candidates_per_collection": (
                FIRST_STAGE_CANDIDATES_PER_COLLECTION
            ),
            "candidate_pool_limit": FIRST_STAGE_CANDIDATES_PER_COLLECTION,
            "candidate_count_before_deduplication": len(candidates),
            "candidate_count_after_deduplication": len(grouped),
            "candidate_count_reranked": 0,
            "first_stage_query_embedding_count": 1,
            "common_reranking_model": None,
            "final_embedding_model": backend.embedding_model,
            "course_filter": canonical_course,
            "document_id_filter": validated_document_id,
            "queried_backends": queried,
            "raw_scores_compared_across_models": False,
            "frozen_model_decision": selected.model_key,
        }

    if validated_document_id is not None:
        route = get_document_route(settings, validated_document_id)
        if route is None:
            raise DocumentRouteNotFoundError
        backend = _backend_from_route(route, settings)
        if backend.collection_name not in _settings_collection_names(settings):
            raise RuntimeError("The routed document collection is unavailable")
        candidates = _rank_backend_matches(
            question=question,
            backend=backend,
            settings=settings,
            course_key=course_key,
            document_id=validated_document_id,
            parent_child_allowed=route.get("file_type") == "pdf",
        )
        deduplicated = _deduplicate_candidates(candidates)
        results = [
            {
                **candidate,
                "common_rerank_score": None,
            }
            for candidate in deduplicated[: min(top_k, 5)]
        ]
        queried = [
            {
                **asdict(backend),
                "candidate_count": len(candidates),
            }
        ]
        return results, {
            "strategy": DOCUMENT_SCOPED_STRATEGY,
            "first_stage_candidates_per_collection": (
                FIRST_STAGE_CANDIDATES_PER_COLLECTION
            ),
            "candidate_pool_limit": MAX_COMMON_RERANK_CANDIDATES,
            "candidate_count_before_deduplication": len(candidates),
            "candidate_count_after_deduplication": len(deduplicated),
            "candidate_count_reranked": 0,
            "first_stage_query_embedding_count": 1,
            "common_reranking_model": None,
            "final_embedding_model": backend.embedding_model,
            "course_filter": canonical_course,
            "document_id_filter": validated_document_id,
            "queried_backends": queried,
            "raw_scores_compared_across_models": False,
        }

    candidates, queried = _global_candidates(
        question=question,
        course_key=course_key,
        settings=settings,
    )
    deduplicated = _deduplicate_candidates(candidates)
    if settings.corpus_version == "v2":
        if not queried:
            raise RuntimeError("The promoted Corpus v2 collection is unavailable")
        results = sorted(
            deduplicated,
            key=lambda candidate: (
                -candidate["backend_score"],
                candidate["backend_rank"],
            ),
        )[: min(top_k, 5)]
        return results, {
            "strategy": SINGLE_CORPUS_STRATEGY,
            "first_stage_candidates_per_collection": (
                FIRST_STAGE_CANDIDATES_PER_COLLECTION
            ),
            "candidate_pool_limit": FIRST_STAGE_CANDIDATES_PER_COLLECTION,
            "candidate_count_before_deduplication": len(candidates),
            "candidate_count_after_deduplication": len(deduplicated),
            "candidate_count_reranked": 0,
            "first_stage_query_embedding_count": 1,
            "common_reranking_model": None,
            "final_embedding_model": settings.ollama_embed_model,
            "course_filter": canonical_course,
            "document_id_filter": None,
            "queried_backends": queried,
            "raw_scores_compared_across_models": False,
            "corpus_version": settings.corpus_version,
        }
    parent_child_used = any(
        candidate.get("parent_child_triggered")
        for candidate in deduplicated
    )
    candidate_models = {
        candidate["embedding_model"] for candidate in deduplicated
    }
    if (
        parent_child_used
        and candidate_models == {settings.ollama_embed_model}
    ):
        results = sorted(
            deduplicated,
            key=lambda candidate: (
                -candidate["backend_score"],
                candidate["backend_rank"],
            ),
        )[: min(top_k, 5)]
        return results, {
            "strategy": VISUAL_PARENT_CHILD_STRATEGY,
            "first_stage_candidates_per_collection": (
                settings.visual_parent_child_candidate_pool
            ),
            "candidate_pool_limit": (
                settings.visual_parent_child_candidate_pool
            ),
            "candidate_count_before_deduplication": len(candidates),
            "candidate_count_after_deduplication": len(deduplicated),
            "candidate_count_reranked": 0,
            "first_stage_query_embedding_count": len(
                {
                    (
                        backend["embedding_model"],
                        backend["query_prefix"],
                    )
                    for backend in queried
                    if backend["candidate_count"]
                }
            ),
            "common_reranking_model": None,
            "final_embedding_model": settings.ollama_embed_model,
            "course_filter": course,
            "document_id_filter": None,
            "queried_backends": queried,
            "raw_scores_compared_across_models": False,
            "visual_parent_child_enabled": True,
        }
    results = _rerank_in_common_bge_space(
        question=question,
        candidates=deduplicated,
        settings=settings,
        top_k=top_k,
    )
    return results, {
        "strategy": GLOBAL_RERANK_STRATEGY,
        "first_stage_candidates_per_collection": (
            FIRST_STAGE_CANDIDATES_PER_COLLECTION
        ),
        "candidate_pool_limit": MAX_COMMON_RERANK_CANDIDATES,
        "candidate_count_before_deduplication": len(candidates),
        "candidate_count_after_deduplication": len(deduplicated),
        "candidate_count_reranked": min(
            len(deduplicated),
            MAX_COMMON_RERANK_CANDIDATES,
        ),
        "first_stage_query_embedding_count": len(
            {
                (
                    backend["embedding_model"],
                    backend["query_prefix"],
                )
                for backend in queried
            }
        ),
        "common_reranking_model": settings.bge_embed_model,
        "final_embedding_model": settings.bge_embed_model,
        "course_filter": course,
        "document_id_filter": None,
        "queried_backends": queried,
        "raw_scores_compared_across_models": False,
    }
