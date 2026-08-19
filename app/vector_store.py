from collections.abc import Sequence
from collections import OrderedDict
from math import sqrt
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import ollama
from qdrant_client import QdrantClient, models

from app.lexical_search import retrieve_lexical_matches
from app.qdrant_connection import create_qdrant_client

DOCUMENT_PREFIX = "search_document: "
QUERY_PREFIX = "search_query: "
VALID_RETRIEVAL_STRATEGIES = (
    "dense",
    "mmr",
    "multi_query",
    "lexical",
    "hybrid",
)
DEFAULT_RETRIEVAL_STRATEGY = "dense"
DEFAULT_MMR_LAMBDA = 0.70
MMR_CANDIDATE_POOL_SIZE = 20
MULTI_QUERY_CANDIDATES_PER_QUERY = 10
RRF_K = 60
HYBRID_CANDIDATES_PER_RANKING = 20


def embed_texts(
    texts: Sequence[str],
    model: str,
    ollama_base_url: str,
    prefix: str,
    batch_size: int,
) -> list[list[float]]:
    client = ollama.Client(host=ollama_base_url)
    embeddings: list[list[float]] = []

    try:
        for start in range(0, len(texts), batch_size):
            inputs = [prefix + text for text in texts[start : start + batch_size]]
            response = client.embed(model=model, input=inputs)
            batch_embeddings = response.get("embeddings")
            if not isinstance(batch_embeddings, list) or len(batch_embeddings) != len(
                inputs
            ):
                raise RuntimeError("Ollama returned a malformed embedding response")
            embeddings.extend([list(vector) for vector in batch_embeddings])
    except ollama.ResponseError as error:
        raise RuntimeError(f"Ollama embedding failed: {error}") from error
    except (ConnectionError, OSError) as error:
        raise RuntimeError(f"Ollama is unavailable: {error}") from error

    if not embeddings:
        return []
    vector_size = len(embeddings[0])
    if vector_size == 0 or any(len(vector) != vector_size for vector in embeddings):
        raise RuntimeError("Ollama returned inconsistent embedding dimensions")
    return embeddings


def index_chunks(
    chunks: list[dict[str, Any]],
    qdrant_path: str,
    collection_name: str,
    ollama_base_url: str,
    model: str,
    batch_size: int,
    document_prefix: str = DOCUMENT_PREFIX,
) -> tuple[int, int]:
    if not chunks:
        return 0, 0

    embeddings = embed_texts(
        [chunk["text"] for chunk in chunks],
        model=model,
        ollama_base_url=ollama_base_url,
        prefix=document_prefix,
        batch_size=batch_size,
    )
    vector_size = len(embeddings[0])
    client = QdrantClient(path=qdrant_path)
    try:
        if client.collection_exists(collection_name):
            collection = client.get_collection(collection_name)
            configured_size = collection.config.params.vectors.size
            if configured_size != vector_size:
                raise RuntimeError(
                    f"Collection vector size is {configured_size}, "
                    f"but Ollama returned {vector_size}"
                )
        else:
            client.create_collection(
                collection_name=collection_name,
                vectors_config=models.VectorParams(
                    size=vector_size,
                    distance=models.Distance.COSINE,
                ),
            )

        points = [
            models.PointStruct(
                id=str(uuid5(NAMESPACE_URL, chunk["chunk_id"])),
                vector=embedding,
                payload=chunk,
            )
            for chunk, embedding in zip(chunks, embeddings, strict=True)
        ]
        for start in range(0, len(points), batch_size):
            client.upsert(
                collection_name=collection_name,
                points=points[start : start + batch_size],
                wait=True,
            )
    finally:
        client.close()

    return len(points), vector_size


def copy_collection_points(
    *,
    qdrant_path: str,
    source_collection: str,
    target_collection: str,
    batch_size: int,
) -> int:
    client = QdrantClient(path=qdrant_path)
    copied = 0
    try:
        if not client.collection_exists(source_collection):
            raise RuntimeError(
                f"Qdrant collection '{source_collection}' does not exist"
            )
        source = client.get_collection(source_collection)
        vectors = source.config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise RuntimeError("Only a single dense vector configuration is supported")
        if not client.collection_exists(target_collection):
            client.create_collection(
                collection_name=target_collection,
                vectors_config=models.VectorParams(
                    size=vectors.size,
                    distance=vectors.distance,
                ),
            )

        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=source_collection,
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            if points:
                client.upsert(
                    collection_name=target_collection,
                    points=[
                        models.PointStruct(
                            id=point.id,
                            vector=point.vector,
                            payload=point.payload,
                        )
                        for point in points
                    ],
                    wait=True,
                )
                copied += len(points)
            if offset is None:
                break
    finally:
        client.close()
    return copied


def copy_collection_points_by_content_type(
    *,
    qdrant_path: str,
    source_collection: str,
    target_collection: str,
    content_type: str,
    batch_size: int,
) -> int:
    """Copy cached vectors of one content type without embedding them again."""
    client = QdrantClient(path=qdrant_path)
    copied = 0
    try:
        if not client.collection_exists(source_collection):
            raise RuntimeError(
                f"Qdrant collection '{source_collection}' does not exist"
            )
        if not client.collection_exists(target_collection):
            raise RuntimeError(
                f"Qdrant collection '{target_collection}' does not exist"
            )
        source = client.get_collection(source_collection)
        target = client.get_collection(target_collection)
        source_vectors = source.config.params.vectors
        target_vectors = target.config.params.vectors
        if not isinstance(source_vectors, models.VectorParams) or not isinstance(
            target_vectors,
            models.VectorParams,
        ):
            raise RuntimeError("Only a single dense vector configuration is supported")
        if source_vectors.size != target_vectors.size:
            raise RuntimeError("Source and target vector dimensions differ")

        offset = None
        while True:
            points, offset = client.scroll(
                collection_name=source_collection,
                scroll_filter=models.Filter(
                    must=[
                        models.FieldCondition(
                            key="content_type",
                            match=models.MatchValue(value=content_type),
                        )
                    ]
                ),
                limit=batch_size,
                offset=offset,
                with_payload=True,
                with_vectors=True,
            )
            if points:
                client.upsert(
                    collection_name=target_collection,
                    points=[
                        models.PointStruct(
                            id=point.id,
                            vector=point.vector,
                            payload=point.payload,
                        )
                        for point in points
                    ],
                    wait=True,
                )
                copied += len(points)
            if offset is None:
                break
    finally:
        client.close()
    return copied


def _authoritative_unit_key(
    match: dict[str, Any],
) -> tuple[str, str, str, int]:
    course = match.get("course_key") or str(
        match.get("course", "")
    ).strip().casefold()
    document = match.get("document_id") or match["filename"].strip().casefold()
    citation_unit = str(match.get("citation_unit", "page"))
    unit_number = match.get("unit_number", match.get("page_number"))
    if not isinstance(unit_number, int) or unit_number < 1:
        raise ValueError("Retrieved evidence requires a 1-based citation unit")
    return course, document, citation_unit, unit_number


def collapse_to_unique_pages(
    matches: list[dict[str, Any]],
    top_k: int,
) -> list[dict[str, Any]]:
    grouped: OrderedDict[tuple[str, str, str, int], dict[str, Any]] = OrderedDict()
    for match in matches:
        key = _authoritative_unit_key(match)
        content_type = match.get("content_type", "native_text")
        if key not in grouped:
            grouped[key] = {
                **match,
                "_matched_content": {content_type: match["text"]},
            }
        else:
            grouped[key]["_matched_content"].setdefault(
                content_type,
                match["text"],
            )

    results = []
    for group in grouped.values():
        content = group.pop("_matched_content")
        content_types = [
            value
            for value in ("native_text", "visual_description")
            if value in content
        ]
        group["matched_content_types"] = content_types
        if len(content_types) > 1:
            group["text"] = "\n\n".join(
                (
                    "[Native text]\n" + content["native_text"],
                    "[Visual description]\n" + content["visual_description"],
                )
            )
        results.append(group)
        if len(results) == top_k:
            break
    return results


def reciprocal_rank_fusion(
    rankings: list[list[dict[str, Any]]],
    top_k: int,
    rrf_k: int = RRF_K,
) -> list[dict[str, Any]]:
    if top_k <= 0:
        return []
    if rrf_k < 0:
        raise ValueError("rrf_k must be nonnegative")

    fused: dict[tuple[str, str, str, int], dict[str, Any]] = {}
    first_seen = 0
    for ranking_index, ranking in enumerate(rankings):
        seen_in_ranking: set[tuple[str, str, str, int]] = set()
        for rank, match in enumerate(ranking, start=1):
            key = _authoritative_unit_key(match)
            content_type = match.get("content_type", "native_text")
            if key not in fused:
                fused[key] = {
                    "match": dict(match),
                    "score": 0.0,
                    "best_rank": rank,
                    "first_seen": first_seen,
                    "query_ranks": {},
                    "content": {},
                    "combined_text": None,
                    "content_types": set(),
                    "retrieval_sources": set(),
                }
                first_seen += 1
            entry = fused[key]
            match_content_types = match.get(
                "matched_content_types",
                [content_type],
            )
            entry["content_types"].update(match_content_types)
            if len(match_content_types) > 1:
                entry["combined_text"] = (
                    entry["combined_text"] or match["text"]
                )
            else:
                entry["content"].setdefault(content_type, match["text"])
            entry["retrieval_sources"].update(
                match.get("retrieval_sources", [])
            )
            if key in seen_in_ranking:
                continue
            seen_in_ranking.add(key)
            entry["score"] += 1.0 / (rrf_k + rank)
            entry["best_rank"] = min(entry["best_rank"], rank)
            entry["query_ranks"][str(ranking_index)] = rank

    ordered = sorted(
        fused.values(),
        key=lambda entry: (
            -entry["score"],
            entry["best_rank"],
            entry["first_seen"],
        ),
    )
    results = []
    for entry in ordered[:top_k]:
        result = entry["match"]
        content = entry["content"]
        content_types = [
            value
            for value in ("native_text", "visual_description")
            if value in entry["content_types"]
        ]
        content_types.extend(
            sorted(
                entry["content_types"]
                - {"native_text", "visual_description"}
            )
        )
        result["score"] = entry["score"]
        result["rrf_query_ranks"] = entry["query_ranks"]
        result["matched_content_types"] = content_types
        if entry["retrieval_sources"]:
            result["retrieval_sources"] = [
                source
                for source in ("dense", "lexical")
                if source in entry["retrieval_sources"]
            ]
        if entry["combined_text"]:
            result["text"] = entry["combined_text"]
        elif len(content_types) > 1:
            result["text"] = "\n\n".join(
                (
                    "[Native text]\n" + content["native_text"],
                    "[Visual description]\n" + content["visual_description"],
                )
            )
        elif content_types:
            result["text"] = content[content_types[0]]
        results.append(result)
    return results


def _metadata_filter(
    course_key: str | None,
    document_id: str | None = None,
    exclude_content_types: set[str] | None = None,
) -> models.Filter | None:
    conditions = []
    if course_key:
        conditions.append(
            models.FieldCondition(
                key="course_key",
                match=models.MatchValue(value=course_key),
            )
        )
    if document_id:
        conditions.append(
            models.FieldCondition(
                key="document_id",
                match=models.MatchValue(value=document_id),
            )
        )
    excluded = [
        models.FieldCondition(
            key="content_type",
            match=models.MatchValue(value=content_type),
        )
        for content_type in sorted(exclude_content_types or set())
    ]
    if not conditions and not excluded:
        return None
    return models.Filter(
        must=conditions or None,
        must_not=excluded or None,
    )


def _course_filter(course_key: str | None) -> models.Filter | None:
    return _metadata_filter(course_key)


def _cosine_similarity(first: Sequence[float], second: Sequence[float]) -> float:
    if len(first) != len(second) or not first:
        raise ValueError("MMR vectors must have the same nonzero dimension")
    dot_product = sum(a * b for a, b in zip(first, second, strict=True))
    first_norm = sqrt(sum(value * value for value in first))
    second_norm = sqrt(sum(value * value for value in second))
    if first_norm == 0 or second_norm == 0:
        raise ValueError("MMR vectors must have nonzero magnitude")
    return dot_product / (first_norm * second_norm)


def maximal_marginal_relevance(
    candidates: list[dict[str, Any]],
    top_k: int,
    lambda_value: float,
) -> list[dict[str, Any]]:
    if not 0 <= lambda_value <= 1:
        raise ValueError("MMR lambda must be between 0 and 1")
    if top_k <= 0 or not candidates:
        return []

    selected_indices = [0]
    selection_scores = {0: candidates[0]["score"]}
    remaining_indices = set(range(1, len(candidates)))

    while remaining_indices and len(selected_indices) < top_k:
        best_index = max(
            remaining_indices,
            key=lambda index: (
                lambda_value * candidates[index]["score"]
                - (1 - lambda_value)
                * max(
                    _cosine_similarity(
                        candidates[index]["_vector"],
                        candidates[selected_index]["_vector"],
                    )
                    for selected_index in selected_indices
                ),
                candidates[index]["score"],
                -index,
            ),
        )
        maximum_similarity = max(
            _cosine_similarity(
                candidates[best_index]["_vector"],
                candidates[selected_index]["_vector"],
            )
            for selected_index in selected_indices
        )
        selection_scores[best_index] = (
            lambda_value * candidates[best_index]["score"]
            - (1 - lambda_value) * maximum_similarity
        )
        selected_indices.append(best_index)
        remaining_indices.remove(best_index)

    selected = []
    for index in selected_indices:
        result = {
            key: value
            for key, value in candidates[index].items()
            if key != "_vector"
        }
        result["dense_rank"] = index + 1
        result["mmr_score"] = selection_scores[index]
        selected.append(result)
    return selected


def retrieve_chunk_candidates(
    question: str,
    candidate_pool_size: int,
    qdrant_path: str,
    collection_name: str,
    ollama_base_url: str,
    model: str,
    batch_size: int,
    course_key: str | None = None,
    qdrant_url: str | None = None,
    qdrant_timeout_seconds: float = 10.0,
) -> list[dict[str, Any]]:
    query_vector = embed_texts(
        [question],
        model=model,
        ollama_base_url=ollama_base_url,
        prefix=QUERY_PREFIX,
        batch_size=batch_size,
    )[0]

    client = create_qdrant_client(
        path=qdrant_path,
        url=qdrant_url,
        timeout_seconds=qdrant_timeout_seconds,
    )
    try:
        if not client.collection_exists(collection_name):
            raise RuntimeError(f"Qdrant collection '{collection_name}' does not exist")
        response = client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=_course_filter(course_key),
            limit=candidate_pool_size,
            with_payload=True,
            with_vectors=True,
        )
    finally:
        client.close()

    candidates = []
    for point in response.points:
        if not isinstance(point.vector, list):
            raise RuntimeError("Qdrant returned a malformed dense vector for MMR")
        candidates.append(
            {
                "score": point.score,
                "_vector": list(point.vector),
                **(point.payload or {}),
            }
        )
    return candidates


def retrieve_dense_matches(
    question: str,
    limit: int,
    qdrant_path: str,
    collection_name: str,
    ollama_base_url: str,
    model: str,
    batch_size: int,
    course_key: str | None = None,
    document_id: str | None = None,
    query_prefix: str = QUERY_PREFIX,
    query_vector: list[float] | None = None,
    exclude_content_types: set[str] | None = None,
    qdrant_client: QdrantClient | None = None,
    qdrant_url: str | None = None,
    qdrant_timeout_seconds: float = 10.0,
) -> list[dict[str, Any]]:
    resolved_query_vector = query_vector
    if resolved_query_vector is None:
        resolved_query_vector = embed_texts(
            [question],
            model=model,
            ollama_base_url=ollama_base_url,
            prefix=query_prefix,
            batch_size=batch_size,
        )[0]
    client = qdrant_client or create_qdrant_client(
        path=qdrant_path,
        url=qdrant_url,
        timeout_seconds=qdrant_timeout_seconds,
    )
    owns_client = qdrant_client is None
    try:
        if not client.collection_exists(collection_name):
            raise RuntimeError(f"Qdrant collection '{collection_name}' does not exist")
        response = client.query_points(
            collection_name=collection_name,
            query=resolved_query_vector,
            query_filter=_metadata_filter(
                course_key,
                document_id,
                exclude_content_types,
            ),
            limit=limit,
            with_payload=True,
            with_vectors=False,
        )
    finally:
        if owns_client:
            client.close()
    return [
        {"score": point.score, **(point.payload or {})}
        for point in response.points
    ]


def retrieve_chunks(
    question: str,
    top_k: int,
    qdrant_path: str,
    collection_name: str,
    ollama_base_url: str,
    model: str,
    batch_size: int,
    course_key: str | None = None,
    retrieval_strategy: str | None = None,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    candidate_pool_size: int = MMR_CANDIDATE_POOL_SIZE,
    unique_pages: bool = False,
    multi_query_subqueries: list[str] | None = None,
    query_prefix: str = QUERY_PREFIX,
    qdrant_url: str | None = None,
    qdrant_timeout_seconds: float = 10.0,
) -> list[dict[str, Any]]:
    strategy = retrieval_strategy or DEFAULT_RETRIEVAL_STRATEGY
    if strategy not in VALID_RETRIEVAL_STRATEGIES:
        valid = ", ".join(VALID_RETRIEVAL_STRATEGIES)
        raise ValueError(f"retrieval_strategy must be one of: {valid}")

    if strategy == "mmr":
        candidates = retrieve_chunk_candidates(
            question=question,
            candidate_pool_size=(
                max(candidate_pool_size, top_k * 10)
                if unique_pages
                else max(candidate_pool_size, top_k)
            ),
            qdrant_path=qdrant_path,
            collection_name=collection_name,
            ollama_base_url=ollama_base_url,
            model=model,
            batch_size=batch_size,
            course_key=course_key,
            qdrant_url=qdrant_url,
            qdrant_timeout_seconds=qdrant_timeout_seconds,
        )
        if unique_pages:
            candidates = collapse_to_unique_pages(
                candidates,
                max(candidate_pool_size, top_k * 10),
            )
        selected = maximal_marginal_relevance(
            candidates=candidates,
            top_k=top_k,
            lambda_value=mmr_lambda,
        )
        return selected

    if strategy == "multi_query" and multi_query_subqueries:
        queries = [question, *multi_query_subqueries]
        rankings = [
            retrieve_dense_matches(
                question=query,
                limit=MULTI_QUERY_CANDIDATES_PER_QUERY,
                qdrant_path=qdrant_path,
                collection_name=collection_name,
                ollama_base_url=ollama_base_url,
                model=model,
                batch_size=batch_size,
                course_key=course_key,
                qdrant_url=qdrant_url,
                qdrant_timeout_seconds=qdrant_timeout_seconds,
            )
            for query in queries
        ]
        return reciprocal_rank_fusion(
            rankings,
            top_k=min(top_k, 5),
        )

    if strategy == "lexical":
        return retrieve_lexical_matches(
            question=question,
            limit=min(top_k, 5),
            qdrant_path=qdrant_path,
            collection_name=collection_name,
            course_key=course_key,
        )

    if strategy == "hybrid":
        dense_ranking = collapse_to_unique_pages(
            retrieve_dense_matches(
                question=question,
                limit=max(
                    HYBRID_CANDIDATES_PER_RANKING * 5,
                    candidate_pool_size,
                ),
                qdrant_path=qdrant_path,
                collection_name=collection_name,
                ollama_base_url=ollama_base_url,
                model=model,
                batch_size=batch_size,
                course_key=course_key,
                qdrant_url=qdrant_url,
                qdrant_timeout_seconds=qdrant_timeout_seconds,
            ),
            HYBRID_CANDIDATES_PER_RANKING,
        )
        dense_ranking = [
            {**match, "retrieval_sources": ["dense"]}
            for match in dense_ranking
        ]
        lexical_ranking = retrieve_lexical_matches(
            question=question,
            limit=HYBRID_CANDIDATES_PER_RANKING,
            qdrant_path=qdrant_path,
            collection_name=collection_name,
            course_key=course_key,
        )
        return reciprocal_rank_fusion(
            [dense_ranking, lexical_ranking],
            top_k=min(top_k, 5),
        )

    matches = retrieve_dense_matches(
        question=question,
        limit=(
            max(candidate_pool_size, top_k * 10)
            if unique_pages
            else top_k
        ),
        qdrant_path=qdrant_path,
        collection_name=collection_name,
        ollama_base_url=ollama_base_url,
        model=model,
        batch_size=batch_size,
        course_key=course_key,
        query_prefix=query_prefix,
        qdrant_url=qdrant_url,
        qdrant_timeout_seconds=qdrant_timeout_seconds,
    )
    if unique_pages:
        return collapse_to_unique_pages(matches, top_k)
    return matches
