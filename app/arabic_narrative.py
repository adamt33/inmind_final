import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.vector_store import (
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    index_chunks,
    retrieve_dense_matches,
)

COURSE = "Arabic Narrative Elements"
COURSE_KEY = "arabic_narrative_elements"
NOMIC_COLLECTION = "coursepilot_arabic_narrative_full_nomic"
BGE_M3_COLLECTION = "coursepilot_arabic_narrative_full_bge_m3"
RETRIEVAL_RESULT = Path(
    "evaluation/results/arabic_narrative_full_retrieval.json"
)


@dataclass(frozen=True)
class ArabicNarrativeBackend:
    model_key: str
    collection_name: str
    embedding_model: str
    document_prefix: str
    query_prefix: str


def backend_for_model(
    model_key: str,
    *,
    nomic_model: str = "nomic-embed-text:latest",
    bge_model: str = "bge-m3:latest",
) -> ArabicNarrativeBackend:
    if model_key == "nomic":
        return ArabicNarrativeBackend(
            model_key=model_key,
            collection_name=NOMIC_COLLECTION,
            embedding_model=nomic_model,
            document_prefix=DOCUMENT_PREFIX,
            query_prefix=QUERY_PREFIX,
        )
    if model_key == "bge_m3":
        return ArabicNarrativeBackend(
            model_key=model_key,
            collection_name=BGE_M3_COLLECTION,
            embedding_model=bge_model,
            document_prefix="",
            query_prefix="",
        )
    raise ValueError("model_key must be 'nomic' or 'bge_m3'")


def index_frozen_chunks(
    *,
    model_key: str,
    chunks: list[dict[str, Any]],
    qdrant_path: str,
    ollama_base_url: str,
    nomic_model: str,
    bge_model: str,
    batch_size: int,
) -> tuple[int, int]:
    backend = backend_for_model(
        model_key,
        nomic_model=nomic_model,
        bge_model=bge_model,
    )
    return index_chunks(
        chunks=chunks,
        qdrant_path=qdrant_path,
        collection_name=backend.collection_name,
        ollama_base_url=ollama_base_url,
        model=backend.embedding_model,
        batch_size=batch_size,
        document_prefix=backend.document_prefix,
    )


def retrieve_frozen_chunks(
    *,
    question: str,
    model_key: str,
    limit: int,
    qdrant_path: str,
    ollama_base_url: str,
    nomic_model: str,
    bge_model: str,
    batch_size: int,
) -> list[dict[str, Any]]:
    backend = backend_for_model(
        model_key,
        nomic_model=nomic_model,
        bge_model=bge_model,
    )
    return retrieve_dense_matches(
        question=question,
        limit=limit,
        qdrant_path=qdrant_path,
        collection_name=backend.collection_name,
        ollama_base_url=ollama_base_url,
        model=backend.embedding_model,
        batch_size=batch_size,
        course_key=COURSE_KEY,
        query_prefix=backend.query_prefix,
    )


def selected_backend(
    *,
    result_path: Path = RETRIEVAL_RESULT,
    nomic_model: str = "nomic-embed-text:latest",
    bge_model: str = "bge-m3:latest",
) -> ArabicNarrativeBackend | None:
    if not result_path.exists():
        return None
    try:
        result = json.loads(result_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    if result.get("status") != "complete":
        return None
    model_key = result.get("routing_decision", {}).get("selected_model")
    if model_key not in {"nomic", "bge_m3"}:
        return None
    return backend_for_model(
        model_key,
        nomic_model=nomic_model,
        bge_model=bge_model,
    )
