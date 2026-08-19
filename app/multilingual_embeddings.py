import hashlib
import json
import re
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

import ollama
from qdrant_client import QdrantClient

from app.chunking import chunk_extraction
from app.ingestion import extract_pdf
from app.vector_store import (
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    collapse_to_unique_pages,
    index_chunks,
    retrieve_dense_matches,
)

NOMIC_COLLECTION = "coursepilot_ai_terms_nomic"
BGE_M3_COLLECTION = "coursepilot_ai_terms_bge_m3"
EXPERIMENT_COLLECTIONS = (NOMIC_COLLECTION, BGE_M3_COLLECTION)
DICTIONARY_COURSE = "AI Terminology"
DICTIONARY_FILENAME = "SDAIA_Arabic_English_AI_Dictionary.pdf"

_ARABIC_PATTERN = re.compile(
    r"[\u0600-\u06ff\u0750-\u077f\u08a0-\u08ff"
    r"\ufb50-\ufdff\ufe70-\ufeff]"
)
_LATIN_PATTERN = re.compile(r"[A-Za-z]")


@dataclass(frozen=True)
class EmbeddingModelSpec:
    key: str
    canonical_name: str
    runtime_model: str
    document_prefix: str
    query_prefix: str
    collection_name: str


MODEL_SPECS = {
    "nomic": EmbeddingModelSpec(
        key="nomic",
        canonical_name="nomic-embed-text",
        runtime_model="nomic-embed-text:latest",
        document_prefix=DOCUMENT_PREFIX,
        query_prefix=QUERY_PREFIX,
        collection_name=NOMIC_COLLECTION,
    ),
    "bge_m3": EmbeddingModelSpec(
        key="bge_m3",
        canonical_name="BAAI/bge-m3",
        runtime_model="bge-m3:latest",
        document_prefix="",
        query_prefix="",
        collection_name=BGE_M3_COLLECTION,
    ),
}


def detect_languages(text: str) -> list[str]:
    languages = []
    if _ARABIC_PATTERN.search(text):
        languages.append("ar")
    if _LATIN_PATTERN.search(text):
        languages.append("en")
    return languages


def model_spec(model_key: str) -> EmbeddingModelSpec:
    try:
        return MODEL_SPECS[model_key]
    except KeyError as error:
        valid = ", ".join(MODEL_SPECS)
        raise ValueError(f"model_key must be one of: {valid}") from error


def embedding_prefix(model_key: str, input_kind: str) -> str:
    spec = model_spec(model_key)
    if input_kind == "document":
        return spec.document_prefix
    if input_kind == "query":
        return spec.query_prefix
    raise ValueError("input_kind must be document or query")


def dictionary_document_id(pdf_path: Path) -> tuple[str, str]:
    source_sha256 = hashlib.sha256(pdf_path.read_bytes()).hexdigest()
    document_id = str(
        uuid5(
            NAMESPACE_URL,
            f"coursepilot:ai-terminology:{source_sha256}",
        )
    )
    return document_id, source_sha256


def identical_chunk_fingerprint(chunks: list[dict[str, Any]]) -> str:
    identity = [
        {
            "chunk_id": chunk["chunk_id"],
            "page_number": chunk["page_number"],
            "text": chunk["text"],
        }
        for chunk in chunks
    ]
    encoded = json.dumps(
        identity,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_json_atomically(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            prefix=f"{path.stem}-",
            dir=path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(value, temporary, ensure_ascii=False, indent=2)
        temporary_path.replace(path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def prepare_dictionary_artifacts(
    *,
    pdf_path: Path,
    extracted_dir: Path,
    chunks_dir: Path,
    low_text_threshold: int,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    document_id, source_sha256 = dictionary_document_id(pdf_path)
    extraction_path = extracted_dir / f"{document_id}.json"
    chunk_path = chunks_dir / f"{document_id}.json"

    existing_records = []
    for path in extracted_dir.glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("filename") == DICTIONARY_FILENAME:
            existing_records.append((path, record))
    if len(existing_records) > 1:
        raise RuntimeError("Dictionary has more than one extraction record")
    if existing_records:
        existing_path, extraction = existing_records[0]
        if existing_path != extraction_path:
            raise RuntimeError("Dictionary extraction uses an unexpected document ID")
        if extraction.get("source_sha256") != source_sha256:
            raise RuntimeError("Dictionary extraction source hash does not match the PDF")
        if not chunk_path.exists():
            raise RuntimeError("Dictionary extraction exists without its chunk record")
        chunks = json.loads(chunk_path.read_text(encoding="utf-8"))
        return extraction, chunks, extraction_path, chunk_path

    extraction = extract_pdf(
        pdf_path=pdf_path,
        document_id=document_id,
        filename=DICTIONARY_FILENAME,
        course=DICTIONARY_COURSE,
        low_text_threshold=low_text_threshold,
    )
    extraction["source_sha256"] = source_sha256
    extraction["language_metadata"] = {
        "languages": ["ar", "en"],
        "method": "Unicode script detection on native PDF text",
    }
    for page in extraction["pages"]:
        page["languages"] = detect_languages(page["text"])

    chunk_record = chunk_extraction(
        extraction,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    page_languages = {
        page["page_number"]: page["languages"]
        for page in extraction["pages"]
    }
    for chunk in chunk_record["chunks"]:
        chunk["languages"] = detect_languages(chunk["text"])
        chunk["page_languages"] = page_languages[chunk["page_number"]]
    chunk_record["source_sha256"] = source_sha256
    chunk_record["chunk_fingerprint"] = identical_chunk_fingerprint(
        chunk_record["chunks"]
    )

    if extraction["total_pages"] != len(extraction["pages"]):
        raise RuntimeError("Dictionary extraction page count is inconsistent")
    if not chunk_record["chunks"]:
        raise RuntimeError("Dictionary extraction produced no chunks")
    if sorted(chunk_record["skipped_pages"]) != sorted(
        extraction["empty_pages"]
    ):
        raise RuntimeError("Skipped pages do not match native-text-empty pages")

    _write_json_atomically(chunk_path, chunk_record)
    _write_json_atomically(extraction_path, extraction)
    return extraction, chunk_record, extraction_path, chunk_path


def validate_experiment_collection(collection_name: str) -> None:
    if collection_name not in EXPERIMENT_COLLECTIONS:
        valid = ", ".join(EXPERIMENT_COLLECTIONS)
        raise ValueError(f"Experimental collection must be one of: {valid}")


def is_valid_dictionary_citation(
    match: dict[str, Any],
    total_pages: int = 148,
) -> bool:
    return (
        match.get("filename") == DICTIONARY_FILENAME
        and match.get("course") == DICTIONARY_COURSE
        and isinstance(match.get("page_number"), int)
        and 1 <= match["page_number"] <= total_pages
        and bool(match.get("chunk_id"))
        and bool(match.get("document_id"))
    )


def probe_embedding_model(
    *,
    model_key: str,
    sample_text: str,
    ollama_base_url: str,
) -> dict[str, Any]:
    spec = model_spec(model_key)
    client = ollama.Client(host=ollama_base_url)
    started = time.perf_counter()
    response = client.embed(
        model=spec.runtime_model,
        input=[spec.document_prefix + sample_text],
    )
    wall_seconds = time.perf_counter() - started
    embeddings = response.get("embeddings")
    if not isinstance(embeddings, list) or len(embeddings) != 1:
        raise RuntimeError("Ollama returned a malformed embedding probe")
    vector = embeddings[0]
    if not isinstance(vector, list) or not vector:
        raise RuntimeError("Ollama returned an empty embedding probe")
    load_duration = response.get("load_duration", 0)
    return {
        "wall_seconds": wall_seconds,
        "reported_load_seconds": (
            float(load_duration) / 1_000_000_000
            if load_duration
            else None
        ),
        "dimension": len(vector),
    }


def index_experiment_chunks(
    *,
    model_key: str,
    chunks: list[dict[str, Any]],
    qdrant_path: str,
    ollama_base_url: str,
    batch_size: int,
) -> dict[str, Any]:
    spec = model_spec(model_key)
    validate_experiment_collection(spec.collection_name)
    started = time.perf_counter()
    indexed_count, vector_size = index_chunks(
        chunks=chunks,
        qdrant_path=qdrant_path,
        collection_name=spec.collection_name,
        ollama_base_url=ollama_base_url,
        model=spec.runtime_model,
        batch_size=batch_size,
        document_prefix=spec.document_prefix,
    )
    indexing_seconds = time.perf_counter() - started
    client = QdrantClient(path=qdrant_path)
    try:
        point_count = client.count(
            collection_name=spec.collection_name,
            exact=True,
        ).count
    finally:
        client.close()
    if point_count != len(chunks) or indexed_count != len(chunks):
        raise RuntimeError(
            f"Collection '{spec.collection_name}' does not contain "
            "exactly the shared chunk set"
        )
    return {
        "collection_name": spec.collection_name,
        "indexed_chunks": indexed_count,
        "point_count": point_count,
        "vector_dimension": vector_size,
        "indexing_seconds": indexing_seconds,
    }


def retrieve_experiment_pages(
    *,
    question: str,
    model_key: str,
    top_k: int,
    qdrant_path: str,
    ollama_base_url: str,
    batch_size: int,
) -> tuple[list[dict[str, Any]], float]:
    spec = model_spec(model_key)
    validate_experiment_collection(spec.collection_name)
    started = time.perf_counter()
    matches = retrieve_dense_matches(
        question=question,
        limit=max(50, top_k * 10),
        qdrant_path=qdrant_path,
        collection_name=spec.collection_name,
        ollama_base_url=ollama_base_url,
        model=spec.runtime_model,
        batch_size=batch_size,
        course_key=None,
        query_prefix=spec.query_prefix,
    )
    pages = collapse_to_unique_pages(matches, min(top_k, 5))
    elapsed = time.perf_counter() - started
    return pages, elapsed
