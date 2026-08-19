import hashlib
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any
from uuid import NAMESPACE_URL, uuid5

from qdrant_client import QdrantClient

from app.chunking import chunk_extraction
from app.multilingual_embeddings import (
    detect_languages,
    identical_chunk_fingerprint,
)
from app.vector_store import (
    DOCUMENT_PREFIX,
    QUERY_PREFIX,
    index_chunks,
    retrieve_dense_matches,
)

SMART_ENERGY_COURSE = "Multilingual Smart Energy"
SMART_ENERGY_FILENAME = "multilingual_smart_energy_notes.txt"
SMART_ENERGY_NOMIC_COLLECTION = "coursepilot_smart_energy_nomic"
SMART_ENERGY_BGE_M3_COLLECTION = "coursepilot_smart_energy_bge_m3"
ENTRY_PATTERN = re.compile(
    r"(?ms)^(ENTRY (?P<number>[1-6])\s+—[^\n]*)\n(?P<text>.*?)(?=^ENTRY [1-6]\s+—|\Z)"
)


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


def prepare_smart_energy_artifacts(
    *,
    source_path: Path,
    extracted_dir: Path,
    chunks_dir: Path,
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    source_bytes = source_path.read_bytes()
    source_text = source_bytes.decode("utf-8")
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    document_id = str(
        uuid5(
            NAMESPACE_URL,
            f"coursepilot:multilingual-smart-energy:{source_sha256}",
        )
    )
    extraction_path = extracted_dir / f"{document_id}.json"
    chunk_path = chunks_dir / f"{document_id}.json"

    existing = []
    for path in extracted_dir.glob("*.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if record.get("filename") == SMART_ENERGY_FILENAME:
            existing.append((path, record))
    if len(existing) > 1:
        raise RuntimeError("Smart Energy document has multiple extraction records")
    if existing:
        existing_path, extraction = existing[0]
        if existing_path != extraction_path:
            raise RuntimeError("Smart Energy document ID is inconsistent")
        if extraction.get("source_sha256") != source_sha256:
            raise RuntimeError("Smart Energy extraction source hash changed")
        if not chunk_path.exists():
            raise RuntimeError("Smart Energy extraction is missing its chunk record")
        return (
            extraction,
            json.loads(chunk_path.read_text(encoding="utf-8")),
            extraction_path,
            chunk_path,
        )

    pages = []
    for match in ENTRY_PATTERN.finditer(source_text):
        entry_number = int(match.group("number"))
        entry_marker = f"ENTRY {entry_number}"
        text = f"{match.group(1)}\n{match.group('text').strip()}"
        pages.append(
            {
                "page_number": entry_number,
                "entry_number": entry_number,
                "entry_marker": entry_marker,
                "citation_unit": "entry",
                "text": text,
                "character_count": len(text),
                "extraction_status": "text",
                "languages": detect_languages(text),
            }
        )
    if [page["entry_number"] for page in pages] != list(range(1, 7)):
        raise ValueError("Smart Energy source must contain ENTRY 1 through ENTRY 6")

    extraction = {
        "document_id": document_id,
        "filename": SMART_ENERGY_FILENAME,
        "course": SMART_ENERGY_COURSE,
        "status": "extracted",
        "source_type": "utf-8 text",
        "citation_unit": "entry",
        "total_pages": len(pages),
        "total_entries": len(pages),
        "text_pages": len(pages),
        "low_text_pages": [],
        "empty_pages": [],
        "total_characters": sum(page["character_count"] for page in pages),
        "warning": None,
        "source_sha256": source_sha256,
        "language_metadata": {
            "languages": ["ar", "fr", "en"],
            "method": "Declared source languages plus Unicode script detection",
        },
        "pages": pages,
    }
    chunk_record = chunk_extraction(
        extraction,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    entry_metadata = {
        page["page_number"]: page for page in pages
    }
    for chunk in chunk_record["chunks"]:
        page = entry_metadata[chunk["page_number"]]
        chunk.update(
            {
                "entry_number": page["entry_number"],
                "entry_marker": page["entry_marker"],
                "citation_unit": "entry",
                "source_type": "utf-8 text",
                "languages": ["ar", "fr", "en"],
            }
        )
    chunk_record["total_entries"] = len(pages)
    chunk_record["citation_unit"] = "entry"
    chunk_record["source_sha256"] = source_sha256
    chunk_record["chunk_fingerprint"] = identical_chunk_fingerprint(
        chunk_record["chunks"]
    )
    if len(chunk_record["chunks"]) != 6:
        raise RuntimeError(
            "Smart Energy entry-preserving chunking must produce six chunks"
        )

    _write_json_atomically(chunk_path, chunk_record)
    _write_json_atomically(extraction_path, extraction)
    return extraction, chunk_record, extraction_path, chunk_path


def smart_energy_model_configuration(model_key: str) -> dict[str, str]:
    if model_key == "nomic":
        return {
            "canonical_model": "nomic-embed-text",
            "runtime_model": "nomic-embed-text:latest",
            "document_prefix": DOCUMENT_PREFIX,
            "query_prefix": QUERY_PREFIX,
            "collection_name": SMART_ENERGY_NOMIC_COLLECTION,
        }
    if model_key == "bge_m3":
        return {
            "canonical_model": "BAAI/bge-m3",
            "runtime_model": "bge-m3:latest",
            "document_prefix": "",
            "query_prefix": "",
            "collection_name": SMART_ENERGY_BGE_M3_COLLECTION,
        }
    raise ValueError("model_key must be nomic or bge_m3")


def index_smart_energy_chunks(
    *,
    model_key: str,
    chunks: list[dict[str, Any]],
    qdrant_path: str,
    ollama_base_url: str,
    batch_size: int,
) -> dict[str, Any]:
    configuration = smart_energy_model_configuration(model_key)
    started = time.perf_counter()
    indexed, dimension = index_chunks(
        chunks=chunks,
        qdrant_path=qdrant_path,
        collection_name=configuration["collection_name"],
        ollama_base_url=ollama_base_url,
        model=configuration["runtime_model"],
        batch_size=batch_size,
        document_prefix=configuration["document_prefix"],
    )
    elapsed = time.perf_counter() - started
    client = QdrantClient(path=qdrant_path)
    try:
        point_count = client.count(
            collection_name=configuration["collection_name"],
            exact=True,
        ).count
    finally:
        client.close()
    if indexed != 6 or point_count != 6:
        raise RuntimeError("Smart Energy collection must contain exactly six chunks")
    return {
        **configuration,
        "indexed_chunks": indexed,
        "point_count": point_count,
        "vector_dimension": dimension,
        "indexing_seconds": elapsed,
    }


def retrieve_smart_energy_chunks(
    *,
    question: str,
    model_key: str,
    top_k: int,
    qdrant_path: str,
    ollama_base_url: str,
    batch_size: int,
) -> tuple[list[dict[str, Any]], float]:
    configuration = smart_energy_model_configuration(model_key)
    started = time.perf_counter()
    matches = retrieve_dense_matches(
        question=question,
        limit=min(top_k, 5),
        qdrant_path=qdrant_path,
        collection_name=configuration["collection_name"],
        ollama_base_url=ollama_base_url,
        model=configuration["runtime_model"],
        batch_size=batch_size,
        query_prefix=configuration["query_prefix"],
    )
    return matches, time.perf_counter() - started
