import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from app.chunking import chunk_extraction
from app.core.config import Settings
from evaluation.ingest_corpus_manifest import (
    CorpusManifestError,
    CorpusSafetyError,
    RunnerComponents,
    RunnerConfig,
    SafetyBoundaries,
    apply_manifest_metadata,
    resolved_course,
    run_ingestion,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_file(root: Path, relative_path: str, content: bytes) -> str:
    path = root / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return _sha256(path)


def _entry(
    root: Path,
    index: int,
    *,
    course: str = "Electronics",
    original_extension: str = ".pdf",
    canonical_extension: str | None = None,
    normalization_status: str = "native_original",
) -> dict[str, Any]:
    canonical_extension = canonical_extension or original_extension
    source_relative = f"data/source_documents/{course}/document-{index}{original_extension}"
    canonical_relative = (
        f"data/normalized_documents/{course}/document-{index}{canonical_extension}"
        if normalization_status == "normalized_legacy_ppt_to_pdf"
        else source_relative
    )
    source_hash = _write_file(
        root,
        source_relative,
        f"source-{index}-{original_extension}".encode(),
    )
    if canonical_relative == source_relative:
        canonical_hash = source_hash
    else:
        canonical_hash = _write_file(
            root,
            canonical_relative,
            f"canonical-{index}-{canonical_extension}".encode(),
        )
    source_citation_unit = (
        "slide" if original_extension in {".ppt", ".pptx"} else "page"
    )
    return {
        "document_id": f"cp2-document-{index:03d}",
        "course": course,
        "title": f"Document {index}",
        "filename": Path(source_relative).name,
        "canonical_filename": Path(canonical_relative).name,
        "canonical_ingestion_path": canonical_relative,
        "original_source_path": source_relative,
        "original_extension": original_extension,
        "canonical_extension": canonical_extension,
        "source_sha256": source_hash,
        "canonical_sha256": canonical_hash,
        "citation_unit": "page" if canonical_extension == ".pdf" else source_citation_unit,
        "source_citation_unit": source_citation_unit,
        "normalization_status": normalization_status,
        "original_slide_count": (
            1 if normalization_status == "normalized_legacy_ppt_to_pdf" else None
        ),
        "original_page_count": None,
        "canonical_page_count": 1 if canonical_extension == ".pdf" else None,
        "normalized_page_count": (
            1 if normalization_status == "normalized_legacy_ppt_to_pdf" else None
        ),
        "slide_page_equivalence_verified": (
            True if normalization_status == "normalized_legacy_ppt_to_pdf" else None
        ),
    }


def _frozen_fixture(root: Path) -> tuple[Path, str, list[dict[str, Any]]]:
    documents = [
        _entry(
            root,
            0,
            course="Computer Programming",
            original_extension=".ppt",
            canonical_extension=".pdf",
            normalization_status="normalized_legacy_ppt_to_pdf",
        ),
        _entry(root, 1, course="LLMs"),
        _entry(root, 2, course="Database"),
        _entry(
            root,
            3,
            course="Data structures",
            original_extension=".pptx",
        ),
    ]
    documents.extend(_entry(root, index) for index in range(4, 141))
    manifest_path = root / "evaluation/results/coursepilot_corpus_v2_manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps({"documents": documents}, indent=2) + "\n",
        encoding="utf-8",
    )
    return manifest_path, _sha256(manifest_path), documents


def _settings() -> Settings:
    return Settings(_env_file=None)


def _boundaries(root: Path) -> SafetyBoundaries:
    return SafetyBoundaries(
        live_qdrant_path=root / "live/qdrant",
        live_chunks_dir=root / "live/chunks",
        live_extracted_dir=root / "live/extracted",
        live_upload_dir=root / "live/uploads",
        live_routing_registry=root / "live/document_routes.json",
    )


def _config(root: Path, manifest: Path, manifest_hash: str) -> RunnerConfig:
    return RunnerConfig(
        manifest_path=manifest,
        expected_sha256=manifest_hash,
        qdrant_path=root / "candidate/qdrant",
        collection="coursepilot_corpus_v2_test",
        embedding_model="nomic-embed-text:latest",
        metadata_root=root / "candidate/metadata",
        project_root=root,
    )


class FakeRuntime:
    def __init__(
        self,
        *,
        collection_exists: bool = False,
        failing_document_id: str | None = None,
    ) -> None:
        self.exists = collection_exists
        self.failing_document_id = failing_document_id
        self.extraction_calls: list[dict[str, Any]] = []
        self.index_calls: list[dict[str, Any]] = []

    def collection_exists(self, _path: Path, _collection: str) -> bool:
        return self.exists

    def extract(self, **kwargs: Any) -> dict[str, Any]:
        self.extraction_calls.append(dict(kwargs))
        document_id = kwargs["document_id"]
        if document_id == self.failing_document_id:
            raise RuntimeError("secret provider payload must not be persisted")
        filename = kwargs["filename"]
        course = kwargs["course"]
        if Path(filename).suffix.casefold() == ".pptx":
            units = [
                {
                    "unit_number": 1,
                    "slide_number": 1,
                    "citation_unit": "slide",
                    "slide_title": "Title",
                    "page_number": None,
                    "text": "A searchable presentation slide.",
                }
            ]
            return {
                "document_id": document_id,
                "filename": filename,
                "course": course,
                "file_type": "pptx",
                "citation_unit": "slide",
                "status": "extracted",
                "units": units,
            }
        pages = [
            {
                "page_number": 1,
                "unit_number": 1,
                "citation_unit": "page",
                "text": "A searchable PDF page.",
            }
        ]
        return {
            "document_id": document_id,
            "filename": filename,
            "course": course,
            "file_type": "pdf",
            "citation_unit": "page",
            "status": "extracted",
            "total_pages": 1,
            "pages": pages,
        }

    def index(self, **kwargs: Any) -> tuple[int, int]:
        self.index_calls.append(dict(kwargs))
        self.exists = True
        return len(kwargs["chunks"]), 768

    def components(self) -> RunnerComponents:
        return RunnerComponents(
            extractor=self.extract,
            chunker=chunk_extraction,
            indexer=self.index,
            collection_exists=self.collection_exists,
        )


def test_correct_frozen_manifest_is_accepted_with_fake_indexing(tmp_path: Path) -> None:
    manifest, manifest_hash, documents = _frozen_fixture(tmp_path)
    runtime = FakeRuntime()

    status = run_ingestion(
        _config(tmp_path, manifest, manifest_hash),
        settings=_settings(),
        boundaries=_boundaries(tmp_path),
        components=runtime.components(),
    )

    assert len(status["documents"]) == 141
    assert all(record["status"] == "success" for record in status["documents"].values())
    assert len(runtime.index_calls) == 141
    assert {call["chunks"][0]["document_id"] for call in runtime.index_calls} == {
        entry["document_id"] for entry in documents
    }
    assert status["vision_enabled"] is False
    assert status["ocr_enabled"] is False
    assert all("vision" not in call and "ocr" not in call for call in runtime.extraction_calls)


def test_wrong_manifest_sha_is_rejected(tmp_path: Path) -> None:
    manifest, _manifest_hash, _ = _frozen_fixture(tmp_path)
    with pytest.raises(CorpusManifestError, match="SHA-256"):
        run_ingestion(
            _config(tmp_path, manifest, "0" * 64),
            settings=_settings(),
            boundaries=_boundaries(tmp_path),
            components=FakeRuntime().components(),
        )


def test_changed_canonical_file_hash_is_rejected(tmp_path: Path) -> None:
    manifest, manifest_hash, documents = _frozen_fixture(tmp_path)
    (tmp_path / documents[0]["canonical_ingestion_path"]).write_bytes(b"changed")
    with pytest.raises(CorpusManifestError, match="document SHA-256 mismatch"):
        run_ingestion(
            _config(tmp_path, manifest, manifest_hash),
            settings=_settings(),
            boundaries=_boundaries(tmp_path),
            components=FakeRuntime().components(),
        )


def test_live_qdrant_path_is_rejected(tmp_path: Path) -> None:
    manifest, manifest_hash, _ = _frozen_fixture(tmp_path)
    config = _config(tmp_path, manifest, manifest_hash)
    config = RunnerConfig(
        **{**config.__dict__, "qdrant_path": _boundaries(tmp_path).live_qdrant_path}
    )
    with pytest.raises(CorpusSafetyError, match="live Qdrant"):
        run_ingestion(
            config,
            settings=_settings(),
            boundaries=_boundaries(tmp_path),
            components=FakeRuntime().components(),
        )


def test_live_metadata_root_is_rejected(tmp_path: Path) -> None:
    manifest, manifest_hash, _ = _frozen_fixture(tmp_path)
    config = _config(tmp_path, manifest, manifest_hash)
    config = RunnerConfig(
        **{**config.__dict__, "metadata_root": _boundaries(tmp_path).live_chunks_dir}
    )
    with pytest.raises(CorpusSafetyError, match="live metadata"):
        run_ingestion(
            config,
            settings=_settings(),
            boundaries=_boundaries(tmp_path),
            components=FakeRuntime().components(),
        )


def test_existing_unowned_target_collection_is_rejected(tmp_path: Path) -> None:
    manifest, manifest_hash, _ = _frozen_fixture(tmp_path)
    with pytest.raises(CorpusSafetyError, match="already exists"):
        run_ingestion(
            _config(tmp_path, manifest, manifest_hash),
            settings=_settings(),
            boundaries=_boundaries(tmp_path),
            components=FakeRuntime(collection_exists=True).components(),
        )


def test_normalized_ppt_pdf_uses_authoritative_slide_citations(tmp_path: Path) -> None:
    _manifest, _hash, documents = _frozen_fixture(tmp_path)
    entry = documents[0]
    extraction = FakeRuntime().extract(
        path=tmp_path / entry["canonical_ingestion_path"],
        document_id=entry["document_id"],
        filename=entry["canonical_filename"],
        course=entry["course"],
    )

    prepared = apply_manifest_metadata(extraction, entry)

    assert prepared["file_type"] == "pdf"
    assert prepared["citation_unit"] == "slide"
    assert prepared["pages"][0]["citation_unit"] == "slide"
    assert prepared["pages"][0]["unit_number"] == prepared["pages"][0]["page_number"] == 1
    assert prepared["original_filename"].endswith(".ppt")
    assert prepared["original_extension"] == ".ppt"
    assert prepared["source_citation_unit"] == "slide"


def test_native_pdf_remains_a_page_citation(tmp_path: Path) -> None:
    entry = _entry(tmp_path, 1)
    extraction = FakeRuntime().extract(
        path=tmp_path / entry["canonical_ingestion_path"],
        document_id=entry["document_id"],
        filename=entry["canonical_filename"],
        course=entry["course"],
    )
    prepared = apply_manifest_metadata(extraction, entry)
    assert prepared["citation_unit"] == "page"
    assert prepared["pages"][0]["citation_unit"] == "page"


def test_native_pptx_remains_a_slide_citation(tmp_path: Path) -> None:
    entry = _entry(tmp_path, 3, original_extension=".pptx")
    extraction = FakeRuntime().extract(
        path=tmp_path / entry["canonical_ingestion_path"],
        document_id=entry["document_id"],
        filename=entry["canonical_filename"],
        course=entry["course"],
    )
    prepared = apply_manifest_metadata(extraction, entry)
    assert prepared["citation_unit"] == "slide"
    assert prepared["units"][0]["citation_unit"] == "slide"


@pytest.mark.parametrize(
    ("source_course", "expected"),
    [
        ("LLMs", "Large Language Models"),
        ("Database", "Database Systems"),
        ("Electronics", "Electronics"),
    ],
)
def test_only_known_course_aliases_are_applied(
    source_course: str,
    expected: str,
) -> None:
    assert resolved_course(source_course) == expected


@pytest.mark.parametrize(
    ("source_course", "expected_course"),
    [
        ("LLMs", "Large Language Models"),
        ("Database", "Database Systems"),
    ],
)
def test_alias_is_applied_while_source_course_is_retained(
    tmp_path: Path,
    source_course: str,
    expected_course: str,
) -> None:
    entry = _entry(tmp_path, 1, course=source_course)
    extraction = FakeRuntime().extract(
        path=tmp_path / entry["canonical_ingestion_path"],
        document_id=entry["document_id"],
        filename=entry["canonical_filename"],
        course=expected_course,
    )
    prepared = apply_manifest_metadata(extraction, entry)
    assert prepared["course"] == expected_course
    assert prepared["source_course"] == source_course


def test_successful_documents_are_not_reindexed_on_resume(tmp_path: Path) -> None:
    manifest, manifest_hash, _ = _frozen_fixture(tmp_path)
    runtime = FakeRuntime()
    config = _config(tmp_path, manifest, manifest_hash)

    first = run_ingestion(
        config,
        settings=_settings(),
        boundaries=_boundaries(tmp_path),
        components=runtime.components(),
    )
    second = run_ingestion(
        config,
        settings=_settings(),
        boundaries=_boundaries(tmp_path),
        components=runtime.components(),
    )

    assert first["documents"] == second["documents"]
    assert len(runtime.index_calls) == 141
    assert len(runtime.extraction_calls) == 141


def test_failed_document_is_recorded_without_raw_error_or_secret(tmp_path: Path) -> None:
    manifest, manifest_hash, documents = _frozen_fixture(tmp_path)
    failed_id = documents[7]["document_id"]
    runtime = FakeRuntime(failing_document_id=failed_id)
    config = _config(tmp_path, manifest, manifest_hash)

    status = run_ingestion(
        config,
        settings=_settings(),
        boundaries=_boundaries(tmp_path),
        components=runtime.components(),
    )

    failed = status["documents"][failed_id]
    assert failed["status"] == "failed"
    assert failed["error_category"] == "extraction_runtimeerror"
    saved = (config.metadata_root / "ingestion_status.json").read_text(encoding="utf-8")
    assert "secret provider payload" not in saved
    assert sum(record["status"] == "success" for record in status["documents"].values()) == 140
