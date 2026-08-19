from __future__ import annotations

import json
from pathlib import Path

from evaluation.score_corpus_v2_retrieval_baseline import (
    BASELINE_SHA256,
    DATASET_SHA256,
    build_verified_documents,
    citations_equivalent,
    sha256_file,
)


ROOT = Path(__file__).resolve().parents[1]


def _unit(document_id: str = "legacy", citation_unit: str = "page", number: int = 4):
    return {
        "document_id": document_id,
        "citation_unit": citation_unit,
        "unit_number": number,
    }


def _verified_record(**overrides):
    record = {
        "original_extension": ".ppt",
        "conversion_status": "success",
        "source_hash_unchanged": True,
        "pdf_readable": True,
        "slide_page_count_match": True,
        "source_slide_count": 12,
        "pdf_page_count": 12,
        "original_sha256": "a" * 64,
        "normalized_pdf_sha256": "b" * 64,
    }
    record.update(overrides)
    return record


def test_verified_legacy_ppt_page_slide_equivalence_passes():
    assert citations_equivalent(
        _unit(),
        _unit(citation_unit="slide"),
        {"legacy": _verified_record()},
    )


def test_different_unit_number_fails():
    assert not citations_equivalent(
        _unit(number=4),
        _unit(citation_unit="slide", number=5),
        {"legacy": _verified_record()},
    )


def test_different_document_fails():
    assert not citations_equivalent(
        _unit(document_id="legacy-a"),
        _unit(document_id="legacy-b", citation_unit="slide"),
        {"legacy-a": _verified_record()},
    )


def test_native_pdf_page_vs_slide_fails():
    assert not citations_equivalent(
        _unit(document_id="native-pdf"),
        _unit(document_id="native-pdf", citation_unit="slide"),
        {},
    )


def test_native_pptx_slide_vs_page_fails():
    assert not citations_equivalent(
        _unit(document_id="native-pptx", citation_unit="slide"),
        _unit(document_id="native-pptx", citation_unit="page"),
        {"native-pptx": _verified_record(original_extension=".pptx")},
    )


def test_unverified_conversion_fails():
    assert not citations_equivalent(
        _unit(),
        _unit(citation_unit="slide"),
        {"legacy": _verified_record(slide_page_count_match=False)},
    )


def test_strict_identical_citation_still_passes_without_provenance():
    assert citations_equivalent(_unit(), _unit(), {})


def test_real_frozen_inputs_map_only_verified_legacy_presentations():
    dataset = json.loads(
        (ROOT / "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json")
        .read_text(encoding="utf-8")
    )
    normalization = json.loads(
        (ROOT / "evaluation/results/corpus_normalization_manifest.json")
        .read_text(encoding="utf-8")
    )
    verified = build_verified_documents(dataset, normalization)
    assert len(verified) == 10
    assert all(record["original_extension"] == ".ppt" for record in verified.values())
    assert all(record["slide_page_count_match"] is True for record in verified.values())


def test_original_frozen_artifacts_remain_byte_identical():
    assert sha256_file(
        ROOT / "evaluation/datasets/coursepilot_corpus_v2_formal_baseline.json"
    ) == DATASET_SHA256
    assert sha256_file(
        ROOT / "evaluation/results/coursepilot_corpus_v2_retrieval_baseline.json"
    ) == BASELINE_SHA256
