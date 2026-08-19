from __future__ import annotations

import hashlib
import json
from pathlib import Path

import fitz
import httpx
import pytest

import evaluation.multimodal_candidate as candidate
from app.core.config import Settings
from app.generation import GenerationOutput
from evaluation.evaluation_environment import load_qwen_evaluation_environment
from evaluation.judges.qwen_generation_judge import QwenJudgeConfig
from evaluation.multimodal_candidate import (
    EvidenceMode,
    MultimodalCandidateError,
    RenderedUnit,
    decide_evidence_mode,
    render_retrieved_unit,
    render_saved_top_five,
    select_nonvisual_controls,
)
from evaluation.run_multimodal_candidate_evaluation import (
    GeminiMultimodalGenerator,
    VISUAL_MANIFEST,
    collect_candidate_row,
    run_rows,
)
from evaluation.run_multimodal_generation_judge import QwenMultimodalJudge


def _context(rank: int, *, file_type: str = "pdf", unit: str = "page") -> dict:
    return {
        "source_id": f"S{rank}",
        "rank": rank,
        "score": 1.0 / rank,
        "course": "Signals and Systems",
        "source_course": "Signals and Systems",
        "filename": f"lecture-{rank}.{file_type}",
        "document_id": f"doc-{rank}",
        "file_type": file_type,
        "page_number": rank if file_type == "pdf" else None,
        "citation_unit": unit,
        "unit_number": rank,
        "chunk_id": f"chunk-{rank}",
        "text": f"context {rank}",
        "text_sha256": hashlib.sha256(f"context {rank}".encode()).hexdigest(),
    }


def test_evidence_mode_contract_uses_safe_inputs_and_text_control() -> None:
    contexts = [_context(1)]
    visual = decide_evidence_mode(
        question="Explain the circuit diagram.",
        course="Electronics",
        retrieved_metadata=contexts,
    )
    text = decide_evidence_mode(
        question="Define encapsulation.",
        course="Computer Programming",
        retrieved_metadata=contexts,
    )
    assert visual.mode is EvidenceMode.TEXT_AND_IMAGE
    assert text.mode is EvidenceMode.TEXT_ONLY


def test_nonvisual_control_selection_is_deterministic() -> None:
    rows = [
        {
            "query_id": f"Q{i:02d}",
            "visual_dependency": False,
            "expected_courses": [f"Course {i % 3}"],
        }
        for i in range(30)
    ]
    first = select_nonvisual_controls(rows, 26)
    second = select_nonvisual_controls(rows, 26)
    assert [row["query_id"] for row in first] == [row["query_id"] for row in second]


def test_exact_top_five_selection_has_no_ground_truth_input(tmp_path: Path) -> None:
    contexts = [_context(rank) for rank in range(1, 7)]
    manifest = {item["document_id"]: {"document_id": item["document_id"]} for item in contexts}
    observed = []

    def fake_renderer(*, context, manifest_entry, cache_root):
        del manifest_entry, cache_root
        observed.append((context["document_id"], context["unit_number"]))
        return RenderedUnit(b"png", {"source_id": context["source_id"]})

    rendered = render_saved_top_five(
        contexts=contexts,
        manifest_by_id=manifest,
        renderer=fake_renderer,
        cache_root=tmp_path,
    )
    assert len(rendered) == 5
    assert observed == [(f"doc-{rank}", rank) for rank in range(1, 6)]


def test_pdf_render_is_hashed_deterministic_and_preserves_normalized_slide(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_root = tmp_path / "repo"
    pdf = source_root / "data" / "normalized_documents" / "Signals" / "lecture.pdf"
    pdf.parent.mkdir(parents=True)
    document = fitz.open()
    document.new_page().insert_text((72, 72), "slide one")
    document.new_page().insert_text((72, 72), "slide two")
    document.save(pdf)
    document.close()
    monkeypatch.setattr(candidate, "ROOT", source_root)
    context = {
        **_context(2),
        "document_id": "normalized-doc",
        "filename": "lecture.ppt",
        "file_type": "pdf",
        "citation_unit": "slide",
        "unit_number": 2,
        "page_number": 2,
    }
    entry = {
        "document_id": "normalized-doc",
        "canonical_ingestion_path": "data/normalized_documents/Signals/lecture.pdf",
        "canonical_sha256": candidate.sha256_file(pdf),
        "normalization_status": "normalized_legacy_ppt_to_pdf",
        "filename": "lecture.ppt",
        "original_extension": ".ppt",
    }
    first = render_retrieved_unit(context=context, manifest_entry=entry, cache_root=tmp_path / "cache")
    second = render_retrieved_unit(context=context, manifest_entry=entry, cache_root=tmp_path / "cache")
    assert first.image_bytes == second.image_bytes
    assert first.metadata["citation_unit"] == "slide"
    assert first.metadata["unit_number"] == first.metadata["page_number"] == 2
    assert first.metadata["rendered_image_sha256"] == hashlib.sha256(first.image_bytes).hexdigest()
    assert not any("Users" in str(value) for value in first.metadata.values())


def test_native_pdf_remains_page_and_unsupported_format_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_root = tmp_path / "repo"
    source = source_root / "data" / "file.pdf"
    source.parent.mkdir(parents=True)
    document = fitz.open()
    document.new_page().insert_text((72, 72), "page")
    document.save(source)
    document.close()
    monkeypatch.setattr(candidate, "ROOT", source_root)
    entry = {
        "document_id": "doc-1",
        "canonical_ingestion_path": "data/file.pdf",
        "canonical_sha256": candidate.sha256_file(source),
        "normalization_status": "native_original",
        "filename": "file.pdf",
        "original_extension": ".pdf",
    }
    rendered = render_retrieved_unit(
        context=_context(1), manifest_entry=entry, cache_root=tmp_path / "cache"
    )
    assert rendered.metadata["citation_unit"] == "page"
    bad = {**_context(1, file_type="docx", unit="section"), "document_id": "doc-1"}
    with pytest.raises(MultimodalCandidateError, match="unsupported_visual_format"):
        render_retrieved_unit(context=bad, manifest_entry=entry, cache_root=tmp_path / "cache2")


def test_gemini_request_contains_images_and_preserves_contract() -> None:
    captured = {}

    class Response:
        parsed = GenerationOutput(answerable=True, answer="Supported.", used_source_ids=["S1"])
        usage_metadata = type(
            "Usage", (), {"prompt_token_count": 10, "candidates_token_count": 3, "total_token_count": 13}
        )()

    class Models:
        def generate_content(self, **kwargs):
            captured.update(kwargs)
            return Response()

    generator = object.__new__(GeminiMultimodalGenerator)
    generator.model = "gemini-3.5-flash-lite"
    generator.minimum_call_interval_seconds = 0.0
    generator._last_call_started = None
    generator.last_wait_seconds = 0.0
    generator._client = type("Client", (), {"models": Models()})()
    context = _context(1)
    rendered = RenderedUnit(
        b"valid-png-bytes",
        {
            "source_id": "S1",
            "citation_unit": "page",
            "unit_number": 1,
            "mime_type": "image/png",
        },
    )
    result = generator.generate(question="Explain the diagram.", contexts=[context], rendered=[rendered])
    assert result.output.answer == "Supported."
    assert len(captured["contents"]) == 3
    assert captured["config"].response_schema is GenerationOutput


class FakeGenerator:
    model = "gemini-3.5-flash-lite"

    def __init__(self) -> None:
        self.calls = 0

    def generate(self, **_kwargs):
        from evaluation.run_multimodal_candidate_evaluation import GeminiCandidateResult

        self.calls += 1
        return GeminiCandidateResult(
            output=GenerationOutput(answerable=True, answer="Grounded.", used_source_ids=["S1"]),
            usage={"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            model=self.model,
        )


def test_candidate_citation_preservation_and_safe_resume(tmp_path: Path) -> None:
    case = {
        "query_id": "Q",
        "question": "Explain the diagram.",
        "expected_courses": ["Signals and Systems"],
    }
    context = _context(1)
    text_row = {
        "contexts": [context],
        "context_set_fingerprint_sha256": "a" * 64,
        "condition": "course_filtered",
    }
    generator = FakeGenerator()

    def fake_renderer(*, context, manifest_entry, cache_root):
        del manifest_entry, cache_root
        return RenderedUnit(
            b"png",
            {
                "source_id": context["source_id"],
                "rank": context["rank"],
                "document_id": context["document_id"],
                "filename": context["filename"],
                "file_type": context["file_type"],
                "citation_unit": context["citation_unit"],
                "unit_number": context["unit_number"],
                "page_number": context["page_number"],
                "source_sha256": "b" * 64,
                "rendered_image_sha256": hashlib.sha256(b"png").hexdigest(),
                "width": 1,
                "height": 1,
                "mime_type": "image/png",
                "render_version": "test",
                "cache_key": "key",
                "normalization_status": "native_original",
                "original_filename": context["filename"],
                "original_extension": ".pdf",
            },
        )

    row, _ = collect_candidate_row(
        case=case,
        text_row=text_row,
        manifest_by_id={"doc-1": {"document_id": "doc-1"}},
        generator=generator,
        input_hashes={"dataset": "x"},
        renderer=fake_renderer,
    )
    assert row["status"] == "success"
    assert row["citations"][0]["document_id"] == "doc-1"
    assert "text" not in row["visual_evidence"][0]


def test_full_runner_resume_does_not_repeat_successful_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import evaluation.run_multimodal_candidate_evaluation as runner

    output = tmp_path / "rows.jsonl"
    monkeypatch.setattr(runner, "VISUAL_MANIFEST", tmp_path / "visual.json")
    generator = FakeGenerator()

    def fake_renderer(*, context, manifest_entry, cache_root):
        del manifest_entry, cache_root
        return RenderedUnit(
            b"png",
            {
                "source_id": context["source_id"],
                "rank": context["rank"],
                "document_id": context["document_id"],
                "filename": context["filename"],
                "file_type": context["file_type"],
                "citation_unit": context["citation_unit"],
                "unit_number": context["unit_number"],
                "page_number": context["page_number"],
                "source_sha256": "b" * 64,
                "rendered_image_sha256": hashlib.sha256(b"png").hexdigest(),
                "width": 1,
                "height": 1,
                "mime_type": "image/png",
                "render_version": "test",
                "cache_key": "key",
                "normalization_status": "native_original",
                "original_filename": context["filename"],
                "original_extension": ".pdf",
            },
        )

    run_rows(
        query_ids=["CV2-F-SS-03"],
        output_path=output,
        generator=generator,
        renderer=fake_renderer,
    )
    run_rows(
        query_ids=["CV2-F-SS-03"],
        output_path=output,
        generator=generator,
        renderer=fake_renderer,
    )
    assert generator.calls == 1


def test_qwen_multimodal_wire_request_and_strict_response() -> None:
    captured = {}
    canonical = {
        "query_id": "Q",
        "faithfulness": {"score": 5, "reason": "Supported.", "unsupported_claims": []},
        "correctness": {"score": 4, "reason": "Mostly correct.", "missing_or_incorrect_facts": []},
        "relevance": {"score": 5, "reason": "Direct."},
        "abstention_detected": False,
        "abstention_appropriate": False,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        captured.update(body)
        return httpx.Response(
            200,
            json={
                "model": "qwen3.7-plus-2026-05-26",
                "choices": [{"message": {"content": json.dumps(canonical)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            },
        )

    config = QwenJudgeConfig(
        api_key="secret-not-persisted",
        base_url="https://example.test/v1",
        model="qwen3.7-plus-2026-05-26",
        timeout_seconds=10,
    )
    item = {
        "query_id": "Q",
        "question": "Question",
        "answerability": "answerable",
        "retrieved_contexts": [{"source_id": "S1", "text": "Evidence"}],
        "generated_answer": "Answer",
        "concise_reference_answer": "Reference",
        "reference_factual_checklist": ["Fact"],
    }
    with QwenMultimodalJudge(config, transport=httpx.MockTransport(handler)) as judge:
        result = judge.judge(
            item,
            [
                {
                    "source_id": "S1",
                    "citation_unit": "page",
                    "unit_number": 1,
                    "mime_type": "image/png",
                    "image_bytes": b"png",
                }
            ],
        )
    assert result.judgment.faithfulness.score == 5
    user_content = captured["messages"][1]["content"]
    assert any(part["type"] == "image_url" for part in user_content)
    assert captured["enable_thinking"] is False
    assert "secret-not-persisted" not in json.dumps(result.judgment.model_dump())


def test_production_settings_ignore_isolated_qwen_fields(tmp_path: Path) -> None:
    env_file = tmp_path / ".env.qwen"
    env_file.write_text(
        "QWEN_API_KEY=x\nQWEN_BASE_URL=https://example.test/v1\n"
        "QWEN_JUDGE_MODEL=qwen3.7-plus-2026-05-26\nQWEN_JUDGE_TIMEOUT_SECONDS=60\n",
        encoding="utf-8",
    )
    values = load_qwen_evaluation_environment({}, env_path=env_file)
    assert QwenJudgeConfig.from_environment(values).model == "qwen3.7-plus-2026-05-26"
    assert Settings(_env_file=None).generation_model == "gemini-3.5-flash-lite"
