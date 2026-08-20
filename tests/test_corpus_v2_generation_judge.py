from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from pydantic import ValidationError

from evaluation.judges.qwen_generation_judge import (
    DEFAULT_MODEL,
    GenerationJudgment,
    JudgeResult,
    JudgeUsage,
    ProviderWireCompatibilityError,
    ProviderWireJudgment,
    QwenGenerationJudge,
    QwenJudgeConfig,
    TechnicalJudgeError,
    WIRE_ADAPTER_VERSION,
    build_judge_messages,
    normalize_provider_wire,
)
from evaluation.run_qwen_judge_canary import run_canary_row
from evaluation.run_qwen_judge_diagnostic import inspect_response
from evaluation.run_corpus_v2_generation_judge_repair_v4 import (
    ConciseReasonJudge,
    assemble_v4_rows,
    sentence_count,
)
from evaluation.run_corpus_v2_generation_judge import (
    _calibration_selection,
    atomic_write_jsonl,
    build_calibration_artifact,
    judge_row,
    load_jsonl,
    run_judging,
    sha256_file,
    summarize_judgments,
    verify_sha256,
)
from evaluation.run_human_judge_calibration import (
    agreement_metrics,
    confusion_matrix,
    quadratic_weighted_kappa,
)


def _judgment(
    query_id: str,
    *,
    faithfulness: int = 5,
    correctness: int = 5,
    relevance: int = 5,
    abstention: bool = False,
) -> GenerationJudgment:
    return GenerationJudgment.model_validate(
        {
            "query_id": query_id,
            "faithfulness": {
                "score": faithfulness,
                "reason": "Supported.",
                "unsupported_claims": [],
            },
            "correctness": {
                "score": correctness,
                "reason": "Matches facts.",
                "missing_or_incorrect_facts": [],
            },
            "relevance": {"score": relevance, "reason": "Direct."},
            "abstention_detected": abstention,
            "abstention_appropriate": False,
        }
    )


def _row(index: int, *, abstention: bool = False) -> dict:
    courses = [
        "Arabic Narrative Elements",
        "Computer Programming",
        "Data Structures",
        "Database Systems",
        "Deep Learning",
        "Electronics",
        "Large Language Models",
        "Machine Learning",
        "Networks",
        "Signals and Systems",
        "Software Engineering",
    ]
    return {
        "order": index - 1,
        "query_id": f"Q{index:02d}",
        "question": f"Question {index}",
        "answerability": not abstention,
        "retrieved_contexts": [{"text": "Context"}],
        "generated_answer": "I cannot answer." if abstention else "Answer",
        "concise_reference_answer": "Reference",
        "reference_factual_checklist": ["Fact"],
        "expected_courses": [courses[(index - 1) % len(courses)]],
        "difficulty": ("easy", "medium", "hard")[(index - 1) % 3],
        "question_type": "single_source_direct",
        "source_scope": (
            "cross_course"
            if index % 12 == 0
            else "within_course_multi_document"
            if index % 5 == 0
            else "single_source"
        ),
        "visual_dependency": index % 2 == 0,
        "abstention_source_flag": abstention,
    }


class SequenceJudge:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls = 0

    def judge(self, item: dict) -> JudgeResult:
        outcome = self.outcomes[self.calls]
        self.calls += 1
        if isinstance(outcome, Exception):
            raise outcome
        assert isinstance(outcome, GenerationJudgment)
        return JudgeResult(outcome, JudgeUsage(10, 5, 15))


def test_strict_schema_and_all_score_boundaries() -> None:
    for score in range(1, 6):
        parsed = _judgment("Q", faithfulness=score, correctness=score, relevance=score)
        assert parsed.faithfulness.score == score
    for score in (0, 6):
        with pytest.raises(ValidationError):
            _judgment("Q", faithfulness=score)
    payload = _judgment("Q").model_dump()
    payload["unexpected"] = True
    with pytest.raises(ValidationError):
        GenerationJudgment.model_validate(payload)


def test_abstention_dimensions_remain_separate() -> None:
    row = _row(1, abstention=True)
    judge = SequenceJudge(
        [_judgment("Q01", faithfulness=5, correctness=1, relevance=2, abstention=True)]
    )
    result = judge_row(judge, row)
    assert result["status"] == "valid"
    assert result["judgment"]["faithfulness"]["score"] == 5
    assert result["judgment"]["correctness"]["score"] == 1
    assert result["judgment"]["relevance"]["score"] == 2


def test_one_technical_retry_and_no_retry_for_low_scores() -> None:
    retrying = SequenceJudge(
        [TechnicalJudgeError("invalid_json"), _judgment("Q01")]
    )
    result = judge_row(retrying, _row(1))
    assert result["status"] == "valid"
    assert result["attempt_count"] == 2
    assert result["retry_count"] == 1

    low = SequenceJudge([_judgment("Q01", faithfulness=1, correctness=1, relevance=1)])
    low_result = judge_row(low, _row(1))
    assert low_result["status"] == "valid"
    assert low.calls == 1
    assert low_result["retry_count"] == 0


def test_terminal_invalid_row_is_retained() -> None:
    judge = SequenceJudge(
        [TechnicalJudgeError("schema_violation"), TechnicalJudgeError("invalid_json")]
    )
    result = judge_row(judge, _row(1))
    assert result["status"] == "invalid"
    assert result["attempt_count"] == 2
    assert result["technical_failure_category"] == "invalid_json"


def test_qwen_http_contract_thinking_off_json_mode_and_secret_safe() -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["body"] = json.loads(request.content)
        captured["authorization_present"] = "authorization" in request.headers
        body = {
            "choices": [
                {"message": {"content": json.dumps(_judgment("Q01").model_dump())}}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }
        return httpx.Response(200, json=body)

    config = QwenJudgeConfig(
        api_key="secret-value",
        base_url="https://example.invalid/compatible-mode/v1",
        model=DEFAULT_MODEL,
        timeout_seconds=30,
    )
    with QwenGenerationJudge(config, transport=httpx.MockTransport(handler)) as judge:
        result = judge.judge(
            {
                "query_id": "Q01",
                "question": "Question",
                "answerability": True,
                "retrieved_contexts": [{"text": "Context"}],
                "generated_answer": "Answer",
                "concise_reference_answer": "Reference",
                "reference_factual_checklist": ["Fact"],
            }
        )
    assert result.usage.total_tokens == 15
    assert captured["body"]["temperature"] == 0
    assert captured["body"]["enable_thinking"] is False
    assert captured["body"]["response_format"] == {"type": "json_object"}
    assert "tools" not in captured["body"]
    assert captured["authorization_present"] is True
    assert "secret-value" not in repr(config)
    assert "secret-value" not in json.dumps(captured["body"])
    system_message = captured["body"]["messages"][0]["content"]
    assert '"abstention_detected"' in system_message
    assert "top-level siblings of relevance" in system_message


def test_canonical_wire_shape_normalizes_without_changing_canonical_contract() -> None:
    payload = _judgment("Q01").model_dump()
    normalized = normalize_provider_wire(payload)
    assert normalized.judgment == _judgment("Q01")
    assert normalized.provider_shape_variant == "canonical_top_level_abstention"


def test_diagnosed_nested_abstention_shape_normalizes_explicitly() -> None:
    payload = _judgment("Q01").model_dump()
    payload["relevance"]["abstention_detected"] = payload.pop("abstention_detected")
    payload["relevance"]["abstention_appropriate"] = payload.pop(
        "abstention_appropriate"
    )

    normalized = normalize_provider_wire(payload)
    assert normalized.judgment.abstention_detected is False
    assert normalized.judgment.abstention_appropriate is False
    assert normalized.provider_shape_variant == "nested_abstention"

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": DEFAULT_MODEL,
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {"content": json.dumps(payload)},
                    }
                ],
                "usage": {
                    "prompt_tokens": 101,
                    "completion_tokens": 29,
                    "total_tokens": 130,
                },
            },
        )

    config = QwenJudgeConfig("test-key", "https://example.invalid/v1", DEFAULT_MODEL, 30)
    with QwenGenerationJudge(config, transport=httpx.MockTransport(handler)) as judge:
        result = judge.judge(_row(1))
    assert result.provider_shape_variant == "nested_abstention"
    assert result.usage.total_tokens == 130


def test_score_reason_alias_and_matching_duplicate_values() -> None:
    alias = _judgment("Q01").model_dump()
    alias["relevance"]["score_reason"] = alias["relevance"].pop("reason")
    normalized = normalize_provider_wire(alias)
    assert normalized.judgment.relevance.reason == "Direct."
    assert normalized.score_reason_present is True
    assert normalized.provider_shape_variant.endswith("_with_score_reason")

    duplicate = _judgment("Q01").model_dump()
    duplicate["relevance"]["score_reason"] = "  DIRECT.  "
    duplicate["relevance"]["abstention_detected"] = False
    duplicate["relevance"]["abstention_appropriate"] = False
    normalized = normalize_provider_wire(duplicate)
    assert normalized.judgment.relevance.reason == "Direct."
    assert normalized.provider_shape_variant == (
        "matching_top_level_and_nested_abstention_with_score_reason"
    )


def test_canonical_relevance_reason_has_precedence_over_score_reason() -> None:
    payload = _judgment("Q01").model_dump()
    payload["relevance"]["score_reason"] = "Different explanatory wording."
    normalized = normalize_provider_wire(payload)
    assert normalized.judgment.relevance.reason == "Direct."
    assert normalized.score_reason_present is True
    assert "score_reason" not in normalized.judgment.model_dump()["relevance"]


def test_empty_redundant_score_reason_is_discarded_when_reason_exists() -> None:
    payload = _judgment("Q01").model_dump()
    payload["relevance"]["score_reason"] = ""
    normalized = normalize_provider_wire(payload)
    assert normalized.judgment.relevance.reason == "Direct."
    assert normalized.score_reason_present is True
    assert normalized.provider_shape_variant.endswith("_with_score_reason")


def test_empty_score_reason_cannot_replace_a_missing_canonical_reason() -> None:
    payload = _judgment("Q01").model_dump()
    payload["relevance"].pop("reason")
    payload["relevance"]["score_reason"] = ""
    with pytest.raises(
        ProviderWireCompatibilityError, match="missing_relevance_reason"
    ):
        normalize_provider_wire(payload)


def test_wire_conflicts_unknown_fields_and_missing_values_fail_strictly() -> None:
    conflict = _judgment("Q01").model_dump()
    conflict["relevance"]["abstention_detected"] = True
    conflict["relevance"]["abstention_appropriate"] = False
    with pytest.raises(ProviderWireCompatibilityError, match="conflicting_abstention"):
        normalize_provider_wire(conflict)

    unknown = _judgment("Q01").model_dump()
    unknown["relevance"]["unknown"] = "not allowed"
    with pytest.raises(ValidationError):
        ProviderWireJudgment.model_validate(unknown)

    missing = _judgment("Q01").model_dump()
    del missing["correctness"]
    with pytest.raises(ValidationError):
        ProviderWireJudgment.model_validate(missing)


def test_wire_score_bounds_and_abstention_scores_are_never_rewritten() -> None:
    for invalid_score in (0, 6):
        payload = _judgment("Q01").model_dump()
        payload["faithfulness"]["score"] = invalid_score
        with pytest.raises(ValidationError):
            normalize_provider_wire(payload)

    payload = _judgment(
        "Q01", faithfulness=5, correctness=1, relevance=2, abstention=True
    ).model_dump()
    normalized = normalize_provider_wire(payload)
    assert normalized.judgment.faithfulness.score == 5
    assert normalized.judgment.correctness.score == 1
    assert normalized.judgment.relevance.score == 2
    assert normalized.judgment.abstention_detected is True


def test_wire_adapter_metadata_is_persisted_without_raw_content() -> None:
    judge = SequenceJudge([_judgment("Q01")])
    result = judge_row(judge, _row(1))
    assert result["wire_adapter_version"] == WIRE_ADAPTER_VERSION
    assert "raw" not in json.dumps(result).casefold()


def test_bounded_repair_prompt_and_reason_validator() -> None:
    normal = build_judge_messages(_row(1))[0]["content"]
    constrained_item = _row(1)
    constrained_item["concise_reason_limit"] = True
    constrained = build_judge_messages(constrained_item)[0]["content"]
    assert "400 characters" not in normal
    assert "at most two concise sentences" in constrained
    assert sentence_count("One sentence. Second sentence.") == 2

    accepted = ConciseReasonJudge(SequenceJudge([_judgment("Q01")]))
    assert accepted.judge(_row(1)).judgment.query_id == "Q01"


def test_bounded_repair_retries_without_truncating_long_reason() -> None:
    long_payload = _judgment("Q01").model_dump()
    long_payload["correctness"]["reason"] = "x" * 401
    long_judgment = GenerationJudgment.model_validate(long_payload)
    delegate = SequenceJudge([long_judgment, _judgment("Q01")])
    result = judge_row(ConciseReasonJudge(delegate), _row(1))
    assert result["status"] == "valid"
    assert result["retry_count"] == 1
    assert result["judgment"]["correctness"]["reason"] == "Matches facts."


def test_v4_assembly_changes_only_target_row() -> None:
    rows = []
    for index in range(1, 61):
        row = judge_row(SequenceJudge([_judgment(f"Q{index:02d}")]), _row(index))
        rows.append(row)
    rows[11] = {**rows[11], "query_id": "CV2-F-DS-02", "status": "invalid"}
    recovered = judge_row(
        SequenceJudge([_judgment("CV2-F-DS-02")]),
        {**_row(12), "query_id": "CV2-F-DS-02"},
    )
    result = assemble_v4_rows(rows, recovered)
    assert len(result) == 60
    assert result[11] == recovered
    assert all(before == after for before, after in zip(rows[:11], result[:11]))


def test_diagnostic_records_structure_not_raw_content() -> None:
    raw = json.dumps(_judgment("Q01").model_dump())
    response = httpx.Response(
        200,
        json={
            "model": DEFAULT_MODEL,
            "choices": [
                {"finish_reason": "stop", "message": {"content": raw}}
            ],
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        },
    )
    diagnostic = inspect_response(response)
    serialized = json.dumps(diagnostic)
    assert diagnostic["message_content_exists"] is True
    assert diagnostic["response_content_length"] == len(raw.encode("utf-8"))
    assert diagnostic["pydantic_validation_errors"] == []
    assert raw not in serialized
    assert "reason" not in diagnostic["parsed_json_top_level"]


def test_canary_fake_preserves_scores_usage_and_abstention_penalty() -> None:
    answerable = SequenceJudge([_judgment("Q01")])
    answerable_result, calls = run_canary_row(answerable, _row(1))
    assert calls == 1
    assert answerable_result["status"] == "valid"
    assert answerable_result["token_usage"]["total_tokens"] == 15

    abstention = SequenceJudge(
        [_judgment("Q02", faithfulness=5, correctness=1, relevance=2, abstention=True)]
    )
    abstention_result, calls = run_canary_row(abstention, _row(2, abstention=True))
    assert calls == 1
    assert abstention_result["judgment"]["correctness"]["score"] == 1
    assert abstention_result["judgment"]["relevance"]["score"] == 2


def test_hash_mismatch_refusal(tmp_path: Path) -> None:
    path = tmp_path / "frozen.json"
    path.write_text("{}", encoding="utf-8")
    with pytest.raises(Exception, match="hash mismatch"):
        verify_sha256(path, "0" * 64)


def test_blinded_sample_is_deterministic_stratified_and_score_free() -> None:
    rows = [_row(i, abstention=i <= 10) for i in range(1, 61)]
    first = build_calibration_artifact(rows, {"dataset": "hash"})
    second = build_calibration_artifact(json.loads(json.dumps(rows)), {"dataset": "hash"})
    assert first == second
    assert first["sample_count"] == 30
    assert sum(row["strata"]["abstention"] for row in first["rows"]) == 10
    assert len(
        {
            course
            for row in first["rows"]
            for course in row["strata"]["expected_courses"]
        }
    ) == 11
    serialized = json.dumps(first).casefold()
    assert "qwen" not in serialized
    assert "judge_score" not in serialized
    assert all(
        row["human_labels"][dimension]["score"] is None
        for row in first["rows"]
        for dimension in ("faithfulness", "correctness", "relevance")
    )
    assert [row["query_id"] for row in _calibration_selection(rows)] == [
        row["query_id"] for row in _calibration_selection(rows)
    ]


def test_atomic_resume_skips_completed_and_terminal_invalid(tmp_path: Path) -> None:
    rows = [_row(i) for i in range(1, 61)]
    output = tmp_path / "judgments.jsonl"
    summary = tmp_path / "summary.json"
    valid = judge_row(SequenceJudge([_judgment("Q01")]), rows[0])
    invalid = judge_row(
        SequenceJudge(
            [TechnicalJudgeError("invalid_json"), TechnicalJudgeError("invalid_json")]
        ),
        rows[1],
    )
    atomic_write_jsonl(output, [valid, invalid])
    judge = SequenceJudge([_judgment(f"Q{i:02d}") for i in range(3, 61)])
    final = run_judging(
        judge=judge,
        joined_rows=rows,
        existing=load_jsonl(output),
        output_path=output,
        summary_path=summary,
        input_hashes={"dataset": "hash"},
        model=DEFAULT_MODEL,
    )
    assert len(final) == 60
    assert judge.calls == 58
    assert load_jsonl(output)[0]["status"] == "valid"
    assert load_jsonl(output)[1]["status"] == "invalid"


def test_summary_keeps_invalid_and_pending_rows_in_denominator() -> None:
    joined = [_row(i) for i in range(1, 61)]
    valid = judge_row(SequenceJudge([_judgment("Q01")]), joined[0])
    invalid = judge_row(
        SequenceJudge(
            [TechnicalJudgeError("invalid_json"), TechnicalJudgeError("invalid_json")]
        ),
        joined[1],
    )
    summary = summarize_judgments(
        [valid, invalid],
        joined,
        {"dataset": "hash"},
        configuration_status="partial",
        model=DEFAULT_MODEL,
    )
    assert summary["rows_in_denominator"] == 60
    assert summary["valid_judged_rows"] == 1
    assert summary["technical_invalid_rows"] == 1
    assert summary["pending_rows"] == 58


def test_kappa_and_agreement_metrics() -> None:
    perfect = [1, 2, 3, 4, 5]
    assert quadratic_weighted_kappa(perfect, perfect) == pytest.approx(1.0)
    metrics = agreement_metrics(perfect, [1, 2, 4, 4, 5])
    assert metrics["exact_agreement"] == pytest.approx(0.8)
    assert metrics["within_one_point_agreement"] == 1.0
    assert metrics["mean_absolute_score_difference"] == pytest.approx(0.2)
    matrix = confusion_matrix(perfect, [1, 2, 4, 4, 5])
    assert matrix[2][3] == 1


def test_atomic_output_is_stable(tmp_path: Path) -> None:
    output = tmp_path / "rows.jsonl"
    rows = [{"query_id": "Q01", "status": "valid"}]
    atomic_write_jsonl(output, rows)
    first = sha256_file(output)
    atomic_write_jsonl(output, rows)
    assert sha256_file(output) == first
