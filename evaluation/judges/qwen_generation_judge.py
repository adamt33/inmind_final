"""Independent Alibaba Model Studio/Qwen judge for Phase 4D.

The provider boundary uses the official OpenAI-compatible Chat Completions
HTTP contract. Secrets are excluded from representations, exceptions, and
result artifacts.
"""

from __future__ import annotations

import json
import os
import unicodedata
from dataclasses import dataclass, field
from typing import Any, Protocol
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, ValidationError


DEFAULT_MODEL = "qwen3.7-plus-2026-05-26"
WIRE_ADAPTER_VERSION = "qwen-json-wire-v2.1"


class DimensionJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    score: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1, max_length=600)


class FaithfulnessJudgment(DimensionJudgment):
    unsupported_claims: list[str] = Field(default_factory=list, max_length=20)


class CorrectnessJudgment(DimensionJudgment):
    missing_or_incorrect_facts: list[str] = Field(
        default_factory=list, max_length=20
    )


class GenerationJudgment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    query_id: str = Field(min_length=1, max_length=100)
    faithfulness: FaithfulnessJudgment
    correctness: CorrectnessJudgment
    relevance: DimensionJudgment
    abstention_detected: bool
    abstention_appropriate: bool


class WireFaithfulnessJudgment(BaseModel):
    """Strict provider-wire faithfulness representation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    score: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1, max_length=600)
    unsupported_claims: list[str] = Field(default_factory=list, max_length=20)


class WireCorrectnessJudgment(BaseModel):
    """Strict provider-wire correctness representation."""

    model_config = ConfigDict(extra="forbid", strict=True)

    score: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1, max_length=600)
    missing_or_incorrect_facts: list[str] = Field(
        default_factory=list, max_length=20
    )


class WireRelevanceJudgment(BaseModel):
    """Explicitly declared Qwen relevance compatibility fields."""

    model_config = ConfigDict(extra="forbid", strict=True)

    score: int = Field(ge=1, le=5)
    reason: str | None = Field(default=None, min_length=1, max_length=600)
    score_reason: str | None = Field(default=None, max_length=600)
    abstention_detected: bool | None = None
    abstention_appropriate: bool | None = None


class ProviderWireJudgment(BaseModel):
    """Versioned strict union surface for observed Qwen JSON variants."""

    model_config = ConfigDict(extra="forbid", strict=True)

    query_id: str = Field(min_length=1, max_length=100)
    faithfulness: WireFaithfulnessJudgment
    correctness: WireCorrectnessJudgment
    relevance: WireRelevanceJudgment
    abstention_detected: bool | None = None
    abstention_appropriate: bool | None = None


class ProviderWireCompatibilityError(ValueError):
    """A sanitized conflict or omission in a recognized provider variant."""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


@dataclass(frozen=True)
class NormalizedWireJudgment:
    judgment: GenerationJudgment
    provider_shape_variant: str
    score_reason_present: bool


def _normalized_reason(value: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()


def normalize_provider_wire(raw: Any) -> NormalizedWireJudgment:
    """Validate an approved wire variant and convert it to the canonical model."""
    wire = ProviderWireJudgment.model_validate(raw)
    top_values = (wire.abstention_detected, wire.abstention_appropriate)
    nested_values = (
        wire.relevance.abstention_detected,
        wire.relevance.abstention_appropriate,
    )
    top_present = tuple(value is not None for value in top_values)
    nested_present = tuple(value is not None for value in nested_values)
    if top_present in ((True, False), (False, True)):
        raise ProviderWireCompatibilityError("incomplete_top_level_abstention")
    if nested_present in ((True, False), (False, True)):
        raise ProviderWireCompatibilityError("incomplete_nested_abstention")
    has_top = all(top_present)
    has_nested = all(nested_present)
    if not has_top and not has_nested:
        raise ProviderWireCompatibilityError("missing_abstention_fields")
    if has_top and has_nested and top_values != nested_values:
        raise ProviderWireCompatibilityError("conflicting_abstention_fields")
    if has_top and has_nested:
        abstention_detected, abstention_appropriate = top_values
        variant = "matching_top_level_and_nested_abstention"
    elif has_top:
        abstention_detected, abstention_appropriate = top_values
        variant = "canonical_top_level_abstention"
    else:
        abstention_detected, abstention_appropriate = nested_values
        variant = "nested_abstention"

    reason = wire.relevance.reason
    score_reason = wire.relevance.score_reason
    score_reason_present = "score_reason" in wire.relevance.model_fields_set
    usable_score_reason = (
        score_reason if score_reason is not None and score_reason.strip() else None
    )
    if reason is None and usable_score_reason is None:
        raise ProviderWireCompatibilityError("missing_relevance_reason")
    if reason is None:
        reason = usable_score_reason
    if score_reason_present:
        variant += "_with_score_reason"

    canonical = GenerationJudgment.model_validate(
        {
            "query_id": wire.query_id,
            "faithfulness": wire.faithfulness.model_dump(),
            "correctness": wire.correctness.model_dump(),
            "relevance": {"score": wire.relevance.score, "reason": reason},
            "abstention_detected": abstention_detected,
            "abstention_appropriate": abstention_appropriate,
        }
    )
    return NormalizedWireJudgment(canonical, variant, score_reason_present)


@dataclass(frozen=True)
class JudgeUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class JudgeResult:
    judgment: GenerationJudgment
    usage: JudgeUsage = JudgeUsage()
    provider_model: str | None = None
    finish_reason: str | None = None
    provider_shape_variant: str | None = None
    score_reason_present: bool = False


@dataclass(frozen=True)
class QwenJudgeConfig:
    api_key: str = field(repr=False)
    base_url: str
    model: str
    timeout_seconds: float

    @classmethod
    def from_environment(
        cls, values: dict[str, str | None] | None = None
    ) -> "QwenJudgeConfig":
        source = os.environ if values is None else values
        required = {
            "QWEN_API_KEY": source.get("QWEN_API_KEY"),
            "QWEN_BASE_URL": source.get("QWEN_BASE_URL"),
            "QWEN_JUDGE_MODEL": source.get("QWEN_JUDGE_MODEL"),
            "QWEN_JUDGE_TIMEOUT_SECONDS": source.get(
                "QWEN_JUDGE_TIMEOUT_SECONDS"
            ),
        }
        missing = [name for name, value in required.items() if not str(value or "").strip()]
        if missing:
            raise JudgeConfigurationError(
                "Missing judge configuration: " + ", ".join(sorted(missing))
            )
        model = str(required["QWEN_JUDGE_MODEL"]).strip()
        if model != DEFAULT_MODEL:
            raise JudgeConfigurationError(
                f"QWEN_JUDGE_MODEL must be {DEFAULT_MODEL}"
            )
        base_url = str(required["QWEN_BASE_URL"]).strip().rstrip("/")
        parsed = urlsplit(base_url)
        if (
            parsed.scheme != "https"
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.query
            or parsed.fragment
        ):
            raise JudgeConfigurationError("QWEN_BASE_URL must be a safe HTTPS base URL")
        try:
            timeout = float(str(required["QWEN_JUDGE_TIMEOUT_SECONDS"]).strip())
        except ValueError as exc:
            raise JudgeConfigurationError(
                "QWEN_JUDGE_TIMEOUT_SECONDS must be numeric"
            ) from exc
        if not 1 <= timeout <= 600:
            raise JudgeConfigurationError(
                "QWEN_JUDGE_TIMEOUT_SECONDS must be between 1 and 600"
            )
        return cls(
            api_key=str(required["QWEN_API_KEY"]).strip(),
            base_url=base_url,
            model=model,
            timeout_seconds=timeout,
        )


class JudgeConfigurationError(RuntimeError):
    """Raised for absent or unsafe judge configuration."""


class TechnicalJudgeError(RuntimeError):
    """Sanitized retryable judge failure."""

    def __init__(
        self,
        category: str,
        *,
        usage: JudgeUsage = JudgeUsage(),
        provider_model: str | None = None,
        finish_reason: str | None = None,
        validation_errors: tuple[dict[str, Any], ...] = (),
        provider_shape_variant: str | None = None,
    ):
        self.category = category
        self.usage = usage
        self.provider_model = provider_model
        self.finish_reason = finish_reason
        self.validation_errors = validation_errors
        self.provider_shape_variant = provider_shape_variant
        super().__init__(f"Qwen judge technical failure: {category}")


class GenerationJudge(Protocol):
    def judge(self, item: dict[str, Any]) -> JudgeResult:
        """Return one strict independent judgment."""


RUBRIC = {
    "faithfulness": {
        "1": "Largely fabricated or contradicts the supplied evidence.",
        "2": "Several material claims unsupported or contradicted.",
        "3": "Mostly supported with one material unsupported claim.",
        "4": "All material claims supported; only minor unsupported phrasing.",
        "5": "Every material claim is directly supported by supplied context.",
    },
    "correctness": {
        "1": "Incorrect, contradictory, or fails an answerable question.",
        "2": "Few correct facts or major errors/omissions.",
        "3": "Correct core answer but a notable omission or factual error.",
        "4": "Correct with only a minor omission or imprecision.",
        "5": "Matches all reference facts accurately and completely.",
    },
    "relevance": {
        "1": "Non-responsive or unrelated.",
        "2": "Mostly adjacent, incomplete, or an unnecessary abstention.",
        "3": "Addresses the main topic but misses part of the request.",
        "4": "Directly addresses it with minor redundancy or omission.",
        "5": "Directly and completely addresses the question.",
    },
}


def build_judge_messages(item: dict[str, Any]) -> list[dict[str, str]]:
    allowed = {
        "query_id": item["query_id"],
        "question": item["question"],
        "answerability": item["answerability"],
        "retrieved_contexts": item["retrieved_contexts"],
        "generated_answer": item["generated_answer"],
        "concise_reference_answer": item["concise_reference_answer"],
        "reference_factual_checklist": item["reference_factual_checklist"],
    }
    system = (
        "You are an independent CoursePilot evaluator. Use only the supplied item; "
        "do not use web search, tools, outside knowledge, or hidden reasoning. "
        "Evaluate faithfulness, correctness, and relevance separately using every "
        "1-5 anchor below. All benchmark questions are source-verified answerable. "
        "An abstention may be faithful but must lose correctness and relevance when "
        "the contexts/reference support an answer. Return one strict JSON object and "
        "nothing else. Keep reasons short.\n\nAnchored rubric:\n"
        + json.dumps(RUBRIC, ensure_ascii=False, sort_keys=True)
        + "\n\nRequired JSON keys: query_id; faithfulness(score, reason, "
        "unsupported_claims); correctness(score, reason, "
        "missing_or_incorrect_facts); relevance(score, reason); "
        "abstention_detected; abstention_appropriate. The two abstention fields "
        "MUST be top-level siblings of relevance, never nested inside relevance "
        "or another dimension. Follow this JSON Schema exactly:\n"
        + json.dumps(
            GenerationJudgment.model_json_schema(),
            ensure_ascii=False,
            sort_keys=True,
        )
    )
    if item.get("concise_reason_limit") is True:
        system += (
            " For this bounded repair, every reason must contain at most two "
            "concise sentences and must not exceed 400 characters."
        )
    return [
        {"role": "system", "content": system},
        {
            "role": "user",
            "content": "Judge this evaluation item and output JSON:\n"
            + json.dumps(allowed, ensure_ascii=False, sort_keys=True),
        },
    ]


def build_judge_request(
    config: QwenJudgeConfig, item: dict[str, Any]
) -> dict[str, Any]:
    """Build the frozen non-thinking JSON-mode request shared by live probes."""
    return {
        "model": config.model,
        "messages": build_judge_messages(item),
        "temperature": 0,
        "stream": False,
        "response_format": {"type": "json_object"},
        "enable_thinking": False,
    }


class QwenGenerationJudge:
    """Synchronous injectable Qwen judge using JSON-mode Chat Completions."""

    def __init__(
        self,
        config: QwenJudgeConfig,
        *,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.config = config
        self._client = httpx.Client(
            timeout=config.timeout_seconds,
            transport=transport,
            headers={"Authorization": f"Bearer {config.api_key}"},
        )

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "QwenGenerationJudge":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def judge(self, item: dict[str, Any]) -> JudgeResult:
        endpoint = self.config.base_url + "/chat/completions"
        payload = build_judge_request(self.config, item)
        try:
            response = self._client.post(endpoint, json=payload)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            category = (
                "transport_timeout"
                if isinstance(exc, httpx.TimeoutException)
                else "transport_error"
            )
            raise TechnicalJudgeError(category) from None
        if response.status_code >= 400:
            category = (
                "provider_rate_limit"
                if response.status_code == 429
                else "provider_server_error"
                if response.status_code >= 500
                else "provider_request_rejected"
            )
            raise TechnicalJudgeError(category)
        try:
            body = response.json()
        except ValueError:
            raise TechnicalJudgeError("invalid_json") from None
        try:
            choice = body["choices"][0]
            message = choice["message"]
            content = message["content"]
        except (KeyError, IndexError, TypeError):
            raise TechnicalJudgeError("invalid_response_shape") from None
        usage_body = body.get("usage") or {}
        usage = JudgeUsage(
            input_tokens=int(usage_body.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage_body.get("completion_tokens", 0) or 0),
            total_tokens=int(usage_body.get("total_tokens", 0) or 0),
        )
        provider_model = body.get("model")
        provider_model = provider_model if isinstance(provider_model, str) else None
        finish_reason = choice.get("finish_reason")
        finish_reason = finish_reason if isinstance(finish_reason, str) else None
        if not isinstance(content, str):
            raise TechnicalJudgeError(
                "invalid_response_shape",
                usage=usage,
                provider_model=provider_model,
                finish_reason=finish_reason,
            )
        try:
            raw = json.loads(content)
        except json.JSONDecodeError:
            raise TechnicalJudgeError(
                "invalid_json",
                usage=usage,
                provider_model=provider_model,
                finish_reason=finish_reason,
            ) from None
        try:
            normalized = normalize_provider_wire(raw)
        except ValidationError as exc:
            safe_errors = tuple(
                {
                    "location": [str(part) for part in error["loc"]],
                    "error_code": str(error["type"]),
                }
                for error in exc.errors(include_input=False, include_url=False)
            )
            raise TechnicalJudgeError(
                "wire_schema_violation",
                usage=usage,
                provider_model=provider_model,
                finish_reason=finish_reason,
                validation_errors=safe_errors,
            ) from None
        except ProviderWireCompatibilityError as exc:
            raise TechnicalJudgeError(
                f"wire_{exc.code}",
                usage=usage,
                provider_model=provider_model,
                finish_reason=finish_reason,
            ) from None
        judgment = normalized.judgment
        if judgment.query_id != item["query_id"]:
            raise TechnicalJudgeError(
                "schema_query_id_mismatch",
                usage=usage,
                provider_model=provider_model,
                finish_reason=finish_reason,
            )
        return JudgeResult(
            judgment=judgment,
            usage=usage,
            provider_model=provider_model,
            finish_reason=finish_reason,
            provider_shape_variant=normalized.provider_shape_variant,
            score_reason_present=normalized.score_reason_present,
        )
