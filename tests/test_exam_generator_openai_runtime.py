"""Deterministic production-boundary tests for the OpenAI Exam Generator."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.chat_api import create_chat_app
from app.core.config import Settings
from app.exam_generation import GeminiStructuredExamGenerator
from app.exam_openai import (
    OpenAIExamProvider,
    OpenAIExamRuntimeConfig,
    OpenAIProviderFailure,
    OpenAIStructuredExamGenerator,
)
from app.exam_provider_factory import (
    ExamProviderConfigurationError,
    build_exam_structured_generator,
)
from app.exam_parts_wire import GeminiExamQuestionPartsWireV1
from tests.test_exam_generator import EmptyGraph, request_model
from tests.test_exam_generator_v5_openai import _context_and_spec, _wire


class FakeOpenAIClient:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, object]] = []
        self.close_calls = 0
        self.responses = self

    def parse(self, **kwargs: object) -> object:
        self.calls.append(dict(kwargs))
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def close(self) -> None:
        self.close_calls += 1


def _response(parsed: object) -> object:
    return SimpleNamespace(
        status="completed",
        output_parsed=parsed,
        usage=SimpleNamespace(
            input_tokens=90,
            output_tokens=30,
            total_tokens=120,
        ),
    )


def _settings(**updates: object) -> Settings:
    values: dict[str, object] = {
        "exam_generator_enabled": True,
        "exam_generator_provider": "openai",
        "openai_api_key": SecretStr("test-only-key"),
    }
    values.update(updates)
    return Settings(_env_file=None, **values)


def test_settings_accept_both_providers_and_repository_default_is_disabled() -> None:
    assert Settings.model_fields["exam_generator_enabled"].default is False
    assert Settings.model_fields["exam_generator_provider"].default == "openai"
    assert _settings(exam_generator_provider="openai").exam_generator_provider == "openai"
    assert _settings(exam_generator_provider="gemini").exam_generator_provider == "gemini"
    disabled = Settings(
        _env_file=None,
        exam_generator_enabled=False,
        exam_generator_provider="openai",
        openai_api_key=None,
    )
    assert disabled.openai_api_key is None


def test_disabled_factory_constructs_no_provider() -> None:
    calls: list[str] = []

    def gemini_factory(**_: object) -> object:
        calls.append("gemini")
        return object()

    def openai_factory(**_: object) -> object:
        calls.append("openai")
        return object()

    selected = build_exam_structured_generator(
        _settings(exam_generator_enabled=False, openai_api_key=None),
        gemini_factory=gemini_factory,
        openai_factory=openai_factory,
    )
    assert selected is None
    assert calls == []


def test_factory_selects_openai_or_existing_gemini_and_fails_missing_key_safely() -> None:
    openai_value = object()
    selected = build_exam_structured_generator(
        _settings(),
        openai_factory=lambda **_: openai_value,
    )
    assert selected is openai_value

    gemini_value = object()
    selected = build_exam_structured_generator(
        _settings(exam_generator_provider="gemini"),
        gemini_factory=lambda **_: gemini_value,
    )
    assert selected is gemini_value

    with pytest.raises(ExamProviderConfigurationError) as captured:
        build_exam_structured_generator(_settings(openai_api_key=None))
    assert "test-only-key" not in str(captured.value)


def test_unknown_provider_fails_safely() -> None:
    settings = _settings().model_copy(update={"exam_generator_provider": "unknown"})
    with pytest.raises(ExamProviderConfigurationError, match="unavailable"):
        build_exam_structured_generator(settings)


def test_runtime_provider_uses_responses_structured_output_and_canonical_wire() -> None:
    context, spec = _context_and_spec()
    client = FakeOpenAIClient([_response(_wire(spec))])
    provider = OpenAIExamProvider(
        OpenAIExamRuntimeConfig(api_key=SecretStr("test-only-key")),
        client_factory=lambda **_: client,
        sleeper=lambda _: None,
    )
    result = provider.generate(context, spec, "")
    assert result.bundle.question.question_key == spec.question_key
    assert result.bundle.question.marks == spec.marks
    assert result.calls == 1
    assert result.technical_retries == 0
    request = client.calls[0]
    assert request["model"] == "gpt-5.6-sol"
    assert request["reasoning"] == {"effort": "high"}
    assert request["text_format"] is GeminiExamQuestionPartsWireV1
    assert request["store"] is False
    assert "test-only-key" not in str(request)


def test_runtime_retry_policy_and_sanitized_auth_failure() -> None:
    context, spec = _context_and_spec()
    request = httpx.Request("POST", "https://api.openai.com/v1/responses")
    timeout = openai.APITimeoutError(request=request)
    retry_client = FakeOpenAIClient([timeout, _response(_wire(spec))])
    provider = OpenAIExamProvider(
        OpenAIExamRuntimeConfig(api_key=SecretStr("test-only-key")),
        client_factory=lambda **_: retry_client,
        sleeper=lambda _: None,
    )
    assert provider.generate(context, spec, "").technical_retries == 1
    assert len(retry_client.calls) == 2

    response = httpx.Response(401, request=request)
    auth = openai.AuthenticationError("secret provider text", response=response, body=None)
    denied_client = FakeOpenAIClient([auth])
    denied = OpenAIExamProvider(
        OpenAIExamRuntimeConfig(api_key=SecretStr("test-only-key")),
        client_factory=lambda **_: denied_client,
        sleeper=lambda _: None,
    )
    with pytest.raises(OpenAIProviderFailure) as captured:
        denied.generate(context, spec, "")
    diagnostic = captured.value.diagnostic.model_dump(mode="json")
    assert diagnostic["failure_category"] == "provider_auth_failure"
    assert diagnostic["retryable"] is False
    assert len(denied_client.calls) == 1
    assert "secret provider text" not in str(diagnostic)
    assert "test-only-key" not in str(diagnostic)


def test_provider_lifecycle_closes_owned_client_once_and_not_injected_provider() -> None:
    client = FakeOpenAIClient([])
    owned = OpenAIExamProvider(
        OpenAIExamRuntimeConfig(api_key=SecretStr("test-only-key")),
        client_factory=lambda **_: client,
    )
    owned.close()
    owned.close()
    assert client.close_calls == 1

    injected = SimpleNamespace(close_calls=0)
    injected.close = lambda: setattr(injected, "close_calls", injected.close_calls + 1)
    generator = OpenAIStructuredExamGenerator(provider=injected)  # type: ignore[arg-type]
    generator.close()
    generator.close()
    assert injected.close_calls == 0


def test_enabled_but_unconfigured_exam_is_optional_and_sanitized() -> None:
    api = create_chat_app(graph=EmptyGraph(), exam_generator_enabled=True)
    payload = {"thread_id": "thread-1", **request_model().model_dump(mode="json")}
    with TestClient(api) as client:
        health = client.get("/health")
        capabilities = client.get("/v1/exams/capabilities")
        generated = client.post("/v1/exams", json=payload)
    assert health.status_code == 200
    assert capabilities.status_code == 200
    assert capabilities.json()["enabled"] is True
    assert capabilities.json()["generator_status"] == "unavailable"
    assert generated.status_code == 503
    assert generated.json()["detail"] == {
        "code": "exam_generator_not_configured",
        "message": "CoursePilot exam generation is not configured yet.",
    }


def test_gemini_adapter_remains_available_as_rollback() -> None:
    assert isinstance(
        build_exam_structured_generator(_settings(exam_generator_provider="gemini")),
        GeminiStructuredExamGenerator,
    )
