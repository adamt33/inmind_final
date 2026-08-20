from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import SecretStr

import app.academic_generation_provider as provider
from app.academic_generation_provider import (
    AcademicImage,
    AcademicProviderError,
    TerraGenerationOutputV1,
    generate_structured_academic_content,
)
from app.core.config import Settings
from app.generation import GenerationOutput


def _settings(**updates: Any) -> Settings:
    values: dict[str, Any] = {
        "_env_file": None,
        "academic_generation_provider": "terra",
        "openai_api_key": SecretStr("test-openai-key"),
        "gemini_api_key": SecretStr("test-gemini-key"),
    }
    values.update(updates)
    return Settings(**values)


class _TerraResponses:
    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            status="completed",
            model="gpt-5.6-terra",
            output_parsed=self.result,
            usage=SimpleNamespace(input_tokens=11, output_tokens=7, total_tokens=18),
        )


class _GeminiModels:
    def __init__(self, result: Any = None, error: Exception | None = None) -> None:
        self.result = result
        self.error = error
        self.calls: list[dict[str, Any]] = []

    def generate_content(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            parsed=self.result,
            usage_metadata=SimpleNamespace(
                prompt_token_count=9,
                candidates_token_count=5,
                total_token_count=14,
            ),
        )


def _install_clients(
    monkeypatch: pytest.MonkeyPatch,
    *,
    terra: _TerraResponses,
    gemini: _GeminiModels,
) -> None:
    monkeypatch.setattr(
        provider,
        "OpenAI",
        lambda **_: SimpleNamespace(responses=terra),
    )
    monkeypatch.setattr(
        provider.genai,
        "Client",
        lambda **_: SimpleNamespace(models=gemini),
    )


def _output() -> dict[str, Any]:
    return {"answerable": True, "answer": "Grounded answer", "used_source_ids": ["S1"]}


def test_terra_is_primary_and_gemini_is_not_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terra = _TerraResponses(_output())
    gemini = _GeminiModels(_output())
    _install_clients(monkeypatch, terra=terra, gemini=gemini)

    result = generate_structured_academic_content(
        prompt="fixed prompt",
        terra_schema=TerraGenerationOutputV1,
        gemini_schema=GenerationOutput,
        capability="grounded_answer",
        settings=_settings(),
    )

    assert result.provider_name == "terra"
    assert result.model_name == "gpt-5.6-terra"
    assert result.fallback_used is False
    assert result.parsed.model_dump() == _output()
    assert len(terra.calls) == 1
    assert gemini.calls == []
    assert terra.calls[0]["store"] is False
    assert terra.calls[0]["reasoning"] == {"effort": "high"}


def test_terra_transport_failure_uses_exactly_one_gemini_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terra = _TerraResponses(error=TimeoutError("private provider detail"))
    gemini = _GeminiModels(_output())
    _install_clients(monkeypatch, terra=terra, gemini=gemini)

    result = generate_structured_academic_content(
        prompt="fixed prompt",
        terra_schema=TerraGenerationOutputV1,
        gemini_schema=GenerationOutput,
        capability="concept_explainer",
        settings=_settings(),
    )

    assert result.provider_name == "gemini"
    assert result.fallback_used is True
    assert result.primary_failure_category == "TimeoutError"
    assert len(terra.calls) == 1
    assert len(gemini.calls) == 1


def test_terra_schema_failure_uses_gemini_without_weakening_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terra = _TerraResponses({**_output(), "unknown": "rejected"})
    gemini = _GeminiModels(_output())
    _install_clients(monkeypatch, terra=terra, gemini=gemini)

    result = generate_structured_academic_content(
        prompt="fixed prompt",
        terra_schema=TerraGenerationOutputV1,
        gemini_schema=GenerationOutput,
        capability="exercise_generator",
        settings=_settings(),
    )

    assert result.provider_name == "gemini"
    assert result.primary_failure_category == "ValidationError"
    assert len(terra.calls) == len(gemini.calls) == 1


def test_both_failures_are_sanitized_and_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terra = _TerraResponses(error=RuntimeError("sk-private-terra"))
    gemini = _GeminiModels(error=RuntimeError("private-gemini-prompt"))
    _install_clients(monkeypatch, terra=terra, gemini=gemini)

    with pytest.raises(AcademicProviderError) as captured:
        generate_structured_academic_content(
            prompt="secret evidence that must not appear",
            terra_schema=TerraGenerationOutputV1,
            gemini_schema=GenerationOutput,
            capability="session_planner",
            settings=_settings(),
        )

    message = str(captured.value)
    assert "secret" not in message
    assert "sk-private" not in message
    assert len(terra.calls) == len(gemini.calls) == 1


def test_explicit_gemini_mode_never_calls_terra(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terra = _TerraResponses(_output())
    gemini = _GeminiModels(_output())
    _install_clients(monkeypatch, terra=terra, gemini=gemini)

    result = generate_structured_academic_content(
        prompt="fixed prompt",
        terra_schema=TerraGenerationOutputV1,
        gemini_schema=GenerationOutput,
        capability="grounded_answer",
        settings=_settings(academic_generation_provider="gemini"),
    )

    assert result.provider_name == "gemini"
    assert result.fallback_used is False
    assert terra.calls == []
    assert len(gemini.calls) == 1


def test_multimodal_terra_input_is_transient_and_structured(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    terra = _TerraResponses(_output())
    gemini = _GeminiModels(_output())
    _install_clients(monkeypatch, terra=terra, gemini=gemini)

    generate_structured_academic_content(
        prompt="visual prompt",
        terra_schema=TerraGenerationOutputV1,
        gemini_schema=GenerationOutput,
        capability="multimodal_answer",
        settings=_settings(),
        images=[
            AcademicImage(
                label="[S1 visual evidence: exact retrieved page 4]",
                image_bytes=b"png-bytes",
                mime_type="image/png",
            )
        ],
    )

    content = terra.calls[0]["input"][0]["content"]
    assert [item["type"] for item in content] == [
        "input_text",
        "input_text",
        "input_image",
    ]
    assert content[-1]["image_url"].startswith("data:image/png;base64,")


def test_repository_default_is_terra_with_gemini_fallback() -> None:
    settings = Settings(_env_file=None)
    assert settings.academic_generation_provider == "terra"
    assert settings.openai_academic_model == "gpt-5.6-terra"
    assert settings.academic_generation_gemini_fallback_enabled is True
    assert settings.generation_model == "gemini-3.5-flash-lite"
