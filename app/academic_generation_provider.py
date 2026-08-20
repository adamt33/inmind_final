"""Provider boundary for evidence-grounded academic generation.

GPT-5.6 Terra is the primary provider for the five validated academic
generation paths.  Gemini is a single bounded fallback for provider transport
or structured-output failures.  Routing, retrieval, canonical validation, and
side effects deliberately remain outside this module.
"""

from __future__ import annotations

import base64
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from google import genai
from google.genai import types
from openai import OpenAI
from pydantic import BaseModel, ConfigDict

from app.core.config import Settings
from app.observability import generation_usage_metadata, observe_current

LOGGER = logging.getLogger(__name__)

AcademicCapability = Literal[
    "grounded_answer",
    "concept_explainer",
    "exercise_generator",
    "session_planner",
    "multimodal_answer",
    "language_repair",
]


class StrictAcademicWire(BaseModel):
    """Base for explicit Terra wire fields; unknown fields are rejected."""

    model_config = ConfigDict(extra="forbid")


class TerraGenerationOutputV1(StrictAcademicWire):
    answerable: bool
    answer: str
    used_source_ids: list[str]


class TerraLanguageRepairOutputV1(StrictAcademicWire):
    answer: str


class TerraGroundedSectionWireV1(StrictAcademicWire):
    text: str
    source_ids: list[str]


class TerraGroundedKeyPointWireV1(StrictAcademicWire):
    point: str
    source_ids: list[str]


class TerraQuickCheckWireV1(StrictAcademicWire):
    question: TerraGroundedSectionWireV1
    self_check_answer: TerraGroundedSectionWireV1


class TerraConceptExplanationWireV1(StrictAcademicWire):
    title: str
    intuition: TerraGroundedSectionWireV1
    definition: TerraGroundedSectionWireV1
    equation_walkthrough: TerraGroundedSectionWireV1 | None
    key_points: list[TerraGroundedKeyPointWireV1]
    example: TerraGroundedSectionWireV1 | None
    summary: TerraGroundedSectionWireV1
    quick_check: TerraQuickCheckWireV1
    limitations: list[str]


class TerraSimplerConceptExampleWireV1(StrictAcademicWire):
    title: str
    example: TerraGroundedSectionWireV1 | None
    steps: list[TerraGroundedKeyPointWireV1]
    takeaway: TerraGroundedSectionWireV1 | None
    limitation: str | None


class TerraExerciseWireV1(StrictAcademicWire):
    exercise_number: int
    exercise_type: Literal[
        "conceptual", "calculation", "application", "analysis", "code", "comparison"
    ]
    difficulty: Literal["introductory", "intermediate", "advanced"]
    question: str
    optional_hint: str | None
    source_ids: list[str]


class TerraExerciseAnswerWireV1(StrictAcademicWire):
    exercise_number: int
    concise_answer: str
    solution_steps: list[str]
    source_ids: list[str]


class TerraExerciseSetWireV1(StrictAcademicWire):
    title: str
    exercises: list[TerraExerciseWireV1]
    answer_key: list[TerraExerciseAnswerWireV1]
    limitations: list[str]


class TerraObjectiveWireV1(StrictAcademicWire):
    objective: str
    source_ids: list[str]


class TerraKeyConceptWireV1(StrictAcademicWire):
    concept: str
    explanation: str
    source_ids: list[str]


class TerraAgendaSegmentWireV1(StrictAcademicWire):
    start_minute: int
    end_minute: int
    activity: str
    academic_focus: str
    source_ids: list[str]


class TerraPracticeActivityWireV1(StrictAcademicWire):
    title: str
    instruction: str
    difficulty: Literal["introductory", "intermediate", "advanced"]
    source_ids: list[str]


class TerraSessionPlanWireV1(StrictAcademicWire):
    objectives: list[TerraObjectiveWireV1]
    key_concepts: list[TerraKeyConceptWireV1]
    agenda: list[TerraAgendaSegmentWireV1]
    practice_activities: list[TerraPracticeActivityWireV1]
    limitations: list[str]


@dataclass(frozen=True)
class AcademicImage:
    """One transient image paired with its safe evidence label."""

    label: str
    image_bytes: bytes
    mime_type: str


@dataclass(frozen=True)
class AcademicProviderResult:
    """Validated provider wire plus safe operational metadata."""

    parsed: BaseModel
    provider_name: Literal["terra", "gemini"]
    model_name: str
    usage_metadata: dict[str, int]
    fallback_used: bool
    primary_failure_category: str | None = None


class AcademicProviderError(RuntimeError):
    """Sanitized failure after the configured provider boundary is exhausted."""

    def __init__(self, *, primary: str, fallback: str | None = None) -> None:
        super().__init__("Academic generation providers were unavailable")
        self.primary_failure_category = primary[:80]
        self.fallback_failure_category = fallback[:80] if fallback else None


def _failure_category(error: BaseException) -> str:
    name = type(error).__name__
    return name[:80] if name and name[0].isalpha() else "provider_failure"


def _openai_key(settings: Settings) -> str:
    if settings.openai_api_key is None:
        return ""
    return settings.openai_api_key.get_secret_value().strip()


def _terra_content(
    prompt: str, images: Sequence[AcademicImage]
) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "input_text", "text": prompt}]
    for image in images:
        content.append({"type": "input_text", "text": image.label})
        encoded = base64.b64encode(image.image_bytes).decode("ascii")
        content.append(
            {
                "type": "input_image",
                "image_url": f"data:{image.mime_type};base64,{encoded}",
                "detail": "auto",
            }
        )
    return content


def _gemini_contents(prompt: str, images: Sequence[AcademicImage]) -> Any:
    if not images:
        return prompt
    contents: list[Any] = [prompt]
    for image in images:
        contents.append(image.label)
        contents.append(
            types.Part.from_bytes(data=image.image_bytes, mime_type=image.mime_type)
        )
    return contents


def _parse_gemini_wire(response: Any, schema: type[BaseModel]) -> BaseModel:
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, schema):
        return parsed
    if isinstance(parsed, (BaseModel, Mapping)):
        value = parsed.model_dump() if isinstance(parsed, BaseModel) else parsed
        return schema.model_validate(value)
    text = getattr(response, "text", None)
    if not isinstance(text, str) or not text.strip():
        raise ValueError("structured_output_missing")
    return schema.model_validate(json.loads(text))


def _call_terra(
    *,
    prompt: str,
    images: Sequence[AcademicImage],
    schema: type[BaseModel],
    capability: AcademicCapability,
    settings: Settings,
) -> AcademicProviderResult:
    api_key = _openai_key(settings)
    if not api_key:
        raise RuntimeError("openai_academic_key_missing")
    client = OpenAI(api_key=api_key, max_retries=0)
    with observe_current(
        "model_generation",
        as_type="generation",
        model=settings.openai_academic_model,
        metadata={
            "provider_name": "openai",
            "model_name": settings.openai_academic_model,
            "specialist": capability,
        },
    ) as observation:
        response = client.responses.parse(
            model=settings.openai_academic_model,
            reasoning={"effort": settings.openai_academic_reasoning_effort},
            input=[{"role": "user", "content": _terra_content(prompt, images)}],
            text_format=schema,
            store=False,
            timeout=settings.openai_academic_timeout_seconds,
        )
        if getattr(response, "status", "completed") != "completed":
            raise ValueError("response_not_completed")
        parsed = schema.model_validate(getattr(response, "output_parsed", None))
        usage = generation_usage_metadata(response)
        observation.update({**usage, "outcome_category": "completed"})
    return AcademicProviderResult(
        parsed=parsed,
        provider_name="terra",
        model_name=str(
            getattr(response, "model", "") or settings.openai_academic_model
        ),
        usage_metadata=usage,
        fallback_used=False,
    )


def _call_gemini(
    *,
    prompt: str,
    images: Sequence[AcademicImage],
    schema: type[BaseModel],
    capability: AcademicCapability,
    settings: Settings,
    fallback_used: bool,
    primary_failure_category: str | None,
) -> AcademicProviderResult:
    api_key = settings.get_gemini_api_key().strip()
    if not api_key:
        raise RuntimeError("gemini_academic_key_missing")
    client = genai.Client(api_key=api_key)
    with observe_current(
        "model_generation",
        as_type="generation",
        model=settings.generation_model,
        metadata={
            "provider_name": "gemini",
            "model_name": settings.generation_model,
            "specialist": capability,
            "retry_count": int(fallback_used),
        },
    ) as observation:
        response = client.models.generate_content(
            model=settings.generation_model,
            contents=_gemini_contents(prompt, images),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=schema,
            ),
        )
        parsed = _parse_gemini_wire(response, schema)
        usage = generation_usage_metadata(response)
        observation.update({**usage, "outcome_category": "completed"})
    return AcademicProviderResult(
        parsed=parsed,
        provider_name="gemini",
        model_name=settings.generation_model,
        usage_metadata=usage,
        fallback_used=fallback_used,
        primary_failure_category=primary_failure_category,
    )


def generate_structured_academic_content(
    *,
    prompt: str,
    terra_schema: type[BaseModel],
    gemini_schema: type[BaseModel],
    capability: AcademicCapability,
    settings: Settings,
    images: Sequence[AcademicImage] = (),
) -> AcademicProviderResult:
    """Execute one primary request and at most one configured fallback request."""

    if settings.academic_generation_provider == "gemini":
        try:
            return _call_gemini(
                prompt=prompt,
                images=images,
                schema=gemini_schema,
                capability=capability,
                settings=settings,
                fallback_used=False,
                primary_failure_category=None,
            )
        except Exception as error:
            raise AcademicProviderError(primary=_failure_category(error)) from None

    try:
        return _call_terra(
            prompt=prompt,
            images=images,
            schema=terra_schema,
            capability=capability,
            settings=settings,
        )
    except Exception as primary_error:
        primary_category = _failure_category(primary_error)
        LOGGER.warning(
            "academic_provider_fallback capability=%s primary_category=%s",
            capability,
            primary_category,
        )
        if not settings.academic_generation_gemini_fallback_enabled:
            raise AcademicProviderError(primary=primary_category) from None
        try:
            return _call_gemini(
                prompt=prompt,
                images=images,
                schema=gemini_schema,
                capability=capability,
                settings=settings,
                fallback_used=True,
                primary_failure_category=primary_category,
            )
        except Exception as fallback_error:
            raise AcademicProviderError(
                primary=primary_category,
                fallback=_failure_category(fallback_error),
            ) from None
