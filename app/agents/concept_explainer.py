"""Evidence-grounded structured concept explanations for CoursePilot."""

from __future__ import annotations

import asyncio
from difflib import SequenceMatcher
import inspect
import json
import logging
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.agents.academic_rendering import (
    LATEX_MARKDOWN_INSTRUCTION,
    meaningful_limitations,
    validate_latex_transport,
)
from app.agents.retrieval_specialist import (
    CoursePilotMCPToolProvider,
    MCPToolLoader,
    retrieve_evidence_with_tools,
)
from app.agents.session_planner import (
    CatalogLoader,
    normalize_session_course,
    resolve_exact_course_mention,
)
from app.agents.state import ConceptResponseMode, CoursePilotAgentState
from app.catalog import build_coursepilot_catalog
from app.core.config import get_settings
from app.observability import generation_usage_metadata, observe_current
from app.language_control import (
    answer_matches_target_language,
    determine_response_language,
    target_language_instruction,
)

LOGGER = logging.getLogger(__name__)

CONCEPT_EXPLAINER_PROMPT = (
    "Teach only the requested concept using the supplied CoursePilot evidence. "
    "Every intuition, definition, equation walkthrough, key point, example, "
    "takeaway, quick-check question, and self-check answer must cite one or "
    "more allowed source identifiers. Do not use outside knowledge or invent "
    "derivations. Include an example only when the evidence directly supports "
    "it; otherwise omit it and state that limitation. Never mention retrieval, "
    "prompts, internal identifiers, system terminology, or phrases such as "
    "'according to the evidence' in teaching text. Return only structured output."
)
CONCEPT_EXPLANATION_SCHEMA_VERSION = "1.1"
_EXPLANATION_PATTERN = re.compile(
    r"(?i)(?:\bexplain\b|\bteach\s+me\b|\bhelp\s+me\s+understand\b|"
    r"\bstructured\s+explanation\b|\bwalk\s+me\s+through\b|"
    r"\bbreak\s+down\b|(?:اشرح|فسر|فسّر|وضح|وضّح))"
)
_FOLLOWUP_PATTERN = re.compile(
    r"(?i)(?:\b(?:this|that)\s+concept\b|\b(?:first|second|third|next)\s+"
    r"(?:key\s+)?point\b|\bshorter\s+summary\b|\bmore\s+simply\b|"
    r"\b(?:this|that|the)\s+explanation\b|\bshort\s+version\b|"
    r"\bsingle\s+sentence\b|\bone[- ]line\s+summary\b|"
    r"\b(?:simple|simpler|another|different|easier|worked)\s+example\b|"
    r"\billustrat(?:e|ion|ing)\b)"
)
_ONE_SENTENCE_PATTERN = re.compile(
    r"(?i)(?:\b(?:one|single)\s+sentence\b|\bone[- ]line\b|"
    r"\bshort\s+version\b|\bsummari[sz]\w*\b.{0,30}\b(?:one|single)\s+sentence\b|"
    r"\bexplain\b.{0,30}\b(?:one|single)\s+sentence\b)"
)
_SIMPLER_EXAMPLE_PATTERN = re.compile(
    r"(?i)(?:\b(?:give|show|provide|offer)\b.{0,45}"
    r"\b(?:(?:simple|simpler|another|different|easier|worked)\s+)?"
    r"(?:example|illustration)\b|"
    r"\b(?:can\s+you\s+)?illustrat(?:e|ing)\b|"
    r"\b(?:simple|simpler|another|different|easier|worked)\s+example\b)"
)
_EXERCISE_ONLY_PATTERN = re.compile(
    r"(?i)^\s*(?:give|create|generate|make|write)\b.{0,50}"
    r"\b(?:exercise|exercises|problems?|quiz|practice)\b"
)


class GroundedSection(BaseModel):
    """One bounded explanatory section and its evidence labels."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=4000)
    source_ids: list[str] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def unique_sources(self) -> "GroundedSection":
        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("section source identifiers must be unique")
        return self


class GroundedKeyPoint(BaseModel):
    """One evidence-supported teaching point."""

    model_config = ConfigDict(extra="forbid")

    point: str = Field(min_length=1, max_length=2000)
    source_ids: list[str] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def unique_sources(self) -> "GroundedKeyPoint":
        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("key-point source identifiers must be unique")
        return self


class ConceptExplanationCitation(BaseModel):
    """Authoritative citation metadata copied from retrieved evidence."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(pattern=r"^S[1-5]$")
    course: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    citation_unit: str = Field(min_length=1)
    unit_number: int | str
    page_number: int | None = None


class QuickCheck(BaseModel):
    """One small grounded self-check that is not an exercise artifact."""

    model_config = ConfigDict(extra="forbid")

    question: GroundedSection
    self_check_answer: GroundedSection

    @model_validator(mode="after")
    def validate_concision(self) -> "QuickCheck":
        if len(self.question.text.split()) > 60:
            raise ValueError("quick-check question must remain concise")
        if len(self.self_check_answer.text.split()) > 100:
            raise ValueError("self-check answer must remain concise")
        return self


class ConceptExplanation(BaseModel):
    """Strict checkpoint-safe grounded concept explanation."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0", "1.1"] = CONCEPT_EXPLANATION_SCHEMA_VERSION
    title: str = Field(min_length=1, max_length=500)
    course: str = Field(min_length=1, max_length=120)
    topic: str = Field(min_length=1, max_length=300)
    intuition: GroundedSection | None = None
    definition: GroundedSection
    equation_walkthrough: GroundedSection | None = None
    key_points: list[GroundedKeyPoint] = Field(min_length=2, max_length=6)
    example: GroundedSection | None = None
    summary: GroundedSection
    quick_check: QuickCheck | None = None
    citations: list[ConceptExplanationCitation] = Field(min_length=1, max_length=5)
    limitations: list[str] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def validate_grounding(self) -> "ConceptExplanation":
        citation_ids = [item.source_id for item in self.citations]
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("explanation citations must be unique")
        allowed = set(citation_ids)
        sections: Sequence[GroundedSection | GroundedKeyPoint] = (
            *((self.intuition,) if self.intuition is not None else ()),
            self.definition,
            *((self.equation_walkthrough,) if self.equation_walkthrough is not None else ()),
            *self.key_points,
            *((self.example,) if self.example is not None else ()),
            self.summary,
            *((
                self.quick_check.question,
                self.quick_check.self_check_answer,
            ) if self.quick_check is not None else ()),
        )
        referenced = {
            source_id for section in sections for source_id in section.source_ids
        }
        if not referenced.issubset(allowed):
            raise ValueError("explanation contains an unknown source identifier")
        if referenced != allowed:
            raise ValueError("every citation must support an academic section")
        if self.example is None and not any(item.strip() for item in self.limitations):
            raise ValueError("an omitted example requires a safe limitation")
        return self


# Gemini wire models intentionally omit extra="forbid" because Gemini rejects
# JSON schemas containing additionalProperties.
class GroundedSectionWire(BaseModel):
    text: str
    source_ids: list[str]


class GroundedKeyPointWire(BaseModel):
    point: str
    source_ids: list[str]


class QuickCheckWire(BaseModel):
    question: GroundedSectionWire
    self_check_answer: GroundedSectionWire


class ConceptExplanationWire(BaseModel):
    title: str
    intuition: GroundedSectionWire
    definition: GroundedSectionWire
    equation_walkthrough: GroundedSectionWire | None = None
    key_points: list[GroundedKeyPointWire]
    example: GroundedSectionWire | None = None
    summary: GroundedSectionWire
    quick_check: QuickCheckWire
    limitations: list[str]


class SimplerConceptExample(BaseModel):
    """Strict compact follow-up that cannot replace the full explanation."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=300)
    example: GroundedSection | None = None
    steps: list[GroundedKeyPoint] = Field(default_factory=list, max_length=4)
    takeaway: GroundedSection | None = None
    citations: list[ConceptExplanationCitation] = Field(default_factory=list, max_length=5)
    limitation: str | None = Field(default=None, max_length=500)

    @model_validator(mode="after")
    def validate_compact_example(self) -> "SimplerConceptExample":
        if self.example is None:
            if self.steps or self.takeaway is not None or self.citations:
                raise ValueError("unsupported example must not contain academic content")
            if not str(self.limitation or "").strip():
                raise ValueError("unsupported example requires a truthful limitation")
            return self
        if not 2 <= len(self.steps) <= 4 or self.takeaway is None:
            raise ValueError("supported example requires two to four steps and a takeaway")
        citation_ids = [item.source_id for item in self.citations]
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("example citations must be unique")
        referenced = {
            source_id
            for section in (self.example, *self.steps, self.takeaway)
            for source_id in section.source_ids
        }
        if not referenced or referenced != set(citation_ids):
            raise ValueError("example citations must exactly support the compact response")
        return self


class SimplerConceptExampleWire(BaseModel):
    """Gemini-compatible wire shape for one compact explanatory example."""

    title: str
    example: GroundedSectionWire | None = None
    steps: list[GroundedKeyPointWire]
    takeaway: GroundedSectionWire | None = None
    limitation: str | None = None


class ConceptExplanationGenerationRequest(BaseModel):
    """Bounded transient input for an injectable structured generator."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    course: str
    topic: str
    question: str
    target_language: Literal["en", "ar"]
    labelled_evidence: dict[str, dict[str, Any]]
    response_mode: ConceptResponseMode = "full_explanation"
    previous_example: str | None = Field(default=None, max_length=4000)
    validation_feedback: str | None = Field(default=None, max_length=500)


ConceptExplanationGenerator = Callable[
    [ConceptExplanationGenerationRequest],
    Mapping[str, Any] | BaseModel | Awaitable[Mapping[str, Any] | BaseModel],
]


async def _invoke_concept_generator(
    generator: ConceptExplanationGenerator,
    request: ConceptExplanationGenerationRequest,
) -> Mapping[str, Any] | BaseModel:
    """Keep synchronous provider SDK calls off the FastAPI event loop."""

    if inspect.iscoroutinefunction(generator):
        return await generator(request)
    proposed = await asyncio.to_thread(generator, request)
    return await proposed if inspect.isawaitable(proposed) else proposed


class RepeatedConceptExampleError(ValueError):
    """A generated follow-up repeats the previously displayed example."""


class ConceptPedagogyValidationError(ValueError):
    """A full explanation omitted or duplicated a required teaching element."""


def resolve_concept_response_mode(question: str) -> ConceptResponseMode:
    """Resolve one narrow presentation mode from only the current user turn."""

    cleaned = " ".join(str(question or "").split())
    if _ONE_SENTENCE_PATTERN.search(cleaned):
        return "one_sentence_summary"
    if _SIMPLER_EXAMPLE_PATTERN.search(cleaned):
        return "simpler_example"
    return "full_explanation"


def is_concept_explanation_request(
    question: str,
    *,
    has_context: bool = False,
) -> bool:
    """Recognize explicit teaching intent without capturing exercise requests."""

    cleaned = str(question or "").strip()
    if _EXERCISE_ONLY_PATTERN.search(cleaned):
        return False
    return bool(
        _EXPLANATION_PATTERN.search(cleaned)
        or resolve_concept_response_mode(cleaned) != "full_explanation"
        or (has_context and _FOLLOWUP_PATTERN.search(cleaned))
    )


def _catalog_courses(loader: CatalogLoader) -> set[str]:
    catalog = loader()
    raw = catalog.get("courses") if isinstance(catalog, dict) else None
    return {
        resolved
        for item in raw or []
        if isinstance(item, str)
        and (resolved := normalize_session_course(item)) is not None
    }


def _course_in_question(question: str, allowed: set[str]) -> str | None:
    return resolve_exact_course_mention(question, allowed=allowed)


def resolve_concept_topic_from_question(
    question: str,
    previous_topic: str | None = None,
) -> str:
    """Extract a bounded concept topic from an explicit teaching request."""

    if previous_topic and _FOLLOWUP_PATTERN.search(question):
        return previous_topic
    cleaned = " ".join(str(question or "").strip().split())
    patterns = (
        r"(?i)^.*?\bexplain\b\s+(?:the\s+)?(.+)$",
        r"(?i)^.*?\bteach\s+me\s+(?:how\s+|about\s+)?(.+)$",
        r"(?i)^.*?\bhelp\s+me\s+understand\b\s+(.+)$",
        r"(?i)^.*?\bstructured\s+explanation\s+(?:of|for)\s+(.+)$",
        r"(?i)^.*?\b(?:walk\s+me\s+through|break\s+down)\b\s+(.+)$",
        r"^.*?(?:اشرح|فسر|فسّر|وضح|وضّح)\s+(.+)$",
    )
    topic = ""
    for pattern in patterns:
        match = re.match(pattern, cleaned)
        if match:
            topic = match.group(1)
            break
    topic = re.sub(
        r"(?i)\s+(?:using|from|in)\s+(?:the\s+)?(?:course\s+)?"
        r"(?:material|materials|course|lecture|lectures)\.?$",
        "",
        topic,
    )
    from app.agents.session_planner import COURSE_ALIASES

    for alias in sorted(COURSE_ALIASES, key=len, reverse=True):
        topic = re.sub(
            rf"(?i)\s+(?:in|for|using|from)\s+(?:the\s+)?{re.escape(alias)}"
            r"(?:\s+course)?(?:\s+materials?)?\.?$",
            "",
            topic,
        )
    topic = re.sub(r"(?i)\s+(?:works?|step\s+by\s+step)\.?$", "", topic)
    return topic.strip(" .,:;-")[:300]


def resolve_concept_request(
    state: CoursePilotAgentState,
    *,
    catalog_loader: CatalogLoader = build_coursepilot_catalog,
) -> tuple[str, str]:
    """Resolve an exact course and topic from this thread without guessing."""

    question = str(state.get("question") or "").strip()
    previous = state.get("concept_explanation")
    previous = previous if isinstance(previous, Mapping) else {}
    plan = state.get("session_plan")
    plan = plan if isinstance(plan, Mapping) else {}
    exercises = state.get("exercise_set")
    exercises = exercises if isinstance(exercises, Mapping) else {}
    reference = str(state.get("artifact_reference") or "none")
    selected: Mapping[str, Any] = {
        "latest_concept": previous,
        "latest_session_plan": plan,
        "latest_exercise_set": exercises,
    }.get(reference, {})
    if reference != "none" and not selected:
        raise ValueError("The requested concept context is unavailable")
    allowed = _catalog_courses(catalog_loader)
    response_mode = resolve_concept_response_mode(question)
    if response_mode != "full_explanation" and previous:
        previous_course = normalize_session_course(
            str(previous.get("course") or "")
        )
        previous_topic = str(previous.get("topic") or "").strip()
        if previous_course in allowed and previous_topic:
            return previous_course, previous_topic
    interpreted_raw = str(state.get("interpreted_course") or "").strip()
    interpreted_course = (
        normalize_session_course(interpreted_raw) if interpreted_raw else None
    )
    explicit = str(state.get("course") or "").strip()
    if explicit:
        explicit_course = normalize_session_course(explicit)
        if explicit_course not in allowed:
            raise ValueError("The selected course is not in the CoursePilot catalog")
    else:
        explicit_course = None
    selected_course = normalize_session_course(str(selected.get("course") or ""))
    course = interpreted_course or explicit_course or selected_course
    if course is None:
        course = _course_in_question(question, allowed)
    if course is None and _FOLLOWUP_PATTERN.search(question):
        course = normalize_session_course(str(previous.get("course") or ""))
    if course not in allowed:
        raise ValueError("A supported course must be selected explicitly")
    interpreted_topic = str(state.get("interpreted_topic") or "").strip()
    selected_topic = str(selected.get("topic") or "").strip() or None
    previous_topic = str(previous.get("topic") or "").strip() or None
    topic = interpreted_topic or selected_topic or resolve_concept_topic_from_question(
        question,
        previous_topic,
    )
    if not topic:
        raise ValueError("A specific concept must be identified")
    return course, topic


def _source_context(labelled: Mapping[str, Mapping[str, Any]]) -> str:
    return "\n\n".join(
        f"[{source_id}]\nContent: {item.get('text', '')}"
        for source_id, item in labelled.items()
    )


def generate_grounded_concept_explanation(
    request: ConceptExplanationGenerationRequest,
) -> Mapping[str, Any]:
    """Generate one structured explanation with CoursePilot's Gemini client."""

    settings = get_settings()
    api_key = settings.get_gemini_api_key()
    if not api_key:
        raise RuntimeError("Concept explanation model is unavailable")
    mode_instruction = ""
    response_schema: type[BaseModel] = ConceptExplanationWire
    if request.response_mode == "full_explanation":
        mode_instruction = (
            "Return a concise teaching sequence with: plain-language intuition; "
            "a formal definition; two to six key ideas with practical meaning; "
            "one supported example or a brief truthful limitation; a takeaway "
            "that explains significance rather than repeating the definition; "
            "and one small quick-check question with a concise self-check answer. "
            "When the supplied evidence contains a central equation, include an "
            "equation walkthrough that explains each important symbol and what "
            "the operation means instead of merely repeating the formula. When "
            "the evidence has no central equation, return equation_walkthrough=null. "
            "Keep the response suitable for chat rather than a textbook chapter."
        )
    elif request.response_mode == "simpler_example":
        response_schema = SimplerConceptExampleWire
        mode_instruction = (
            "Return only one compact, genuinely different, simpler worked "
            "illustration: a short title, one example, two to four short "
            "steps, and a one-sentence takeaway. Cite every academic field. "
            "Do not return a definition, key-point list, summary template, "
            "sources section, or boilerplate limitations. If the evidence "
            "cannot support a different example, return example=null, steps=[], "
            "takeaway=null, and one concise truthful limitation."
        )
        if request.previous_example:
            mode_instruction += (
                " The prior example below is a do-not-repeat reference only; "
                "do not copy it or merely paraphrase it:\n"
                f"Prior example: {request.previous_example}"
            )
    prompt = (
        f"{CONCEPT_EXPLAINER_PROMPT}\n\n{mode_instruction}\n\n"
        f"{LATEX_MARKDOWN_INSTRUCTION}\n\n"
        f"{target_language_instruction(request.target_language)}\n\n"
        f"Course: {request.course}\nTopic: {request.topic}\n"
        f"Current request: {request.question}\n"
        f"Allowed source identifiers: {', '.join(request.labelled_evidence)}\n\n"
        f"CoursePilot evidence:\n{_source_context(request.labelled_evidence)}"
    )
    if request.validation_feedback:
        prompt = (
            f"{prompt}\n\nStructured-output repair instruction:\n"
            f"{request.validation_feedback}"
        )
    client = genai.Client(api_key=api_key)
    with observe_current(
        "model_generation",
        as_type="generation",
        model=settings.generation_model,
        metadata={
            "provider_name": "gemini",
            "model_name": settings.generation_model,
            "repair_count": int(bool(request.validation_feedback)),
        },
    ) as observation:
        response = client.models.generate_content(
            model=settings.generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=response_schema,
            ),
        )
        observation.update(
            {**generation_usage_metadata(response), "outcome_category": "completed"}
        )
    parsed = getattr(response, "parsed", None)
    if isinstance(parsed, BaseModel):
        return parsed.model_dump()
    if isinstance(parsed, Mapping):
        return parsed
    text = getattr(response, "text", None)
    if isinstance(text, str):
        value = json.loads(text)
        if isinstance(value, Mapping):
            return value
    raise ValueError("Gemini returned no structured concept explanation")


def _citation(
    source_id: str,
    item: Mapping[str, Any],
) -> ConceptExplanationCitation:
    source_course = str(item.get("course") or "")
    return ConceptExplanationCitation(
        source_id=source_id,
        course=normalize_session_course(source_course) or source_course,
        document_id=str(item.get("document_id") or ""),
        filename=str(item.get("filename") or ""),
        citation_unit=str(item.get("citation_unit") or "page"),
        unit_number=item.get(
            "authoritative_unit_number",
            item.get("unit_number", item.get("page_number")),
        ),
        page_number=item.get("page_number"),
    )


_CENTRAL_EQUATION_PATTERN = re.compile(
    r"(?:\$[^$]{2,}\$|\\(?:frac|sum|int|mathcal|lim|left|right)\b|"
    r"\b[A-Za-z][A-Za-z0-9_]*(?:\[[^\]]+\]|\([^)]*\))?\s*=\s*[^.;\n]{2,})"
)
_PROGRAM_ASSIGNMENT_PATTERN = re.compile(
    r"\b[A-Za-z_]\w*\s*=\s*[A-Za-z_]\w*\.[A-Za-z_]\w*\([^\n)]*\)"
)
_NAMED_ENUMERATION_PATTERN = re.compile(
    r"\b[A-Za-z][A-Za-z -]*\([A-Za-z][A-Za-z0-9_ ]*\)\s*=\s*"
    r"\{[A-Za-z][A-Za-z0-9_, ]*\}"
)
_INTERNAL_TEACHING_TEXT_PATTERN = re.compile(
    r"(?i)(?:according to (?:the )?evidence|\bretrieval (?:result|process|mechanic)|"
    r"\bsystem prompt\b|\binternal (?:source )?ids?\b)"
)


def _evidence_contains_central_equation(
    labelled: Mapping[str, Mapping[str, Any]],
) -> bool:
    return any(
        _CENTRAL_EQUATION_PATTERN.search(
            _NAMED_ENUMERATION_PATTERN.sub(
                "",
                _PROGRAM_ASSIGNMENT_PATTERN.sub(
                    "",
                    str(item.get("text") or ""),
                ),
            )
        )
        for item in labelled.values()
    )


def _normalized_teaching_text(value: str) -> str:
    without_math = re.sub(r"\$\$?.*?\$\$?", " math ", value, flags=re.DOTALL)
    return " ".join(
        token for token in re.findall(r"\w+", without_math.casefold()) if token != "_"
    )


def _takeaway_repeats_definition(definition: str, takeaway: str) -> bool:
    left = _normalized_teaching_text(definition)
    right = _normalized_teaching_text(takeaway)
    if not left or not right:
        return True
    if left == right:
        return True
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    union = left_tokens | right_tokens
    overlap = len(left_tokens & right_tokens) / len(union) if union else 1.0
    return SequenceMatcher(None, left, right, autojunk=False).ratio() >= 0.92 and overlap >= 0.85


def _validated_explanation(
    draft: Mapping[str, Any] | BaseModel,
    *,
    course: str,
    topic: str,
    target_language: Literal["en", "ar"],
    labelled: Mapping[str, Mapping[str, Any]],
) -> ConceptExplanation:
    value = draft.model_dump() if isinstance(draft, BaseModel) else dict(draft)
    if not isinstance(value.get("intuition"), Mapping):
        raise ConceptPedagogyValidationError(
            "A full explanation requires grounded intuition"
        )
    if not isinstance(value.get("quick_check"), Mapping):
        raise ConceptPedagogyValidationError(
            "A full explanation requires one grounded quick check"
        )
    if (
        _evidence_contains_central_equation(labelled)
        and not isinstance(value.get("equation_walkthrough"), Mapping)
    ):
        raise ConceptPedagogyValidationError(
            "A central equation requires a grounded equation walkthrough"
        )
    references: list[str] = []
    academic = [
        value.get("intuition"),
        value.get("definition"),
        value.get("equation_walkthrough"),
        *(value.get("key_points") or []),
    ]
    if value.get("example") is not None:
        academic.append(value.get("example"))
    academic.append(value.get("summary"))
    quick_check = value.get("quick_check")
    if isinstance(quick_check, Mapping):
        academic.extend(
            [
                quick_check.get("question"),
                quick_check.get("self_check_answer"),
            ]
        )
    for item in academic:
        if not isinstance(item, Mapping):
            continue
        for source_id in item.get("source_ids") or []:
            if not isinstance(source_id, str) or source_id not in labelled:
                raise ValueError("Explanation cited evidence outside the retrieved set")
            if source_id not in references:
                references.append(source_id)
    if not references:
        raise ValueError("Explanation did not cite retrieved evidence")
    citations = [_citation(item, labelled[item]) for item in references]
    if any(item.course != course for item in citations):
        raise ValueError("Explanation citation course does not match the selected course")
    explanation = ConceptExplanation.model_validate(
        {
            "schema_version": CONCEPT_EXPLANATION_SCHEMA_VERSION,
            "title": value.get("title"),
            "course": course,
            "topic": topic,
            "intuition": value.get("intuition"),
            "definition": value.get("definition"),
            "equation_walkthrough": value.get("equation_walkthrough"),
            "key_points": value.get("key_points"),
            "example": value.get("example"),
            "summary": value.get("summary"),
            "quick_check": value.get("quick_check"),
            "citations": [item.model_dump(mode="json") for item in citations],
            "limitations": value.get("limitations") or [],
        }
    )
    validate_latex_transport(
        [
            explanation.title,
            explanation.topic,
            explanation.intuition.text if explanation.intuition else "",
            explanation.definition.text,
            (
                explanation.equation_walkthrough.text
                if explanation.equation_walkthrough
                else ""
            ),
            *(item.point for item in explanation.key_points),
            *((explanation.example.text,) if explanation.example else ()),
            explanation.summary.text,
            explanation.quick_check.question.text if explanation.quick_check else "",
            (
                explanation.quick_check.self_check_answer.text
                if explanation.quick_check
                else ""
            ),
            *explanation.limitations,
        ]
    )
    academic_text = "\n".join(
        [
            explanation.intuition.text if explanation.intuition else "",
            explanation.definition.text,
            (
                explanation.equation_walkthrough.text
                if explanation.equation_walkthrough
                else ""
            ),
            *(item.point for item in explanation.key_points),
            *((explanation.example.text,) if explanation.example else ()),
            explanation.summary.text,
            explanation.quick_check.question.text if explanation.quick_check else "",
            (
                explanation.quick_check.self_check_answer.text
                if explanation.quick_check
                else ""
            ),
        ]
    )
    if _INTERNAL_TEACHING_TEXT_PATTERN.search(academic_text):
        raise ConceptPedagogyValidationError(
            "Explanation exposes internal system terminology"
        )
    if _takeaway_repeats_definition(
        explanation.definition.text,
        explanation.summary.text,
    ):
        raise ConceptPedagogyValidationError(
            "Explanation takeaway repeats the formal definition"
        )
    if not answer_matches_target_language(academic_text, target_language).passed:
        raise ValueError("Explanation does not match the requested response language")
    return explanation


def _normalized_example_text(value: str) -> str:
    aliases = {
        "illustrate": "show",
        "illustrates": "show",
        "illustrated": "show",
        "showing": "show",
        "shows": "show",
        "demonstrate": "show",
        "demonstrates": "show",
        "demonstrated": "show",
        "applied": "apply",
        "applying": "apply",
        "application": "apply",
        "recovers": "recover",
        "recovered": "recover",
        "recovering": "recover",
        "obtains": "recover",
        "obtained": "recover",
        "obtaining": "recover",
    }
    tokens = re.findall(r"[a-z0-9]+", value.casefold())
    return " ".join(aliases.get(token, token) for token in tokens)


def _example_is_near_duplicate(previous: str, proposed: str) -> bool:
    """Bounded lexical/sequence check for one previous and proposed example."""

    left = _normalized_example_text(previous)
    right = _normalized_example_text(proposed)
    if not left or not right:
        return False
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    union = left_tokens | right_tokens
    jaccard = len(left_tokens & right_tokens) / len(union) if union else 0.0
    sequence = SequenceMatcher(None, left, right, autojunk=False).ratio()
    shared = len(left_tokens & right_tokens)
    return sequence >= 0.82 or (shared >= 4 and jaccard >= 0.75)


def _validated_simpler_example(
    draft: Mapping[str, Any] | BaseModel,
    *,
    course: str,
    target_language: Literal["en", "ar"],
    labelled: Mapping[str, Mapping[str, Any]],
    previous_example: str | None,
) -> SimplerConceptExample:
    value = draft.model_dump() if isinstance(draft, BaseModel) else dict(draft)
    academic = [value.get("example"), *(value.get("steps") or [])]
    academic.append(value.get("takeaway"))
    references: list[str] = []
    for item in academic:
        if not isinstance(item, Mapping):
            continue
        for source_id in item.get("source_ids") or []:
            if not isinstance(source_id, str) or source_id not in labelled:
                raise ValueError("Explanation cited evidence outside the retrieved set")
            if source_id not in references:
                references.append(source_id)
    citations = [_citation(item, labelled[item]) for item in references]
    if any(item.course != course for item in citations):
        raise ValueError("Explanation citation course does not match the selected course")
    compact = SimplerConceptExample.model_validate(
        {
            "title": value.get("title"),
            "example": value.get("example"),
            "steps": value.get("steps") or [],
            "takeaway": value.get("takeaway"),
            "citations": [item.model_dump(mode="json") for item in citations],
            "limitation": value.get("limitation"),
        }
    )
    if compact.example is None:
        return compact
    academic_text = "\n".join(
        [
            compact.example.text,
            *(item.point for item in compact.steps),
            compact.takeaway.text if compact.takeaway else "",
        ]
    )
    validate_latex_transport([compact.title, academic_text])
    if not answer_matches_target_language(academic_text, target_language).passed:
        raise ValueError("Explanation does not match the requested response language")
    if previous_example and _example_is_near_duplicate(
        previous_example,
        compact.example.text,
    ):
        raise RepeatedConceptExampleError(
            "The proposed example repeats the previous example"
        )
    return compact


def format_simpler_example_markdown(example: SimplerConceptExample) -> str:
    """Render only the compact follow-up presentation requested by the user."""

    if example.example is None:
        return str(example.limitation or "").strip()
    lines = [
        f"### {example.title}",
        "",
        f"{example.example.text} {_labels(example.example.source_ids)}",
        "",
    ]
    lines.extend(
        f"{index}. {step.point} {_labels(step.source_ids)}"
        for index, step in enumerate(example.steps, 1)
    )
    lines.extend(
        [
            "",
            f"**Takeaway:** {example.takeaway.text} "
            f"{_labels(example.takeaway.source_ids)}",
        ]
    )
    return "\n".join(lines)


def _first_bounded_sentence(values: Sequence[str], *, max_words: int = 45) -> str:
    for value in values:
        cleaned = re.sub(r"\s+", " ", str(value or "")).strip()
        cleaned = re.sub(
            r"^(?:#{1,6}\s+|[-+*]\s+|\d+[.)]\s+)",
            "",
            cleaned,
        )
        cleaned = cleaned.replace("**", "").replace("__", "").replace("`", "")
        if not cleaned:
            continue
        match = re.match(r"^(.+?[.!?])(?:\s|$)", cleaned)
        sentence = (match.group(1) if match else cleaned).strip()
        if len(sentence.split()) <= max_words:
            return sentence if sentence[-1:] in ".!?" else sentence + "."
    words = re.sub(r"\s+", " ", str(values[0] if values else "")).split()
    if not words:
        raise ValueError("The previous explanation has no summary text")
    return " ".join(words[:max_words]).rstrip(" ,;:-.!?") + "."


def format_one_sentence_summary(explanation: ConceptExplanation) -> str:
    """Derive one bounded sentence without retrieval or another model call."""

    sentence = _first_bounded_sentence(
        [
            explanation.summary.text,
            explanation.definition.text,
            *(item.point for item in explanation.key_points),
        ]
    )
    labels = _labels(explanation.summary.source_ids)
    return f"{sentence} {labels}".strip()


def _safe_failure_details(
    error: Exception,
    *,
    stage: str,
) -> tuple[str, str]:
    """Return an allowlisted diagnostic category and validation field path."""

    if isinstance(error, ValidationError):
        error_types = sorted(
            {
                str(item.get("type") or "invalid")
                for item in error.errors(
                    include_url=False,
                    include_input=False,
                )
            }
        )
        paths = {
            ".".join(str(part) for part in item.get("loc") or ())
            for item in error.errors(include_url=False, include_input=False)
        }
        category = "schema_validation_" + "_".join(error_types)
        return category, ",".join(sorted(paths)) or "structured_output"
    if isinstance(error, json.JSONDecodeError):
        return "structured_json", "structured_output"
    if isinstance(error, TypeError):
        return "structured_type", "structured_output"
    safe_value_paths = {
        "A full explanation requires grounded intuition": (
            "pedagogy_missing_intuition",
            "intuition",
        ),
        "A full explanation requires one grounded quick check": (
            "pedagogy_missing_quick_check",
            "quick_check",
        ),
        "A central equation requires a grounded equation walkthrough": (
            "pedagogy_missing_equation_walkthrough",
            "equation_walkthrough",
        ),
        "Explanation exposes internal system terminology": (
            "pedagogy_internal_terminology",
            "academic_text",
        ),
        "Explanation takeaway repeats the formal definition": (
            "pedagogy_repeated_takeaway",
            "summary.text",
        ),
        "Explanation cited evidence outside the retrieved set": (
            "source_id_validation",
            "source_ids",
        ),
        "Explanation did not cite retrieved evidence": (
            "source_id_validation",
            "source_ids",
        ),
        "Explanation citation course does not match the selected course": (
            "course_validation",
            "citations.course",
        ),
        "Explanation does not match the requested response language": (
            "language_validation",
            "academic_text",
        ),
    }
    if isinstance(error, ValueError) and str(error) in safe_value_paths:
        return safe_value_paths[str(error)]
    if isinstance(error, ValueError) and "LaTeX" in str(error):
        return "academic_rendering_validation", "latex"
    return f"{stage}_validation", "structured_output"


def _log_safe_specialist_failure(
    error: Exception,
    *,
    stage: str,
    course: str | None,
    topic: str | None,
    evidence_returned: bool,
) -> None:
    category, field_path = _safe_failure_details(error, stage=stage)
    LOGGER.warning(
        "academic_specialist_failure specialist=concept_explainer_specialist "
        "category=%s field=%s course=%s topic=%s evidence_returned=%s",
        category,
        field_path,
        course or "none",
        topic or "none",
        evidence_returned,
    )


def _safe_concept_diagnostic(
    *,
    course: str | None,
    topic: str | None,
    evidence: Sequence[Mapping[str, Any]],
    outcome: str,
    retry_count: int = 0,
    fallback_used: bool = False,
    failure_category: str | None = None,
    failed_field: str | None = None,
) -> dict[str, Any]:
    """Return only allowlisted concept-execution metadata."""

    units: list[dict[str, Any]] = []
    for item in list(evidence)[:5]:
        filename = str(item.get("filename") or "").replace("\\", "/")
        units.append(
            {
                "filename": filename.rsplit("/", 1)[-1],
                "citation_unit": str(item.get("citation_unit") or "page"),
                "unit_number": item.get(
                    "authoritative_unit_number",
                    item.get("unit_number", item.get("page_number")),
                ),
            }
        )
    return {
        "specialist": "concept_explainer_specialist",
        "course": course,
        "topic": topic,
        "completion_mode": "concept_explanation",
        "retrieved_unit_count": len(units),
        "evidence_units": units,
        "generator_received_evidence": bool(units),
        "generation_outcome": outcome,
        "retry_count": min(max(int(retry_count), 0), 1),
        "fallback_used": bool(fallback_used),
        "failure_category": failure_category,
        "failed_validation_field": failed_field,
    }


def _schema_repair_feedback(error: ValidationError) -> str:
    """Create bounded schema feedback without provider output or evidence text."""

    fields = sorted(
        {
            ".".join(str(part) for part in item.get("loc") or ())
            for item in error.errors(include_url=False, include_input=False)
        }
    )
    field_summary = ", ".join(fields) or "structured output"
    feedback = (
        "The prior structured response failed local validation at: "
        f"{field_summary}. Return every required field with valid bounded lists. "
        "Use only the supplied source identifiers."
    )
    if "key_points" in fields:
        feedback += " Return 2 to 6 distinct grounded key points."
    return feedback[:500]


def _concept_repair_feedback(error: Exception) -> str:
    if isinstance(error, RepeatedConceptExampleError):
        return (
            "The prior response repeated the previous example. Return one "
            "genuinely different example supported by the same evidence, with "
            "simpler values or fewer steps. Do not paraphrase the prior example."
        )
    if isinstance(error, ValidationError):
        return _schema_repair_feedback(error)
    if isinstance(error, ConceptPedagogyValidationError):
        message = str(error)
        if message == "A full explanation requires grounded intuition":
            return (
                "Return a non-null intuition object with concise plain-language "
                "text and valid supplied source_ids."
            )
        if message == "A full explanation requires one grounded quick check":
            return (
                "Return a non-null quick_check containing one concise grounded "
                "question and self_check_answer with valid supplied source_ids."
            )
        if message == "A central equation requires a grounded equation walkthrough":
            return (
                "The supplied evidence contains a central equation. Return a "
                "non-null equation_walkthrough that explains its important "
                "symbols and operation, using valid supplied source_ids."
            )
        if message == "Explanation takeaway repeats the formal definition":
            return (
                "Rewrite the summary so it explains why the concept matters or "
                "when it is useful instead of repeating the definition."
            )
        if message == "Explanation exposes internal system terminology":
            return (
                "Rewrite academic sections for the student without mentioning "
                "evidence systems, retrieval, prompts, or internal identifiers."
            )
        return (
            "The prior full explanation failed the pedagogy contract. Return "
            "grounded intuition and one quick check; include an equation "
            "walkthrough only when the supplied material contains a central "
            "equation; and make the takeaway explain significance rather than "
            "repeat the definition."
        )
    raise TypeError("This concept error is not eligible for repair")


def _labels(source_ids: Sequence[str]) -> str:
    return " ".join(f"[{item}]" for item in source_ids)


def format_concept_explanation_markdown(
    explanation: ConceptExplanation,
) -> str:
    """Render one complete canonical visible explanation."""

    lines = [
        f"## Concept Explanation: {explanation.title}",
        "",
        f"- **Course:** {explanation.course}",
        f"- **Concept:** {explanation.topic}",
    ]
    if explanation.intuition is not None:
        lines.extend(
            [
                "",
                "### Intuition",
                f"{explanation.intuition.text} "
                f"{_labels(explanation.intuition.source_ids)}",
                "",
                "### Formal definition",
            ]
        )
    else:
        lines.extend(["", "### Definition"])
    lines.append(
        f"{explanation.definition.text} "
        f"{_labels(explanation.definition.source_ids)}"
    )
    if explanation.equation_walkthrough is not None:
        lines.extend(
            [
                "",
                "### Equation walkthrough",
                f"{explanation.equation_walkthrough.text} "
                f"{_labels(explanation.equation_walkthrough.source_ids)}",
            ]
        )
    lines.extend(
        [
            "",
            "### Key ideas" if explanation.intuition is not None else "### Key points",
        ]
    )
    lines.extend(
        f"- {item.point} {_labels(item.source_ids)}"
        for item in explanation.key_points
    )
    if explanation.example is not None:
        lines.extend(
            [
                "",
                "### Grounded example",
                f"{explanation.example.text} {_labels(explanation.example.source_ids)}",
            ]
        )
    lines.extend(
        [
            "",
            "### Takeaway" if explanation.intuition is not None else "### Summary",
            f"{explanation.summary.text} {_labels(explanation.summary.source_ids)}",
        ]
    )
    if explanation.quick_check is not None:
        lines.extend(
            [
                "",
                "### Quick check",
                f"**Question:** {explanation.quick_check.question.text} "
                f"{_labels(explanation.quick_check.question.source_ids)}",
                "",
                f"**Self-check answer:** "
                f"{explanation.quick_check.self_check_answer.text} "
                f"{_labels(explanation.quick_check.self_check_answer.source_ids)}",
            ]
        )
    lines.extend(["", "### Sources"])
    lines.extend(
        f"- [{item.source_id}] {item.filename} - "
        f"{item.citation_unit.capitalize()} {item.unit_number}"
        for item in explanation.citations
    )
    meaningful = meaningful_limitations(explanation.limitations)
    if meaningful:
        lines.extend(["", "### Limitations"])
        lines.extend(f"- {item}" for item in meaningful)
    return "\n".join(lines)


def make_concept_explainer_specialist(
    tool_loader: MCPToolLoader | CoursePilotMCPToolProvider,
    *,
    generator: ConceptExplanationGenerator = generate_grounded_concept_explanation,
    catalog_loader: CatalogLoader = build_coursepilot_catalog,
) -> Callable[[CoursePilotAgentState], Awaitable[CoursePilotAgentState]]:
    """Create the MCP-retrieval-only concept specialist."""

    provider = (
        tool_loader
        if isinstance(tool_loader, CoursePilotMCPToolProvider)
        else CoursePilotMCPToolProvider(tool_loader)
    )

    async def concept_explainer_specialist(
        state: CoursePilotAgentState,
    ) -> CoursePilotAgentState:
        response_mode = resolve_concept_response_mode(
            str(state.get("question") or "")
        )
        activity = [
            *list(state.get("activity") or []),
            {"type": "agent", "name": "concept_explainer_specialist"},
        ]
        trace = [
            *list(state.get("execution_trace") or []),
            "concept_explainer_specialist",
        ]
        target_language = determine_response_language(
            str(state.get("question") or ""),
            state.get("response_language", "auto"),
        ).target_language
        course: str | None = None
        topic: str | None = None
        evidence: list[dict[str, Any]] = []
        repair_attempted = False
        stage = "course_topic_resolution"
        previous_raw = state.get("concept_explanation")
        previous: ConceptExplanation | None = None
        if isinstance(previous_raw, Mapping):
            try:
                previous = ConceptExplanation.model_validate(previous_raw)
            except ValidationError:
                previous = None
        if response_mode == "one_sentence_summary":
            if previous is None:
                return {
                    "answer": (
                        "Please request a full concept explanation before asking "
                        "for a one-sentence summary."
                    ),
                    "status": "concept_explanation_clarification_required",
                    "concept_explanation_created_this_turn": False,
                    "concept_response_mode": response_mode,
                    "evidence": [],
                    "execution_trace": trace,
                    "activity": activity,
                }
            summary_ids = set(previous.summary.source_ids)
            return {
                "course": previous.course,
                "answer": format_one_sentence_summary(previous),
                "citations": [
                    item.model_dump(mode="json")
                    for item in previous.citations
                    if item.source_id in summary_ids
                ],
                "status": "concept_one_sentence_summary_created",
                "concept_explanation_created_this_turn": False,
                "concept_response_mode": response_mode,
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
            }
        if response_mode == "simpler_example" and previous is None:
            return {
                "answer": (
                    "Please request a full concept explanation before asking "
                    "for another explanatory example."
                ),
                "status": "concept_explanation_clarification_required",
                "concept_explanation_created_this_turn": False,
                "concept_response_mode": response_mode,
                "concept_response_mode": response_mode,
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
            }
        try:
            course, topic = resolve_concept_request(
                state, catalog_loader=catalog_loader
            )
        except ValueError:
            answer = (
                "يرجى تحديد المقرر والمفهوم الذي تريد شرحه."
                if target_language == "ar"
                else "Please select a supported course and identify the concept you want explained."
            )
            return {
                "answer": answer,
                "status": "concept_explanation_clarification_required",
                "concept_explanation_created_this_turn": False,
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
                "academic_diagnostics": [
                    *list(state.get("academic_diagnostics") or []),
                    _safe_concept_diagnostic(
                        course=course,
                        topic=topic,
                        evidence=evidence,
                        outcome="clarification_required",
                        failure_category="course_topic_resolution",
                        failed_field="course_or_topic",
                    ),
                ],
            }
        try:
            stage = "retrieval"
            tools = await provider.get_tools()
            result = await retrieve_evidence_with_tools(
                tools,
                question=f"Explain {topic} using the {course} course material.",
                course=course,
                document_id=None,
                top_k=5,
            )
            evidence = [item for item in result["evidence"] if isinstance(item, dict)]
            activity.append(
                {
                    "type": "tool",
                    "name": "retrieve_course_evidence",
                    "status": "completed",
                    "result_count": len(evidence),
                }
            )
            if not evidence:
                answer = (
                    "لم توفر مواد CoursePilot أدلة كافية لشرح هذا المفهوم بأمان."
                    if target_language == "ar"
                    else "The CoursePilot materials did not provide enough evidence to explain this concept safely."
                )
                return {
                    "answer": answer,
                    "status": "concept_explanation_insufficient_evidence",
                    "concept_explanation_created_this_turn": False,
                    "concept_response_mode": response_mode,
                    "evidence": [],
                    "execution_trace": trace,
                    "activity": activity,
                    "academic_diagnostics": [
                        *list(state.get("academic_diagnostics") or []),
                        _safe_concept_diagnostic(
                            course=course,
                            topic=topic,
                            evidence=evidence,
                            outcome="insufficient_evidence",
                        ),
                    ],
                }
            labelled = {f"S{index}": item for index, item in enumerate(evidence[:5], 1)}
            request = ConceptExplanationGenerationRequest(
                course=course,
                topic=topic,
                question=str(state.get("question") or ""),
                target_language=target_language,
                labelled_evidence=labelled,
                response_mode=response_mode,
                previous_example=(
                    previous.example.text
                    if response_mode == "simpler_example"
                    and previous is not None
                    and previous.example is not None
                    else None
                ),
            )
            stage = "structured_generation"
            draft = await _invoke_concept_generator(generator, request)
            stage = "structured_validation"
            try:
                if response_mode == "simpler_example":
                    compact_example = _validated_simpler_example(
                        draft,
                        course=course,
                        target_language=target_language,
                        labelled=labelled,
                        previous_example=request.previous_example,
                    )
                else:
                    explanation = _validated_explanation(
                        draft,
                        course=course,
                        topic=topic,
                        target_language=target_language,
                        labelled=labelled,
                    )
            except (
                ValidationError,
                RepeatedConceptExampleError,
                ConceptPedagogyValidationError,
            ) as initial_error:
                repair_attempted = True
                category, field_path = _safe_failure_details(
                    initial_error,
                    stage=stage,
                )
                LOGGER.info(
                    "academic_specialist_retry "
                    "specialist=concept_explainer_specialist category=%s "
                    "field=%s course=%s topic=%s evidence_returned=%s retry_count=1",
                    category,
                    field_path,
                    course,
                    topic,
                    bool(evidence),
                )
                activity.append(
                    {
                        "type": "repair",
                        "name": "concept_explanation_structured_output",
                        "status": "attempted",
                        "retry_count": 1,
                    }
                )
                repair_request = request.model_copy(
                    update={
                        "validation_feedback": _concept_repair_feedback(
                            initial_error
                        )
                    }
                )
                stage = "structured_repair_generation"
                repaired_draft = await _invoke_concept_generator(
                    generator,
                    repair_request,
                )
                stage = "structured_repair_validation"
                if response_mode == "simpler_example":
                    compact_example = _validated_simpler_example(
                        repaired_draft,
                        course=course,
                        target_language=target_language,
                        labelled=labelled,
                        previous_example=request.previous_example,
                    )
                else:
                    explanation = _validated_explanation(
                        repaired_draft,
                        course=course,
                        topic=topic,
                        target_language=target_language,
                        labelled=labelled,
                    )
            if response_mode == "simpler_example":
                return {
                    "course": course,
                    "answer": format_simpler_example_markdown(compact_example),
                    "citations": [
                        item.model_dump(mode="json")
                        for item in compact_example.citations
                    ],
                    "concept_explanation_created_this_turn": False,
                    "concept_response_mode": response_mode,
                    "status": (
                        "concept_simpler_example_created"
                        if compact_example.example is not None
                        else "concept_simpler_example_unsupported"
                    ),
                    "retrieval_metadata": result["routing"],
                    "evidence": [],
                    "execution_trace": trace,
                    "activity": activity,
                    "academic_diagnostics": [
                        *list(state.get("academic_diagnostics") or []),
                        _safe_concept_diagnostic(
                            course=course,
                            topic=topic,
                            evidence=evidence,
                            outcome=(
                                "answered"
                                if compact_example.example is not None
                                else "unsupported"
                            ),
                            retry_count=int(repair_attempted),
                        ),
                    ],
                }
            return {
                "course": course,
                "answer": format_concept_explanation_markdown(explanation),
                "citations": [item.model_dump(mode="json") for item in explanation.citations],
                "concept_explanation": explanation.model_dump(mode="json"),
                "concept_explanation_created_this_turn": True,
                "concept_response_mode": response_mode,
                "status": "concept_explanation_created",
                "retrieval_metadata": result["routing"],
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
                "academic_diagnostics": [
                    *list(state.get("academic_diagnostics") or []),
                    _safe_concept_diagnostic(
                        course=course,
                        topic=topic,
                        evidence=evidence,
                        outcome="answered",
                        retry_count=int(repair_attempted),
                    ),
                ],
            }
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError) as error:
            category, field_path = _safe_failure_details(error, stage=stage)
            _log_safe_specialist_failure(
                error,
                stage=stage,
                course=course,
                topic=topic,
                evidence_returned=bool(evidence),
            )
            return {
                "answer": (
                    "تعذر على CoursePilot التحقق من شرح موثق بالكامل. ظل الشرح السابق دون تغيير."
                    if target_language == "ar"
                    else "CoursePilot could not validate a fully grounded explanation. Your previous valid explanation remains unchanged."
                ),
                "status": "concept_explanation_validation_error",
                "concept_explanation_created_this_turn": False,
                "concept_response_mode": response_mode,
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
                "academic_diagnostics": [
                    *list(state.get("academic_diagnostics") or []),
                    _safe_concept_diagnostic(
                        course=course,
                        topic=topic,
                        evidence=evidence,
                        outcome="validation_error",
                        retry_count=int(repair_attempted),
                        fallback_used=bool(state.get("concept_explanation")),
                        failure_category=category,
                        failed_field=field_path,
                    ),
                ],
                "errors": [*list(state.get("errors") or []), "concept_explanation_validation_failed"],
            }
        except Exception as error:
            _log_safe_specialist_failure(
                error,
                stage=stage,
                course=course,
                topic=topic,
                evidence_returned=bool(evidence),
            )
            if not any(item.get("type") == "tool" for item in activity):
                activity.append(
                    {"type": "tool", "name": "retrieve_course_evidence", "status": "failed"}
                )
            return {
                "answer": (
                    "تعذر على CoursePilot إنشاء الشرح بأمان. ظل الشرح السابق دون تغيير."
                    if target_language == "ar"
                    else "CoursePilot could not create the explanation safely. Your previous valid explanation remains unchanged."
                ),
                "status": "concept_explanation_error",
                "concept_explanation_created_this_turn": False,
                "concept_response_mode": response_mode,
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
                "academic_diagnostics": [
                    *list(state.get("academic_diagnostics") or []),
                    _safe_concept_diagnostic(
                        course=course,
                        topic=topic,
                        evidence=evidence,
                        outcome="generation_error",
                        retry_count=int(repair_attempted),
                        fallback_used=bool(state.get("concept_explanation")),
                        failure_category=type(error).__name__,
                        failed_field=stage,
                    ),
                ],
                "errors": [*list(state.get("errors") or []), "concept_explainer_failed"],
            }

    return concept_explainer_specialist
