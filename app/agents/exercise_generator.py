"""Evidence-grounded practice exercise generation for CoursePilot."""

from __future__ import annotations

import inspect
import json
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
from app.agents.state import CoursePilotAgentState
from app.catalog import build_coursepilot_catalog
from app.course_skills import CourseSkillProfile, get_course_skill
from app.core.config import get_settings
from app.observability import generation_usage_metadata, observe_current
from app.language_control import (
    answer_matches_target_language,
    determine_response_language,
    target_language_instruction,
)

Difficulty = Literal["introductory", "intermediate", "advanced"]
RequestedDifficulty = Literal[
    "introductory", "intermediate", "advanced", "mixed"
]
ExerciseType = Literal[
    "conceptual", "calculation", "application", "analysis", "code", "comparison"
]

EXERCISE_SET_SCHEMA_VERSION = "1.0"
DEFAULT_EXERCISE_COUNT = 3
MIN_EXERCISE_COUNT = 1
MAX_EXERCISE_COUNT = 8
EXERCISE_GENERATOR_PROMPT = (
    "Create practice exercises and answer keys using only the supplied CoursePilot "
    "evidence. Produce exactly the requested count. Exercise numbers must start at "
    "one and be consecutive. Each answer must have the same number as its exercise. "
    "Every question, hint, answer, and solution method must be supported by its "
    "allowed source identifiers, and each source identifier list must be unique. "
    "Use the explicitly requested exercise types when the evidence supports them. "
    "New practice values are allowed only when the "
    "evidence supplies the underlying method or rule. Never invent facts, formulas, "
    "theorems, definitions, code behavior, or derivation steps. If a requested "
    "calculation or code exercise is unsupported, use a supported conceptual or "
    "application exercise and state the limitation. Return only structured output."
)

_EXERCISE_REQUEST_PATTERN = re.compile(
    r"(?i)(?:\b(?:give|create|generate|make|write)\b.{0,80}"
    r"\b(?:exercises?|problems?|practice\s+(?:questions?|activities)|quiz)\b|"
    r"\bquiz\s+me\b|\bpractice\s+(?:questions?|exercises?)\b|"
    r"(?:تمارين|أسئلة\s+تدريبية|اختبرني))"
)
_PREVIOUS_EXERCISE_PATTERN = re.compile(
    r"(?i)(?:\bprevious\s+(?:exercises?|problems?|questions?)\b|"
    r"\b(?:make|turn)\s+(?:them|these|those)\s+(?:harder|more\s+advanced)\b|"
    r"\b(?:harder|more\s+advanced)\s+(?:exercises?|versions?)\b)"
)
_CONCEPT_CONTEXT_PATTERN = re.compile(
    r"(?i)(?:\bthis\s+concept\b|\bwhat\s+you\s+explained\b|"
    r"\bthe\s+(?:latest|previous)\s+explanation\b)"
)
_PLAN_CONTEXT_PATTERN = re.compile(
    r"(?i)(?:\bthis\s+(?:(?:tutoring|session)\s+plan|plan|session(?:\s+topic)?|agenda)\b|"
    r"\b(?:latest|previous)\s+(?:plan|session|agenda)\b|"
    r"\bbased\s+on\s+this\s+(?:session\s+)?plan\b)"
)
_GENERIC_CONTEXT_PATTERN = re.compile(
    r"(?i)\b(?:this|that|these|those|them)\b"
)
_COUNT_PATTERN = re.compile(
    r"(?i)\b([1-8]|one|two|three|four|five|six|seven|eight)\b\s*"
    r"(?:(?:introductory|beginner|easy|intermediate|advanced|hard)\s+)?"
    r"(?:exercises?|problems?|questions?)"
)
_COUNT_WORDS = {
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
}
_DIFFICULTY_PATTERN = re.compile(
    r"(?i)\b(introductory|beginner|easy|intermediate|advanced|harder|hard)\b"
)
_TYPE_WORDS: tuple[ExerciseType, ...] = (
    "conceptual",
    "calculation",
    "application",
    "analysis",
    "code",
    "comparison",
)


class Exercise(BaseModel):
    """One bounded evidence-grounded practice question."""

    model_config = ConfigDict(extra="forbid")

    exercise_number: int = Field(ge=1, le=MAX_EXERCISE_COUNT)
    exercise_type: ExerciseType
    difficulty: Difficulty
    question: str = Field(min_length=1, max_length=3000)
    optional_hint: str | None = Field(default=None, max_length=1500)
    source_ids: list[str] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def unique_sources(self) -> "Exercise":
        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("exercise source identifiers must be unique")
        return self


class ExerciseAnswer(BaseModel):
    """One evidence-grounded answer aligned to an exercise number."""

    model_config = ConfigDict(extra="forbid")

    exercise_number: int = Field(ge=1, le=MAX_EXERCISE_COUNT)
    concise_answer: str = Field(min_length=1, max_length=3000)
    solution_steps: list[str] = Field(default_factory=list, max_length=8)
    source_ids: list[str] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def valid_answer(self) -> "ExerciseAnswer":
        if len(self.source_ids) != len(set(self.source_ids)):
            raise ValueError("answer source identifiers must be unique")
        if any(not step.strip() for step in self.solution_steps):
            raise ValueError("solution steps must be nonblank")
        return self


class ExerciseCitation(BaseModel):
    """Authoritative citation metadata copied from retrieved evidence."""

    model_config = ConfigDict(extra="forbid")

    source_id: str = Field(pattern=r"^S[1-5]$")
    course: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    filename: str = Field(min_length=1)
    citation_unit: str = Field(min_length=1)
    unit_number: int | str
    page_number: int | None = None


class ExerciseSet(BaseModel):
    """Strict checkpoint-safe grounded exercise set."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = EXERCISE_SET_SCHEMA_VERSION
    title: str = Field(min_length=1, max_length=500)
    course: str = Field(min_length=1, max_length=120)
    topic: str = Field(min_length=1, max_length=300)
    requested_difficulty: RequestedDifficulty
    exercises: list[Exercise] = Field(
        min_length=MIN_EXERCISE_COUNT, max_length=MAX_EXERCISE_COUNT
    )
    answer_key: list[ExerciseAnswer] = Field(
        min_length=MIN_EXERCISE_COUNT, max_length=MAX_EXERCISE_COUNT
    )
    citations: list[ExerciseCitation] = Field(min_length=1, max_length=5)
    limitations: list[str] = Field(default_factory=list, max_length=5)

    @model_validator(mode="after")
    def validate_alignment(self) -> "ExerciseSet":
        expected = list(range(1, len(self.exercises) + 1))
        exercise_numbers = [item.exercise_number for item in self.exercises]
        answer_numbers = [item.exercise_number for item in self.answer_key]
        if exercise_numbers != expected:
            raise ValueError("exercise numbers must be consecutive and ordered")
        if answer_numbers != expected:
            raise ValueError("answer numbers must match exercises exactly")
        normalized_questions = [_normalized_question(item.question) for item in self.exercises]
        if len(normalized_questions) != len(set(normalized_questions)):
            raise ValueError("exercise questions must be unique")
        for index, left in enumerate(normalized_questions):
            for right in normalized_questions[index + 1 :]:
                if _token_similarity(left, right) >= 0.85:
                    raise ValueError("exercise questions must not be nearly identical")
        citation_ids = [item.source_id for item in self.citations]
        if len(citation_ids) != len(set(citation_ids)):
            raise ValueError("exercise citations must be unique")
        allowed = set(citation_ids)
        referenced = {
            source_id
            for item in (*self.exercises, *self.answer_key)
            for source_id in item.source_ids
        }
        if not referenced.issubset(allowed):
            raise ValueError("exercise set contains an unknown source identifier")
        if referenced != allowed:
            raise ValueError("every citation must support an exercise or answer")
        return self


# Gemini wire models intentionally omit extra="forbid" because the current
# Gemini Developer API rejects response schemas containing additionalProperties.
class ExerciseWire(BaseModel):
    exercise_number: int
    exercise_type: ExerciseType
    difficulty: Difficulty
    question: str
    optional_hint: str | None = None
    source_ids: list[str]


class ExerciseAnswerWire(BaseModel):
    exercise_number: int
    concise_answer: str
    solution_steps: list[str]
    source_ids: list[str]


class ExerciseSetWire(BaseModel):
    title: str
    exercises: list[ExerciseWire]
    answer_key: list[ExerciseAnswerWire]
    limitations: list[str]


class ExerciseGenerationRequest(BaseModel):
    """Bounded transient input for an injectable structured generator."""

    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True)

    course: str
    topic: str
    question: str
    count: int = Field(ge=MIN_EXERCISE_COUNT, le=MAX_EXERCISE_COUNT)
    requested_difficulty: RequestedDifficulty
    requested_types: list[ExerciseType] = Field(default_factory=list, max_length=8)
    target_language: Literal["en", "ar"]
    labelled_evidence: dict[str, dict[str, Any]]
    course_skill: CourseSkillProfile | None = None
    allowed_exercise_types: list[ExerciseType] = Field(default_factory=list, max_length=6)


ExerciseSetGenerator = Callable[
    [ExerciseGenerationRequest],
    Mapping[str, Any] | BaseModel | Awaitable[Mapping[str, Any] | BaseModel],
]


def _normalized_question(value: str) -> str:
    return " ".join(re.findall(r"\w+", value.casefold(), flags=re.UNICODE))


def _token_similarity(left: str, right: str) -> float:
    left_tokens = set(left.split())
    right_tokens = set(right.split())
    union = left_tokens | right_tokens
    return len(left_tokens & right_tokens) / len(union) if union else 1.0


def is_exercise_generation_request(
    question: str,
    *,
    has_exercise_context: bool = False,
) -> bool:
    """Recognize direct or contextual exercise-generation intent."""

    cleaned = str(question or "").strip()
    return bool(
        _EXERCISE_REQUEST_PATTERN.search(cleaned)
        or (has_exercise_context and _PREVIOUS_EXERCISE_PATTERN.search(cleaned))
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


def _requested_count(question: str, previous: Mapping[str, Any]) -> int:
    match = _COUNT_PATTERN.search(question)
    if match:
        raw = match.group(1).casefold()
        return int(raw) if raw.isdigit() else _COUNT_WORDS[raw]
    if _PREVIOUS_EXERCISE_PATTERN.search(question):
        exercises = previous.get("exercises")
        if isinstance(exercises, list) and MIN_EXERCISE_COUNT <= len(exercises) <= MAX_EXERCISE_COUNT:
            return len(exercises)
    return DEFAULT_EXERCISE_COUNT


def _requested_difficulty(
    question: str,
    previous: Mapping[str, Any],
) -> RequestedDifficulty:
    match = _DIFFICULTY_PATTERN.search(question)
    if match:
        raw = match.group(1).casefold()
        if raw in {"introductory", "beginner", "easy"}:
            return "introductory"
        if raw == "intermediate":
            return "intermediate"
        return "advanced"
    if _PREVIOUS_EXERCISE_PATTERN.search(question):
        current = str(previous.get("requested_difficulty") or "mixed")
        return {
            "introductory": "intermediate",
            "intermediate": "advanced",
            "advanced": "advanced",
            "mixed": "advanced",
        }.get(current, "advanced")  # type: ignore[return-value]
    return "mixed"


def _requested_types(question: str) -> list[ExerciseType]:
    lowered = question.casefold()
    return [item for item in _TYPE_WORDS if re.search(rf"\b{item}\b", lowered)]


def _explicit_topic(question: str) -> str:
    cleaned = " ".join(str(question or "").strip().split())
    patterns = (
        r"(?i)^.*?\b(?:exercises?|problems?|practice\s+questions?)\s+(?:on|about|for)\s+(.+)$",
        r"(?i)^.*?\bquiz\s+me\s+(?:on|about)\s+(.+)$",
        r"(?i)^.*?\b(?:on|about)\s+(.+?)\s+(?:exercises?|problems?)\.?$",
        r"^.*?(?:تمارين|أسئلة\s+تدريبية)\s+(?:عن|حول)\s+(.+)$",
    )
    topic = ""
    for pattern in patterns:
        match = re.match(pattern, cleaned)
        if match:
            topic = match.group(1)
            break
    topic = topic.split(":", 1)[0]
    topic = re.sub(
        r"(?i)\s+(?:in|from|using)\s+(?:the\s+)?(?:course\s+)?"
        r"(?:material|materials|course|lecture|lectures)\.?$",
        "",
        topic,
    )
    from app.agents.session_planner import COURSE_ALIASES

    for alias in sorted(COURSE_ALIASES, key=len, reverse=True):
        topic = re.sub(
            rf"(?i)\s+(?:in|for|from|using)\s+(?:the\s+)?{re.escape(alias)}"
            r"(?:\s+(?:course|material))?\.?$",
            "",
            topic,
        )
    topic = topic.strip(" .,:;-")[:300]
    if re.fullmatch(
        r"(?i)(?:this|that|these|those|them)(?:\s+(?:concept|(?:tutoring|session)\s+plan|plan|session(?:\s+topic)?|agenda))?",
        topic,
    ):
        return ""
    return re.sub(r"(?i)^the\s+", "", topic).strip()


def resolve_exercise_request(
    state: CoursePilotAgentState,
    *,
    catalog_loader: CatalogLoader = build_coursepilot_catalog,
) -> tuple[str, str, int, RequestedDifficulty, list[ExerciseType]]:
    """Resolve exact course/topic/count/difficulty without cross-thread inference."""

    question = str(state.get("question") or "").strip()
    explanation = state.get("concept_explanation")
    explanation = explanation if isinstance(explanation, Mapping) else {}
    plan = state.get("session_plan")
    plan = plan if isinstance(plan, Mapping) else {}
    previous = state.get("exercise_set")
    previous = previous if isinstance(previous, Mapping) else {}
    artifacts = [item for item in (explanation, plan, previous) if item]
    reference = str(state.get("artifact_reference") or "none")
    reference_artifact = {
        "latest_concept": explanation,
        "latest_session_plan": plan,
        "latest_exercise_set": previous,
    }.get(reference, {})
    if reference != "none" and not reference_artifact:
        raise ValueError("The requested exercise context is unavailable")
    concept_ref = bool(_CONCEPT_CONTEXT_PATTERN.search(question))
    plan_ref = bool(_PLAN_CONTEXT_PATTERN.search(question))
    previous_ref = bool(_PREVIOUS_EXERCISE_PATTERN.search(question))
    if reference == "none" and sum((concept_ref, plan_ref, previous_ref)) > 1:
        raise ValueError("The exercise context is ambiguous")
    explicit_topic = _explicit_topic(question)
    if (
        not str(state.get("interpreted_topic") or "").strip()
        and not explicit_topic
        and reference == "none"
        and not (concept_ref or plan_ref or previous_ref)
        and _GENERIC_CONTEXT_PATTERN.search(question)
        and len(artifacts) > 1
    ):
        raise ValueError("The exercise context is ambiguous")

    selected: Mapping[str, Any] = reference_artifact
    if reference == "none" and concept_ref:
        selected = explanation
    elif reference == "none" and plan_ref:
        selected = plan
    elif reference == "none" and previous_ref:
        selected = previous
    if reference == "none" and (concept_ref or plan_ref or previous_ref) and not selected:
        raise ValueError("The requested exercise context is unavailable")

    allowed = _catalog_courses(catalog_loader)
    interpreted_course_raw = str(state.get("interpreted_course") or "").strip()
    interpreted_course = (
        normalize_session_course(interpreted_course_raw)
        if interpreted_course_raw
        else None
    )
    explicit_course_raw = str(state.get("course") or "").strip()
    explicit_course = (
        normalize_session_course(explicit_course_raw) if explicit_course_raw else None
    )
    named_course = _course_in_question(question, allowed)
    selected_course = normalize_session_course(str(selected.get("course") or ""))
    course = interpreted_course or explicit_course or selected_course or named_course
    if course not in allowed:
        raise ValueError("A supported course must be selected explicitly")
    interpreted_topic = str(state.get("interpreted_topic") or "").strip()
    if (
        selected
        and selected_course
        and selected_course != course
        and not (interpreted_topic or explicit_topic)
    ):
        raise ValueError("Course switching requires an explicit topic")

    topic = (
        interpreted_topic
        or str(selected.get("topic") or "").strip()
        or explicit_topic
    )
    if not topic:
        raise ValueError("A specific exercise topic must be identified")
    interpreted_count = state.get("exercise_count")
    count = (
        interpreted_count
        if isinstance(interpreted_count, int)
        and not isinstance(interpreted_count, bool)
        and MIN_EXERCISE_COUNT <= interpreted_count <= MAX_EXERCISE_COUNT
        else _requested_count(question, previous)
    )
    interpreted_difficulty = state.get("interpreted_difficulty")
    difficulty: RequestedDifficulty = (
        interpreted_difficulty
        if interpreted_difficulty
        in {"introductory", "intermediate", "advanced", "mixed"}
        else _requested_difficulty(question, previous)
    )  # type: ignore[assignment]
    requested_types = _requested_types(question)
    if len(requested_types) > count:
        raise ValueError("More exercise types were requested than exercises")
    return course, topic, count, difficulty, requested_types


def _source_context(labelled: Mapping[str, Mapping[str, Any]]) -> str:
    return "\n\n".join(
        f"[{source_id}]\nContent: {item.get('text', '')}"
        for source_id, item in labelled.items()
    )


_CALCULATION_EVIDENCE_PATTERN = re.compile(
    r"(?i)(?:\b(?:calculate|compute|equation|formula|complexity|probability|"
    r"latency|throughput|normalization|functional dependency)\b|[=+*/^]|\\frac)"
)
_CODE_EVIDENCE_PATTERN = re.compile(
    r"(?i)(?:\b(?:code|program|algorithm|function|class|method|sql|select|"
    r"query|pseudocode|implementation)\b|```|\b(?:for|while)\s*\()"
)


def allowed_course_skill_types(
    profile: CourseSkillProfile,
    evidence: Sequence[Mapping[str, Any]],
) -> tuple[ExerciseType, ...]:
    """Activate conditional capabilities only from retrieved course evidence."""

    joined = "\n".join(str(item.get("text") or "") for item in evidence)
    active = list(profile.supported_exercise_types)
    for conditional in profile.conditional_exercise_types:
        if conditional == "calculation" and _CALCULATION_EVIDENCE_PATTERN.search(joined):
            active.append(conditional)
        elif conditional == "code" and _CODE_EVIDENCE_PATTERN.search(joined):
            active.append(conditional)
    return tuple(dict.fromkeys(active))  # type: ignore[return-value]


def generate_grounded_exercise_set(
    request: ExerciseGenerationRequest,
) -> Mapping[str, Any]:
    """Generate one structured exercise set with CoursePilot's Gemini client."""

    settings = get_settings()
    api_key = settings.get_gemini_api_key()
    if not api_key:
        raise RuntimeError("Exercise generation model is unavailable")
    type_instruction = (
        ", ".join(request.requested_types)
        if request.requested_types
        else "choose evidence-supported exercise types"
    )
    skill_projection = (
        request.course_skill.generation_projection(
            selected_types=request.allowed_exercise_types
        )
        if request.course_skill is not None and request.allowed_exercise_types
        else "legacy-compatible baseline request"
    )
    prompt = (
        f"{EXERCISE_GENERATOR_PROMPT}\n\n"
        f"{LATEX_MARKDOWN_INSTRUCTION}\n\n"
        f"{target_language_instruction(request.target_language)}\n\n"
        f"Course: {request.course}\nTopic: {request.topic}\n"
        f"Exercise count: {request.count}\n"
        f"Requested set difficulty: {request.requested_difficulty}\n"
        f"Requested types: {type_instruction}\n"
        f"Course capability policy: {skill_projection}\n"
        "Every generated exercise_type must be one of the allowed course-skill "
        "exercise types above.\n"
        f"Current request: {request.question}\n"
        f"Allowed source identifiers: {', '.join(request.labelled_evidence)}\n\n"
        f"CoursePilot evidence:\n{_source_context(request.labelled_evidence)}"
    )
    client = genai.Client(api_key=api_key)
    with observe_current(
        "model_generation",
        as_type="generation",
        model=settings.generation_model,
        metadata={
            "provider_name": "gemini",
            "model_name": settings.generation_model,
            "course_skill_id": (
                request.course_skill.skill_id if request.course_skill else None
            ),
            "course_skill_version": (
                request.course_skill.version if request.course_skill else None
            ),
            "course_skill_selection_status": (
                "selected" if request.course_skill else None
            ),
            "discipline_family": (
                request.course_skill.discipline_family if request.course_skill else None
            ),
            "supported_exercise_types": request.allowed_exercise_types,
        },
    ) as observation:
        response = client.models.generate_content(
            model=settings.generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=ExerciseSetWire,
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
    raise ValueError("Gemini returned no structured exercise set")


def _citation(source_id: str, item: Mapping[str, Any]) -> ExerciseCitation:
    source_course = str(item.get("course") or "")
    return ExerciseCitation(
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


def _validated_exercise_set(
    draft: Mapping[str, Any] | BaseModel,
    *,
    request: ExerciseGenerationRequest,
) -> ExerciseSet:
    value = draft.model_dump() if isinstance(draft, BaseModel) else dict(draft)
    exercises = value.get("exercises") or []
    answers = value.get("answer_key") or []
    if len(exercises) != request.count or len(answers) != request.count:
        raise ValueError("Gemini did not return the requested exercise count")
    allowed_types = set(request.allowed_exercise_types)
    if allowed_types and any(
        not isinstance(item, Mapping) or item.get("exercise_type") not in allowed_types
        for item in exercises
    ):
        raise ValueError("Exercise content used a type outside the selected course skill")
    references: list[str] = []
    for item in (*exercises, *answers):
        if not isinstance(item, Mapping):
            continue
        for source_id in item.get("source_ids") or []:
            if not isinstance(source_id, str) or source_id not in request.labelled_evidence:
                raise ValueError("Exercise content cited evidence outside retrieval")
            if source_id not in references:
                references.append(source_id)
    if not references:
        raise ValueError("Exercise content did not cite retrieved evidence")
    citations = [
        _citation(source_id, request.labelled_evidence[source_id])
        for source_id in references
    ]
    if any(item.course != request.course for item in citations):
        raise ValueError("Exercise citation course does not match selected course")
    exercise_set = ExerciseSet.model_validate(
        {
            "schema_version": EXERCISE_SET_SCHEMA_VERSION,
            "title": value.get("title"),
            "course": request.course,
            "topic": request.topic,
            "requested_difficulty": request.requested_difficulty,
            "exercises": exercises,
            "answer_key": answers,
            "citations": [item.model_dump(mode="json") for item in citations],
            "limitations": value.get("limitations") or [],
        }
    )
    validate_latex_transport(
        [
            exercise_set.title,
            exercise_set.topic,
            *(item.question for item in exercise_set.exercises),
            *(item.optional_hint or "" for item in exercise_set.exercises),
            *(item.concise_answer for item in exercise_set.answer_key),
            *(step for item in exercise_set.answer_key for step in item.solution_steps),
            *exercise_set.limitations,
        ]
    )
    if request.requested_types:
        actual_types = [item.exercise_type for item in exercise_set.exercises]
        missing_types = {
            requested_type
            for requested_type in request.requested_types
            if requested_type not in actual_types
        }
        if missing_types:
            limitation_text = " ".join(exercise_set.limitations).casefold()
            safely_disclosed = all(
                requested_type in limitation_text for requested_type in missing_types
            ) and any(
                marker in limitation_text
                for marker in ("insufficient", "unsupported", "not support", "unavailable", "lack")
            )
            if not safely_disclosed:
                raise ValueError(
                    "Gemini omitted a requested exercise type without a safe limitation"
                )
    if request.requested_difficulty != "mixed" and any(
        item.difficulty != request.requested_difficulty
        for item in exercise_set.exercises
    ):
        raise ValueError("Exercise difficulty does not match the request")
    academic_text = "\n".join(
        [
            *(item.question for item in exercise_set.exercises),
            *(item.optional_hint or "" for item in exercise_set.exercises),
            *(item.concise_answer for item in exercise_set.answer_key),
            *(step for item in exercise_set.answer_key for step in item.solution_steps),
        ]
    )
    if not answer_matches_target_language(
        academic_text, request.target_language
    ).passed:
        raise ValueError("Exercise set does not match requested response language")
    return exercise_set


def _labels(source_ids: Sequence[str]) -> str:
    return " ".join(f"[{item}]" for item in source_ids)


def format_exercise_set_markdown(exercise_set: ExerciseSet) -> str:
    """Render one complete canonical visible exercise set."""

    lines = [
        f"## Exercise Set: {exercise_set.title}",
        "",
        f"- **Course:** {exercise_set.course}",
        f"- **Topic:** {exercise_set.topic}",
        f"- **Difficulty:** {exercise_set.requested_difficulty.capitalize()}",
    ]
    for item in exercise_set.exercises:
        lines.extend(
            [
                "",
                f"### Exercise {item.exercise_number} - {item.exercise_type.capitalize()}",
                f"{item.question} {_labels(item.source_ids)}",
            ]
        )
        if item.optional_hint:
            lines.append(f"- **Hint:** {item.optional_hint}")
    lines.extend(["", "## Answer Key"])
    for item in exercise_set.answer_key:
        lines.extend(
            [
                "",
                f"### Exercise {item.exercise_number}",
                f"{item.concise_answer} {_labels(item.source_ids)}",
            ]
        )
        if item.solution_steps:
            lines.append("- **Steps:**")
            lines.extend(f"  - {step}" for step in item.solution_steps)
    lines.extend(["", "### Sources"])
    lines.extend(
        f"- [{item.source_id}] {item.filename} - "
        f"{item.citation_unit.capitalize()} {item.unit_number}"
        for item in exercise_set.citations
    )
    meaningful = meaningful_limitations(exercise_set.limitations)
    if meaningful:
        lines.extend(["", "### Limitations"])
        lines.extend(f"- {item}" for item in meaningful)
    return "\n".join(lines)


def make_exercise_generator_specialist(
    tool_loader: MCPToolLoader | CoursePilotMCPToolProvider,
    *,
    generator: ExerciseSetGenerator = generate_grounded_exercise_set,
    catalog_loader: CatalogLoader = build_coursepilot_catalog,
) -> Callable[[CoursePilotAgentState], Awaitable[CoursePilotAgentState]]:
    """Create the MCP-retrieval-only exercise generator specialist."""

    provider = (
        tool_loader
        if isinstance(tool_loader, CoursePilotMCPToolProvider)
        else CoursePilotMCPToolProvider(tool_loader)
    )

    async def exercise_generator_specialist(
        state: CoursePilotAgentState,
    ) -> CoursePilotAgentState:
        activity = [
            *list(state.get("activity") or []),
            {"type": "agent", "name": "exercise_generator_specialist"},
        ]
        trace = [
            *list(state.get("execution_trace") or []),
            "exercise_generator_specialist",
        ]
        target_language = determine_response_language(
            str(state.get("question") or ""),
            state.get("response_language", "auto"),
        ).target_language
        try:
            course, topic, count, difficulty, requested_types = resolve_exercise_request(
                state, catalog_loader=catalog_loader
            )
            course_skill = get_course_skill(course)
        except ValueError:
            return {
                "answer": (
                    "يرجى تحديد المقرر والموضوع أو المرجع السابق المطلوب للتمارين."
                    if target_language == "ar"
                    else "Please select a supported course and identify the topic or prior artifact for these exercises."
                ),
                "status": "exercise_generation_clarification_required",
                "exercise_set_created_this_turn": False,
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
            }
        declared_types = set(course_skill.supported_exercise_types) | set(
            course_skill.conditional_exercise_types
        )
        unsupported_requested = [
            item for item in requested_types if item not in declared_types
        ]
        skill_activity = course_skill.safe_activity(
            selected_types=course_skill.supported_exercise_types
        )
        activity.append(skill_activity)
        if unsupported_requested:
            return {
                "course": course,
                "answer": (
                    "The selected course skill does not support the requested exercise "
                    "type. Choose one of: "
                    + ", ".join(course_skill.supported_exercise_types)
                    + "."
                ),
                "status": "exercise_generation_unsupported_type",
                "exercise_set_created_this_turn": False,
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
            }
        try:
            tools = await provider.get_tools()
            result = await retrieve_evidence_with_tools(
                tools,
                question=(
                    f"Find course evidence supporting {count} {difficulty} practice "
                    f"exercises and answer methods about {topic}."
                ),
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
                return {
                    "answer": (
                        "لم توفر مواد CoursePilot أدلة كافية لإنشاء تمارين صحيحة بأمان."
                        if target_language == "ar"
                        else "The CoursePilot materials did not provide enough evidence to create correct exercises safely."
                    ),
                    "status": "exercise_generation_insufficient_evidence",
                    "exercise_set_created_this_turn": False,
                    "evidence": [],
                    "execution_trace": trace,
                    "activity": activity,
                }
            allowed_types = allowed_course_skill_types(course_skill, evidence)
            skill_activity["supported_exercise_types"] = list(allowed_types)
            unavailable_requested = [
                item for item in requested_types if item not in allowed_types
            ]
            if unavailable_requested:
                return {
                    "course": course,
                    "answer": (
                        "The selected course skill cannot support the requested exercise "
                        "type from the available lecture evidence. Choose one of: "
                        + ", ".join(allowed_types)
                        + "."
                    ),
                    "status": "exercise_generation_unsupported_type",
                    "exercise_set_created_this_turn": False,
                    "evidence": [],
                    "execution_trace": trace,
                    "activity": activity,
                }
            labelled = {f"S{index}": item for index, item in enumerate(evidence[:5], 1)}
            request = ExerciseGenerationRequest(
                course=course,
                topic=topic,
                question=str(state.get("question") or ""),
                count=count,
                requested_difficulty=difficulty,
                requested_types=requested_types,
                target_language=target_language,
                labelled_evidence=labelled,
                course_skill=course_skill,
                allowed_exercise_types=list(allowed_types),
            )
            proposed = generator(request)
            draft = await proposed if inspect.isawaitable(proposed) else proposed
            exercise_set = _validated_exercise_set(draft, request=request)
            return {
                "course": course,
                "answer": format_exercise_set_markdown(exercise_set),
                "citations": [
                    item.model_dump(mode="json") for item in exercise_set.citations
                ],
                "exercise_set": exercise_set.model_dump(mode="json"),
                "exercise_set_created_this_turn": True,
                "status": "exercise_set_created",
                "retrieval_metadata": result["routing"],
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
            }
        except (ValidationError, ValueError, TypeError, json.JSONDecodeError):
            return {
                "answer": (
                    "تعذر على CoursePilot التحقق من مجموعة تمارين موثقة بالكامل. بقيت المجموعة السابقة دون تغيير."
                    if target_language == "ar"
                    else "CoursePilot could not validate a fully grounded exercise set. Your previous valid exercise set remains unchanged."
                ),
                "status": "exercise_generation_validation_error",
                "exercise_set_created_this_turn": False,
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
                "errors": [
                    *list(state.get("errors") or []),
                    "exercise_generation_validation_failed",
                ],
            }
        except Exception:
            if not any(item.get("type") == "tool" for item in activity):
                activity.append(
                    {"type": "tool", "name": "retrieve_course_evidence", "status": "failed"}
                )
            return {
                "answer": (
                    "تعذر على CoursePilot إنشاء التمارين بأمان. بقيت المجموعة السابقة دون تغيير."
                    if target_language == "ar"
                    else "CoursePilot could not create the exercises safely. Your previous valid exercise set remains unchanged."
                ),
                "status": "exercise_generation_error",
                "exercise_set_created_this_turn": False,
                "evidence": [],
                "execution_trace": trace,
                "activity": activity,
                "errors": [
                    *list(state.get("errors") or []),
                    "exercise_generator_failed",
                ],
            }

    return exercise_generator_specialist
