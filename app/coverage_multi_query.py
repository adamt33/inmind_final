"""Bounded query planning and deterministic evidence fusion for retrieval.

The planner is advisory: it returns search queries only.  Course scope remains
owned by the validated request and all provider failures fall back to the
unchanged single-query dense retrieval path.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.agents.session_planner import CANONICAL_COURSES, COURSE_ALIASES
from app.observability import observe_current


QUERY_PLAN_VERSION = "coverage-multi-query-plan-v1"
QUERY_PLAN_PROMPT_VERSION = "coverage-multi-query-prompt-v1"
RRF_K = 60
MAX_SUBQUERIES = 3
MAX_FINAL_EVIDENCE_UNITS = 5
MAX_SUBQUERY_CHARACTERS = 300
QUERY_PLANNER_TIMEOUT_MS = 30_000


class RetrievalQueryPlan(BaseModel):
    """Strict provider-independent query-plan contract."""

    model_config = ConfigDict(extra="forbid")

    strategy: Literal["single", "multi"]
    subqueries: list[str] = Field(min_length=1, max_length=MAX_SUBQUERIES)

    @model_validator(mode="after")
    def validate_shape(self) -> "RetrievalQueryPlan":
        if self.strategy == "single" and len(self.subqueries) != 1:
            raise ValueError("single strategy requires exactly one subquery")
        if self.strategy == "multi" and len(self.subqueries) < 2:
            raise ValueError("multi strategy requires two or three subqueries")
        return self


def gemini_query_plan_response_schema() -> dict[str, Any]:
    """Return the strict plan schema in the subset accepted by Gemini.

    Gemini rejects ``additionalProperties`` at the HTTP boundary.  Removing
    that provider-incompatible keyword does not weaken the canonical model:
    every response is still parsed by ``RetrievalQueryPlan`` with
    ``extra='forbid'`` below.
    """

    def compatible(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: compatible(item)
                for key, item in value.items()
                if key != "additionalProperties"
            }
        if isinstance(value, list):
            return [compatible(item) for item in value]
        return value

    return compatible(RetrievalQueryPlan.model_json_schema())


def query_planner_http_options() -> types.HttpOptions:
    """Bound one planner request and disable hidden SDK retries."""

    return types.HttpOptions(
        timeout=QUERY_PLANNER_TIMEOUT_MS,
        retry_options=types.HttpRetryOptions(attempts=1),
    )


@dataclass(frozen=True)
class QueryPlannerResult:
    plan: RetrievalQueryPlan
    latency_ms: float
    prompt_tokens: int | None
    completion_tokens: int | None
    total_tokens: int | None
    fallback_status: str
    failure_category: str | None = None

    def safe_metadata(self) -> dict[str, Any]:
        return {
            "retrieval_strategy": (
                "multi_query" if self.plan.strategy == "multi" else "single_query"
            ),
            "subquery_count": len(self.plan.subqueries),
            "planner_latency_ms": round(self.latency_ms, 3),
            "planner_prompt_tokens": self.prompt_tokens,
            "planner_completion_tokens": self.completion_tokens,
            "planner_total_tokens": self.total_tokens,
            "planner_fallback_status": self.fallback_status,
            "planner_failure_category": self.failure_category,
            "query_plan_version": QUERY_PLAN_VERSION,
        }


QUERY_PLANNER_PROMPT = """
You plan retrieval searches for CoursePilot. Return only the strict structured
query plan. Do not answer the student's question.

Rules:
- Use strategy "single" with the original question unchanged when one evidence
  need is sufficient.
- Use strategy "multi" only for a genuinely composite question and return two
  or three short, standalone atomic evidence searches.
- Preserve the student's language, technical terms, symbols, and equations.
- Do not add facts, answers, citations, documents, courses, or formulas.
- Do not mention a course that is not already present in the request scope.
- Never return explanations or reasoning.

Validated active course: {active_course}
Student question: {question}
""".strip()


def _normalize(value: str) -> str:
    return " ".join(str(value).split()).strip()


def _course_mentions(value: str) -> set[str]:
    normalized = _normalize(value).casefold()
    mentions: set[str] = set()
    labels = {course.casefold(): course for course in CANONICAL_COURSES}
    labels.update({str(alias).casefold(): course for alias, course in COURSE_ALIASES.items()})
    for label, course in labels.items():
        if re.search(rf"(?<!\w){re.escape(label)}(?!\w)", normalized):
            mentions.add(course)
    return mentions


def _looks_answer_like(value: str) -> bool:
    normalized = _normalize(value).casefold()
    return bool(
        re.search(
            r"(?:^|[.!?]\s+)(?:the answer is|answer:|therefore|thus|hence)\b",
            normalized,
        )
        or re.search(r"\[(?:source|s)\s*\d+\]", normalized)
    )


def validate_plan_for_request(
    plan: RetrievalQueryPlan,
    *,
    original_question: str,
    active_course: str | None,
) -> RetrievalQueryPlan:
    original = _normalize(original_question)
    if not original:
        raise ValueError("original question must not be blank")
    cleaned: list[str] = []
    seen: set[str] = set()
    allowed_courses = _course_mentions(original)
    if active_course is not None:
        allowed_courses.add(active_course)
    for raw in plan.subqueries:
        query = _normalize(raw)
        if not query or len(query) > MAX_SUBQUERY_CHARACTERS:
            raise ValueError("subqueries must be nonblank and bounded")
        folded = query.casefold()
        if folded in seen:
            raise ValueError("subqueries must be unique")
        if _looks_answer_like(query):
            raise ValueError("planner output must contain searches, not answers")
        mentions = _course_mentions(query)
        if not mentions.issubset(allowed_courses):
            raise ValueError("planner cannot expand the validated course scope")
        if active_course is not None and mentions - {active_course}:
            raise ValueError("planner cannot change the active course")
        seen.add(folded)
        cleaned.append(query)
    validated = RetrievalQueryPlan(strategy=plan.strategy, subqueries=cleaned)
    if validated.strategy == "single" and cleaned[0].casefold() != original.casefold():
        raise ValueError("single-query planning must preserve the original question")
    return validated


def _usage(response: Any) -> tuple[int | None, int | None, int | None]:
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return None, None, None

    def safe(name: str) -> int | None:
        value = getattr(usage, name, None)
        return value if isinstance(value, int) and not isinstance(value, bool) else None

    return (
        safe("prompt_token_count"),
        safe("candidates_token_count"),
        safe("total_token_count"),
    )


def _request_plan(
    *, question: str, active_course: str | None, model: str, api_key: str
) -> tuple[RetrievalQueryPlan, tuple[int | None, int | None, int | None]]:
    client = genai.Client(api_key=api_key, http_options=query_planner_http_options())
    try:
        response = client.models.generate_content(
            model=model,
            contents=QUERY_PLANNER_PROMPT.format(
                active_course=active_course or "validated global scope",
                question=question,
            ),
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=gemini_query_plan_response_schema(),
                temperature=0,
            ),
        )
        parsed = (
            response.parsed
            if isinstance(response.parsed, RetrievalQueryPlan)
            else RetrievalQueryPlan.model_validate(response.parsed)
        )
        return parsed, _usage(response)
    finally:
        close = getattr(client, "close", None)
        if callable(close):
            close()


PlanRequester = Callable[
    [str, str | None, str, str],
    tuple[RetrievalQueryPlan, tuple[int | None, int | None, int | None]],
]


def plan_retrieval_queries(
    *,
    question: str,
    active_course: str | None,
    model: str,
    api_key: str,
    requester: PlanRequester | None = None,
) -> QueryPlannerResult:
    """Make at most one semantic planning request and fall back safely."""

    fallback = RetrievalQueryPlan(strategy="single", subqueries=[_normalize(question)])
    started = time.perf_counter()
    with observe_current(
        "coverage_multi_query_planner",
        as_type="generation",
        metadata={
            "operation_category": "retrieval_planning",
            "active_course": active_course,
            "query_plan_version": QUERY_PLAN_VERSION,
        },
    ) as observation:
        if not api_key.strip():
            latency = (time.perf_counter() - started) * 1000
            observation.update(
                {
                    "outcome_category": "fallback",
                    "failure_category": "configuration_unavailable",
                    "subquery_count": 1,
                }
            )
            return QueryPlannerResult(
                plan=fallback,
                latency_ms=latency,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                fallback_status="used",
                failure_category="configuration_unavailable",
            )
        try:
            selected = requester or (
                lambda q, c, m, key: _request_plan(
                    question=q, active_course=c, model=m, api_key=key
                )
            )
            raw_plan, usage = selected(question, active_course, model, api_key)
            plan = validate_plan_for_request(
                raw_plan,
                original_question=question,
                active_course=active_course,
            )
        except Exception as error:
            latency = (time.perf_counter() - started) * 1000
            category = type(error).__name__
            observation.update(
                {
                    "outcome_category": "fallback",
                    "failure_category": category,
                    "subquery_count": 1,
                }
            )
            return QueryPlannerResult(
                plan=fallback,
                latency_ms=latency,
                prompt_tokens=None,
                completion_tokens=None,
                total_tokens=None,
                fallback_status="used",
                failure_category=category,
            )
        latency = (time.perf_counter() - started) * 1000
        observation.update(
            {
                "outcome_category": "completed",
                "strategy": plan.strategy,
                "subquery_count": len(plan.subqueries),
                "prompt_token_count": usage[0],
                "completion_token_count": usage[1],
                "total_token_count": usage[2],
            }
        )
        return QueryPlannerResult(
            plan=plan,
            latency_ms=latency,
            prompt_tokens=usage[0],
            completion_tokens=usage[1],
            total_tokens=usage[2],
            fallback_status="not_used",
        )


def canonical_evidence_identity(candidate: dict[str, Any]) -> tuple[str, str, int]:
    document_id = str(candidate.get("document_id") or "").strip()
    citation_unit = str(candidate.get("citation_unit") or "").strip()
    unit_number = candidate.get("unit_number", candidate.get("page_number"))
    if not document_id or not citation_unit or isinstance(unit_number, bool):
        raise ValueError("candidate lacks canonical evidence identity")
    return document_id, citation_unit, int(unit_number)


def reciprocal_rank_fuse(
    rankings: Sequence[Sequence[dict[str, Any]]],
    *,
    active_course: str | None,
    final_k: int = MAX_FINAL_EVIDENCE_UNITS,
    rrf_k: int = RRF_K,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Fuse bounded rankings while reserving one valid unit per subquery."""

    if not 1 <= final_k <= MAX_FINAL_EVIDENCE_UNITS:
        raise ValueError("final_k must be between one and five")
    if not 1 <= len(rankings) <= MAX_SUBQUERIES:
        raise ValueError("one to three rankings are required")
    expected_course = normalize_course_name(active_course) if active_course else None
    scores: dict[tuple[str, str, int], float] = {}
    best_rank: dict[tuple[str, str, int], int] = {}
    candidates: dict[tuple[str, str, int], dict[str, Any]] = {}
    valid_rankings: list[list[tuple[tuple[str, str, int], dict[str, Any]]]] = []
    for ranking in rankings:
        valid: list[tuple[tuple[str, str, int], dict[str, Any]]] = []
        seen_in_ranking: set[tuple[str, str, int]] = set()
        for rank, candidate in enumerate(list(ranking)[:5], start=1):
            if expected_course and normalize_course_name(candidate.get("course")) != expected_course:
                continue
            identity = canonical_evidence_identity(candidate)
            if identity in seen_in_ranking:
                continue
            seen_in_ranking.add(identity)
            valid.append((identity, candidate))
            scores[identity] = scores.get(identity, 0.0) + 1.0 / (rrf_k + rank)
            best_rank[identity] = min(best_rank.get(identity, rank), rank)
            candidates.setdefault(identity, candidate)
        valid_rankings.append(valid)
    selected: list[tuple[str, str, int]] = []
    selected_set: set[tuple[str, str, int]] = set()
    for ranking in valid_rankings:
        representative = next(
            (identity for identity, _ in ranking if identity not in selected_set), None
        )
        if representative is not None and len(selected) < final_k:
            selected.append(representative)
            selected_set.add(representative)
    fused_order = sorted(
        candidates,
        key=lambda identity: (
            -scores[identity],
            best_rank[identity],
            identity[0],
            identity[1],
            identity[2],
        ),
    )
    for identity in fused_order:
        if len(selected) >= final_k:
            break
        if identity not in selected_set:
            selected.append(identity)
            selected_set.add(identity)
    output = []
    for rank, identity in enumerate(selected, start=1):
        candidate = dict(candidates[identity])
        sources = list(candidate.get("retrieval_sources") or ["dense"])
        if "multi_query" not in sources:
            sources.append("multi_query")
        candidate.update(
            {
                "rrf_score": scores[identity],
                "retrieval_sources": sources,
                "multi_query_rank": rank,
            }
        )
        output.append(candidate)
    return output, {
        "candidates_fused": len(candidates),
        "final_evidence_unit_count": len(output),
    }


def normalize_course_name(value: Any) -> str:
    return " ".join(str(value or "").split()).casefold()
