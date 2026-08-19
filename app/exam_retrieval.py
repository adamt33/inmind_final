"""Read-only, per-topic course-filtered lecture retrieval for exam generation."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable

from app.core.config import Settings, get_settings
from app.document_routing import SINGLE_CORPUS_STRATEGY, retrieve_active_documents
from app.exam_contracts import CitationMetadata, ExamRequest


TOP_K_PER_TOPIC = 5
_NON_LECTURE_FILENAME = re.compile(
    r"(?:^|[^a-z0-9])(?:exam|assignment|solution|answer[ _-]?key)(?:[^a-z0-9]|$)",
    re.IGNORECASE,
)


class ExamEvidenceUnavailable(RuntimeError):
    """Sanitized failure for missing or unsafe lecture evidence."""


@dataclass(frozen=True)
class ExamEvidenceUnit:
    citation: CitationMetadata
    text: str
    topic: str


@dataclass(frozen=True)
class ExamEvidenceBundle:
    units: dict[str, ExamEvidenceUnit]
    topic_source_ids: dict[str, tuple[str, ...]]
    retrieval_calls: int
    retrieved_results: int
    latency_ms: float

    @property
    def citations(self) -> dict[str, CitationMetadata]:
        return {key: value.citation for key, value in self.units.items()}


RetrievalFunction = Callable[..., tuple[list[dict[str, Any]], dict[str, Any]]]


class ProductionCourseEvidenceLoader:
    """Use promoted dense retrieval once per bounded topic, with no writes."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        retrieval_function: RetrievalFunction = retrieve_active_documents,
    ) -> None:
        self.settings = settings or get_settings()
        self.retrieval_function = retrieval_function

    async def __call__(self, request: ExamRequest) -> ExamEvidenceBundle:
        started = perf_counter()
        collected: list[tuple[str, dict[str, Any]]] = []
        for topic in request.topics:
            try:
                matches, routing = await asyncio.to_thread(
                    self.retrieval_function,
                    question=topic,
                    course=request.course,
                    top_k=TOP_K_PER_TOPIC,
                    settings=self.settings,
                    retrieval_strategy="dense",
                    document_id=None,
                )
            except Exception:
                raise ExamEvidenceUnavailable(
                    "Course lecture retrieval was unavailable."
                ) from None
            if (
                routing.get("course_filter") != request.course
                or routing.get("strategy") != SINGLE_CORPUS_STRATEGY
            ):
                raise ExamEvidenceUnavailable(
                    "Course lecture retrieval used an invalid scope."
                )
            valid = [
                item
                for item in matches[:TOP_K_PER_TOPIC]
                if _safe_match(item, course=request.course)
            ]
            if not valid:
                raise ExamEvidenceUnavailable(
                    "A requested topic had no suitable course lecture evidence."
                )
            collected.extend((topic, item) for item in valid)

        unique: dict[tuple[str, str, str], tuple[str, dict[str, Any]]] = {}
        topic_keys: dict[str, list[tuple[str, str, str]]] = {
            topic: [] for topic in request.topics
        }
        for topic, match in collected:
            unit = match.get("unit_number", match.get("page_number"))
            key = (
                str(match.get("document_id") or ""),
                str(match.get("citation_unit") or "page"),
                str(unit),
            )
            unique.setdefault(key, (topic, match))
            if key not in topic_keys[topic]:
                topic_keys[topic].append(key)
        key_to_source = {
            key: f"S{index}"
            for index, key in enumerate(unique, start=1)
        }
        units: dict[str, ExamEvidenceUnit] = {}
        for key, (topic, match) in unique.items():
            source_id = key_to_source[key]
            unit_number = match.get("unit_number", match.get("page_number"))
            units[source_id] = ExamEvidenceUnit(
                citation=CitationMetadata(
                    source_id=source_id,
                    course=request.course,
                    document_id=str(match["document_id"]),
                    filename=str(match["filename"]),
                    citation_unit=str(match.get("citation_unit") or "page"),
                    unit_number=unit_number,
                    page_number=match.get("page_number"),
                ),
                text=str(match["text"]),
                topic=topic,
            )
        topic_source_ids = {
            topic: tuple(key_to_source[key] for key in keys)
            for topic, keys in topic_keys.items()
        }
        if any(not source_ids for source_ids in topic_source_ids.values()):
            raise ExamEvidenceUnavailable(
                "A requested topic had no suitable course lecture evidence."
            )
        return ExamEvidenceBundle(
            units=units,
            topic_source_ids=topic_source_ids,
            retrieval_calls=len(request.topics),
            retrieved_results=len(collected),
            latency_ms=(perf_counter() - started) * 1000,
        )


def _safe_match(match: Any, *, course: str) -> bool:
    if not isinstance(match, dict):
        return False
    filename = str(match.get("filename") or "").strip()
    lowered = filename.casefold()
    unit_number = match.get("unit_number", match.get("page_number"))
    return bool(
        match.get("course") == course
        and str(match.get("document_id") or "").strip()
        and filename
        and str(match.get("text") or "").strip()
        and unit_number is not None
        and _NON_LECTURE_FILENAME.search(lowered) is None
    )


# Backward-compatible name used by the frozen Signals evaluation runners.
ProductionSignalsEvidenceLoader = ProductionCourseEvidenceLoader
