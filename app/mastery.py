"""Deterministic, auditable concept mastery evidence stored in SQLite."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any, Literal, Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field, field_validator


STUDENT_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
MASTERY_PRIOR_ALPHA = 1.0
MASTERY_PRIOR_BETA = 1.0
MASTERY_MINIMUM_OBSERVATIONS = 2
MASTERY_WEAK_THRESHOLD = 0.45
MASTERY_MASTERED_THRESHOLD = 0.75
MASTERY_MAXIMUM_SCORE = 10

MasteryStatus = Literal[
    "INSUFFICIENT_EVIDENCE",
    "WEAK",
    "DEVELOPING",
    "MASTERED",
]


class MasteryPersistenceError(RuntimeError):
    """Raised when a complete mastery event cannot be stored atomically."""


def validate_student_id(value: str) -> str:
    """Return a safe stable identifier without conflating it with other IDs."""

    cleaned = str(value).strip()
    if not STUDENT_ID_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "Student ID must be 1-64 letters, numbers, dots, underscores, or hyphens."
        )
    return cleaned


def _clean_concept(value: str) -> str:
    cleaned = " ".join(str(value).split())
    if not cleaned or len(cleaned) > 200:
        raise ValueError("Mastery concepts must contain 1-200 characters.")
    return cleaned


def _clean_list(values: list[str], *, maximum: int) -> list[str]:
    return list(
        dict.fromkeys(
            cleaned
            for item in values[:maximum]
            if (cleaned := " ".join(str(item).split()))
        )
    )


def utc_now_iso() -> str:
    """Return one sortable UTC timestamp for an immutable assessment event."""

    return datetime.now(timezone.utc).isoformat()


class MasteryCitation(BaseModel):
    """Safe citation identity retained with an assessment event."""

    model_config = ConfigDict(extra="forbid")

    source_id: str
    course: str
    document_id: str
    filename: str
    citation_unit: str
    unit_number: int | str
    page_number: int | None = None


class MasteryEvidenceEvent(BaseModel):
    """Immutable structured evidence emitted by one confirmed graded answer."""

    model_config = ConfigDict(extra="forbid")

    student_id: str
    exam_id: str = Field(min_length=1, max_length=128)
    question_number: int = Field(ge=1, le=100)
    course: str = Field(min_length=1, max_length=200)
    concept: str = Field(min_length=1, max_length=200)
    score: int = Field(ge=0, le=MASTERY_MAXIMUM_SCORE)
    maximum_score: int = Field(default=MASTERY_MAXIMUM_SCORE, ge=1, le=100)
    factual_accuracy: int = Field(ge=0, le=4)
    completeness: int = Field(ge=0, le=3)
    conceptual_understanding: int = Field(ge=0, le=3)
    demonstrated_concepts: list[str] = Field(default_factory=list, max_length=20)
    weak_concepts: list[str] = Field(default_factory=list, max_length=20)
    misconceptions: list[str] = Field(default_factory=list, max_length=20)
    adaptive_follow_up: bool = False
    adaptive_target_concepts: list[str] = Field(default_factory=list, max_length=20)
    recovery_outcome: bool | None = None
    recovered_concepts: list[str] = Field(default_factory=list, max_length=20)
    citations: list[MasteryCitation] = Field(default_factory=list, max_length=10)
    assessed_at: str

    @field_validator("student_id")
    @classmethod
    def student_id_is_safe(cls, value: str) -> str:
        return validate_student_id(value)

    @field_validator("concept")
    @classmethod
    def concept_is_clean(cls, value: str) -> str:
        return _clean_concept(value)

    @field_validator(
        "demonstrated_concepts",
        "weak_concepts",
        "misconceptions",
        "adaptive_target_concepts",
        "recovered_concepts",
    )
    @classmethod
    def lists_are_clean(cls, value: list[str]) -> list[str]:
        return _clean_list(value, maximum=20)


class ConceptMastery(BaseModel):
    """Explainable summary calculated from immutable mastery events."""

    model_config = ConfigDict(extra="forbid")

    concept: str
    mastery_estimate: float
    status: MasteryStatus
    observation_count: int
    last_assessed_at: str
    recovered: bool
    misconception_count: int


class StudentMastery(BaseModel):
    """Safe read model intended for APIs and future adaptation agents."""

    model_config = ConfigDict(extra="forbid")

    student_id: str
    concepts: list[ConceptMastery]


@runtime_checkable
class MasteryRepository(Protocol):
    """Storage boundary consumed by Oral Exam and the mastery API."""

    def record_event(self, event: MasteryEvidenceEvent) -> bool:
        """Persist one immutable event, returning false for an identical retry."""

    def list_events(self, student_id: str) -> list[MasteryEvidenceEvent]:
        """Return one student's source events in assessment order."""

    def get_student_mastery(self, student_id: str) -> StudentMastery:
        """Return the deterministic projection over stored events."""


def mastery_event_identity(event: MasteryEvidenceEvent) -> str:
    raw = f"{event.student_id}\0{event.exam_id}\0{event.question_number}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def mastery_event_fingerprint(event: MasteryEvidenceEvent) -> str:
    payload = event.model_dump(mode="json", exclude={"assessed_at"})
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def project_student_mastery(
    student_id: str,
    events: list[MasteryEvidenceEvent],
) -> StudentMastery:
    """Apply the frozen Beta-style evidence calculation to source events."""

    safe_student_id = validate_student_id(student_id)
    accumulators: dict[str, dict[str, Any]] = {}
    for event in events:
        affected = _clean_list(
            [
                event.concept,
                *event.demonstrated_concepts,
                *event.weak_concepts,
                *event.adaptive_target_concepts,
            ],
            maximum=60,
        )
        evidence_value = event.score / event.maximum_score
        target_keys = {
            concept.casefold() for concept in event.adaptive_target_concepts
        }
        for concept in affected:
            key = concept.casefold()
            item = accumulators.setdefault(
                key,
                {
                    "concept": concept,
                    "success": 0.0,
                    "failure": 0.0,
                    "observations": 0,
                    "last_assessed_at": event.assessed_at,
                    "misconceptions": 0,
                    "recovered": False,
                },
            )
            item["success"] += evidence_value
            item["failure"] += 1.0 - evidence_value
            item["observations"] += 1
            item["last_assessed_at"] = event.assessed_at
            item["misconceptions"] += len(event.misconceptions)
            if key in target_keys and event.recovery_outcome is not None:
                item["recovered"] = event.recovery_outcome

    concepts: list[ConceptMastery] = []
    for key in sorted(accumulators):
        item = accumulators[key]
        alpha = MASTERY_PRIOR_ALPHA + item["success"]
        beta = MASTERY_PRIOR_BETA + item["failure"]
        estimate = alpha / (alpha + beta)
        observations = int(item["observations"])
        if observations < MASTERY_MINIMUM_OBSERVATIONS:
            mastery_status: MasteryStatus = "INSUFFICIENT_EVIDENCE"
        elif estimate < MASTERY_WEAK_THRESHOLD:
            mastery_status = "WEAK"
        elif estimate < MASTERY_MASTERED_THRESHOLD:
            mastery_status = "DEVELOPING"
        else:
            mastery_status = "MASTERED"
        concepts.append(
            ConceptMastery(
                concept=item["concept"],
                mastery_estimate=round(estimate, 4),
                status=mastery_status,
                observation_count=observations,
                last_assessed_at=item["last_assessed_at"],
                recovered=bool(item["recovered"]),
                misconception_count=int(item["misconceptions"]),
            )
        )
    return StudentMastery(student_id=safe_student_id, concepts=concepts)


class MasteryStore:
    """Small SQLite event store with deterministic mastery projections."""

    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = RLock()
        self._connection = sqlite3.connect(
            self.path,
            check_same_thread=False,
        )
        self._connection.row_factory = sqlite3.Row
        self._initialize_schema()

    def _initialize_schema(self) -> None:
        with self._lock, self._connection:
            self._connection.execute("PRAGMA foreign_keys = ON")
            self._connection.execute(
                """
                CREATE TABLE IF NOT EXISTS mastery_events (
                    event_id TEXT PRIMARY KEY,
                    event_fingerprint TEXT NOT NULL,
                    student_id TEXT NOT NULL,
                    exam_id TEXT NOT NULL,
                    question_number INTEGER NOT NULL,
                    course TEXT NOT NULL,
                    concept TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    maximum_score INTEGER NOT NULL,
                    factual_accuracy INTEGER NOT NULL,
                    completeness INTEGER NOT NULL,
                    conceptual_understanding INTEGER NOT NULL,
                    demonstrated_concepts_json TEXT NOT NULL,
                    weak_concepts_json TEXT NOT NULL,
                    misconceptions_json TEXT NOT NULL,
                    adaptive_follow_up INTEGER NOT NULL,
                    adaptive_target_concepts_json TEXT NOT NULL,
                    recovery_outcome INTEGER,
                    recovered_concepts_json TEXT NOT NULL,
                    citations_json TEXT NOT NULL,
                    assessed_at TEXT NOT NULL,
                    UNIQUE(student_id, exam_id, question_number)
                )
                """
            )
            self._connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_mastery_events_student_time
                ON mastery_events(student_id, assessed_at, event_id)
                """
            )

    def record_event(self, event: MasteryEvidenceEvent) -> bool:
        """Atomically insert one event; identical retries are no-ops."""

        validated = MasteryEvidenceEvent.model_validate(event)
        event_id = mastery_event_identity(validated)
        fingerprint = mastery_event_fingerprint(validated)
        with self._lock:
            try:
                with self._connection:
                    existing = self._connection.execute(
                        "SELECT event_fingerprint FROM mastery_events WHERE event_id = ?",
                        (event_id,),
                    ).fetchone()
                    if existing is not None:
                        if existing["event_fingerprint"] == fingerprint:
                            return False
                        raise MasteryPersistenceError(
                            "A different mastery event already uses this assessment identity."
                        )
                    self._connection.execute(
                        """
                        INSERT INTO mastery_events (
                            event_id, event_fingerprint, student_id, exam_id,
                            question_number, course, concept, score, maximum_score,
                            factual_accuracy, completeness, conceptual_understanding,
                            demonstrated_concepts_json, weak_concepts_json,
                            misconceptions_json, adaptive_follow_up,
                            adaptive_target_concepts_json, recovery_outcome,
                            recovered_concepts_json, citations_json, assessed_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            event_id,
                            fingerprint,
                            validated.student_id,
                            validated.exam_id,
                            validated.question_number,
                            validated.course,
                            validated.concept,
                            validated.score,
                            validated.maximum_score,
                            validated.factual_accuracy,
                            validated.completeness,
                            validated.conceptual_understanding,
                            _json(validated.demonstrated_concepts),
                            _json(validated.weak_concepts),
                            _json(validated.misconceptions),
                            int(validated.adaptive_follow_up),
                            _json(validated.adaptive_target_concepts),
                            (
                                None
                                if validated.recovery_outcome is None
                                else int(validated.recovery_outcome)
                            ),
                            _json(validated.recovered_concepts),
                            _json(
                                [
                                    citation.model_dump(mode="json")
                                    for citation in validated.citations
                                ]
                            ),
                            validated.assessed_at,
                        ),
                    )
                    return True
            except MasteryPersistenceError:
                raise
            except sqlite3.Error:
                raise MasteryPersistenceError(
                    "Mastery evidence could not be stored safely."
                ) from None

    def list_events(self, student_id: str) -> list[MasteryEvidenceEvent]:
        """Return immutable source events for deterministic audit and projection."""

        safe_student_id = validate_student_id(student_id)
        with self._lock:
            try:
                rows = self._connection.execute(
                    """
                    SELECT * FROM mastery_events
                    WHERE student_id = ?
                    ORDER BY assessed_at, event_id
                    """,
                    (safe_student_id,),
                ).fetchall()
            except sqlite3.Error:
                raise MasteryPersistenceError(
                    "Mastery evidence could not be read safely."
                ) from None
        return [self._event_from_row(row) for row in rows]

    @staticmethod
    def _event_from_row(row: sqlite3.Row) -> MasteryEvidenceEvent:
        recovery = row["recovery_outcome"]
        return MasteryEvidenceEvent(
            student_id=row["student_id"],
            exam_id=row["exam_id"],
            question_number=row["question_number"],
            course=row["course"],
            concept=row["concept"],
            score=row["score"],
            maximum_score=row["maximum_score"],
            factual_accuracy=row["factual_accuracy"],
            completeness=row["completeness"],
            conceptual_understanding=row["conceptual_understanding"],
            demonstrated_concepts=json.loads(row["demonstrated_concepts_json"]),
            weak_concepts=json.loads(row["weak_concepts_json"]),
            misconceptions=json.loads(row["misconceptions_json"]),
            adaptive_follow_up=bool(row["adaptive_follow_up"]),
            adaptive_target_concepts=json.loads(
                row["adaptive_target_concepts_json"]
            ),
            recovery_outcome=(None if recovery is None else bool(recovery)),
            recovered_concepts=json.loads(row["recovered_concepts_json"]),
            citations=[
                MasteryCitation.model_validate(value)
                for value in json.loads(row["citations_json"])
            ],
            assessed_at=row["assessed_at"],
        )

    def get_student_mastery(self, student_id: str) -> StudentMastery:
        """Project conservative Beta-style evidence scores from raw events."""

        safe_student_id = validate_student_id(student_id)
        return project_student_mastery(
            safe_student_id,
            self.list_events(safe_student_id),
        )

    def close(self) -> None:
        """Close the local SQLite connection."""

        with self._lock:
            self._connection.close()
