"""MongoDB persistence boundaries for chat discovery and student mastery."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Protocol, runtime_checkable

from langgraph.checkpoint.mongodb import MongoDBSaver
from pydantic import BaseModel, ConfigDict
from pymongo import ASCENDING, DESCENDING, MongoClient, ReturnDocument
from pymongo.collection import Collection
from pymongo.errors import DuplicateKeyError, PyMongoError

from app.core.config import Settings
from app.exam_repository import (
    ExamRepositoryUnavailable,
    MongoExamArtifactRepository,
)
from app.mastery import (
    MasteryEvidenceEvent,
    MasteryPersistenceError,
    StudentMastery,
    mastery_event_fingerprint,
    mastery_event_identity,
    project_student_mastery,
    validate_student_id,
)
from app.scheduling import (
    BookingRepository,
    MongoBookingRepository,
    SchedulingUnavailable,
)


class PersistenceConfigurationError(RuntimeError):
    """Raised when production persistence is not safely configured."""


class PersistenceUnavailableError(RuntimeError):
    """Raised when MongoDB cannot complete an application-state operation."""


class ChatThread(BaseModel):
    """Safe discoverable metadata; messages remain in LangGraph checkpoints."""

    model_config = ConfigDict(extra="forbid")

    thread_id: str
    title: str
    active_course: str | None = None
    created_at: str
    updated_at: str


@runtime_checkable
class ChatThreadRepository(Protocol):
    """Minimal storage contract for discoverable conversation metadata."""

    def upsert(
        self,
        *,
        thread_id: str,
        title: str,
        active_course: str | None = None,
    ) -> ChatThread:
        """Create metadata once and refresh its updated timestamp."""

    def list_threads(self) -> list[ChatThread]:
        """Return most recently updated conversations first."""

    def get(self, thread_id: str) -> ChatThread | None:
        """Return one safe metadata record without checkpoint contents."""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _iso(value: Any) -> str:
    if not isinstance(value, datetime):
        raise PersistenceUnavailableError("Stored chat metadata is invalid.")
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc).isoformat()


class InMemoryChatThreadRepository:
    """Deterministic injectable repository for graph and frontend tests."""

    def __init__(self) -> None:
        self._items: dict[str, ChatThread] = {}
        self._lock = RLock()

    def upsert(
        self,
        *,
        thread_id: str,
        title: str,
        active_course: str | None = None,
    ) -> ChatThread:
        now = _utc_now().isoformat()
        with self._lock:
            previous = self._items.get(thread_id)
            if (
                previous is not None
                and previous.active_course is not None
                and active_course is not None
                and previous.active_course != active_course
            ):
                raise PersistenceUnavailableError(
                    "A chat thread course cannot be changed."
                )
            item = ChatThread(
                thread_id=thread_id,
                title=previous.title if previous else title,
                active_course=(
                    previous.active_course if previous else active_course
                ),
                created_at=previous.created_at if previous else now,
                updated_at=now,
            )
            self._items[thread_id] = item
            return item.model_copy(deep=True)

    def list_threads(self) -> list[ChatThread]:
        with self._lock:
            return [
                item.model_copy(deep=True)
                for item in sorted(
                    self._items.values(),
                    key=lambda value: value.updated_at,
                    reverse=True,
                )
            ]

    def get(self, thread_id: str) -> ChatThread | None:
        with self._lock:
            item = self._items.get(thread_id)
            return item.model_copy(deep=True) if item is not None else None


class MongoChatThreadRepository:
    """MongoDB-backed chat discovery metadata without duplicate messages."""

    def __init__(self, collection: Collection[dict[str, Any]]) -> None:
        self._collection = collection
        try:
            self._collection.create_index("thread_id", unique=True)
            self._collection.create_index([("updated_at", DESCENDING)])
        except PyMongoError:
            raise PersistenceUnavailableError(
                "Chat metadata storage could not be initialized."
            ) from None

    @staticmethod
    def _from_document(document: dict[str, Any]) -> ChatThread:
        return ChatThread(
            thread_id=str(document.get("thread_id") or ""),
            title=str(document.get("title") or ""),
            active_course=(
                str(document["active_course"])
                if isinstance(document.get("active_course"), str)
                and str(document["active_course"]).strip()
                else None
            ),
            created_at=_iso(document.get("created_at")),
            updated_at=_iso(document.get("updated_at")),
        )

    def upsert(
        self,
        *,
        thread_id: str,
        title: str,
        active_course: str | None = None,
    ) -> ChatThread:
        now = _utc_now()
        existing = self.get(thread_id)
        if (
            existing is not None
            and existing.active_course is not None
            and active_course is not None
            and existing.active_course != active_course
        ):
            raise PersistenceUnavailableError(
                "A chat thread course cannot be changed."
            )
        try:
            document = self._collection.find_one_and_update(
                {"thread_id": thread_id},
                {
                    "$setOnInsert": {
                        "thread_id": thread_id,
                        "title": title,
                        **(
                            {"active_course": active_course}
                            if active_course is not None
                            else {}
                        ),
                        "created_at": now,
                    },
                    "$set": {"updated_at": now},
                },
                upsert=True,
                return_document=ReturnDocument.AFTER,
            )
        except PyMongoError:
            raise PersistenceUnavailableError(
                "Chat metadata could not be stored."
            ) from None
        if not isinstance(document, dict):
            raise PersistenceUnavailableError("Chat metadata could not be stored.")
        return self._from_document(document)

    def list_threads(self) -> list[ChatThread]:
        try:
            documents = self._collection.find(
                {},
                {
                    "_id": 0,
                    "thread_id": 1,
                    "title": 1,
                    "active_course": 1,
                    "created_at": 1,
                    "updated_at": 1,
                },
            ).sort([("updated_at", DESCENDING), ("thread_id", ASCENDING)])
            return [self._from_document(document) for document in documents]
        except (PyMongoError, PersistenceUnavailableError):
            raise PersistenceUnavailableError(
                "Chat metadata could not be read."
            ) from None

    def get(self, thread_id: str) -> ChatThread | None:
        try:
            document = self._collection.find_one(
                {"thread_id": thread_id},
                {
                    "_id": 0,
                    "thread_id": 1,
                    "title": 1,
                    "active_course": 1,
                    "created_at": 1,
                    "updated_at": 1,
                },
            )
            return self._from_document(document) if isinstance(document, dict) else None
        except (PyMongoError, PersistenceUnavailableError):
            raise PersistenceUnavailableError(
                "Chat metadata could not be read."
            ) from None


class MongoMasteryRepository:
    """MongoDB source-event storage with the frozen mastery projection."""

    def __init__(self, collection: Collection[dict[str, Any]]) -> None:
        self._collection = collection
        try:
            self._collection.create_index(
                [
                    ("student_id", ASCENDING),
                    ("exam_id", ASCENDING),
                    ("question_number", ASCENDING),
                ],
                unique=True,
            )
            self._collection.create_index(
                [("student_id", ASCENDING), ("assessed_at", ASCENDING)]
            )
        except PyMongoError:
            raise MasteryPersistenceError(
                "Mastery evidence storage could not be initialized safely."
            ) from None

    def record_event(self, event: MasteryEvidenceEvent) -> bool:
        validated = MasteryEvidenceEvent.model_validate(event)
        event_id = mastery_event_identity(validated)
        fingerprint = mastery_event_fingerprint(validated)
        document = validated.model_dump(mode="json")
        document.update({"_id": event_id, "event_fingerprint": fingerprint})
        try:
            self._collection.insert_one(document)
            return True
        except DuplicateKeyError:
            try:
                existing = self._collection.find_one(
                    {
                        "student_id": validated.student_id,
                        "exam_id": validated.exam_id,
                        "question_number": validated.question_number,
                    },
                    {"event_fingerprint": 1},
                )
            except PyMongoError:
                raise MasteryPersistenceError(
                    "Mastery evidence could not be stored safely."
                ) from None
            if (
                isinstance(existing, dict)
                and existing.get("event_fingerprint") == fingerprint
            ):
                return False
            raise MasteryPersistenceError(
                "A different mastery event already uses this assessment identity."
            ) from None
        except PyMongoError:
            raise MasteryPersistenceError(
                "Mastery evidence could not be stored safely."
            ) from None

    def list_events(self, student_id: str) -> list[MasteryEvidenceEvent]:
        safe_student_id = validate_student_id(student_id)
        try:
            documents = self._collection.find(
                {"student_id": safe_student_id}
            ).sort([("assessed_at", ASCENDING), ("_id", ASCENDING)])
            return [
                MasteryEvidenceEvent.model_validate(
                    {
                        key: value
                        for key, value in document.items()
                        if key not in {"_id", "event_fingerprint"}
                    }
                )
                for document in documents
            ]
        except (PyMongoError, ValueError):
            raise MasteryPersistenceError(
                "Mastery evidence could not be read safely."
            ) from None

    def get_student_mastery(self, student_id: str) -> StudentMastery:
        safe_student_id = validate_student_id(student_id)
        return project_student_mastery(
            safe_student_id,
            self.list_events(safe_student_id),
        )


@dataclass
class MongoPersistenceRuntime:
    """One application-lifetime client shared by all MongoDB components."""

    client: MongoClient[dict[str, Any]]
    checkpointer: MongoDBSaver
    chat_threads: MongoChatThreadRepository
    mastery: MongoMasteryRepository
    exams: MongoExamArtifactRepository | None = None
    bookings: BookingRepository | None = None

    def close(self) -> None:
        """Close the saver and its owned MongoClient exactly once."""

        self.checkpointer.close()


def create_mongodb_runtime(settings: Settings) -> MongoPersistenceRuntime:
    """Create and validate the production MongoDB persistence lifecycle."""

    uri = settings.get_mongodb_uri()
    if not uri:
        raise PersistenceConfigurationError(
            "MongoDB persistence is required but MONGODB_URI is not configured."
        )
    client: MongoClient[dict[str, Any]] | None = None
    try:
        client = MongoClient(
            uri,
            serverSelectionTimeoutMS=5_000,
            appname="CoursePilot",
            tz_aware=True,
        )
        client.admin.command("ping")
        database = client[settings.mongodb_database]
        checkpointer = MongoDBSaver(
            client,
            db_name=settings.mongodb_database,
        )
        return MongoPersistenceRuntime(
            client=client,
            checkpointer=checkpointer,
            chat_threads=MongoChatThreadRepository(database["chat_threads"]),
            mastery=MongoMasteryRepository(database["mastery_events"]),
            exams=MongoExamArtifactRepository(database["exam_artifacts"]),
            bookings=MongoBookingRepository(database["booking_workflows"]),
        )
    except (
        PyMongoError,
        MasteryPersistenceError,
        PersistenceUnavailableError,
        SchedulingUnavailable,
        ExamRepositoryUnavailable,
    ):
        if client is not None:
            client.close()
        raise PersistenceUnavailableError(
            "CoursePilot could not initialize MongoDB persistence."
        ) from None
