"""Deterministic tests for CoursePilot's MongoDB persistence boundaries."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

import pytest
from pymongo.errors import DuplicateKeyError

from app.core.config import Settings
from app.mastery import MasteryEvidenceEvent, MasteryPersistenceError, MasteryStore
from app.mongodb_persistence import (
    MongoChatThreadRepository,
    MongoMasteryRepository,
    PersistenceConfigurationError,
    PersistenceUnavailableError,
    create_mongodb_runtime,
)


class FakeCursor(list[dict[str, Any]]):
    def sort(self, specification: list[tuple[str, int]]) -> "FakeCursor":
        for key, direction in reversed(specification):
            super().sort(
                key=lambda item: item.get(key),
                reverse=direction < 0,
            )
        return self


class FakeCollection:
    def __init__(self) -> None:
        self.documents: list[dict[str, Any]] = []
        self.indexes: list[tuple[Any, bool]] = []

    def create_index(self, keys: Any, unique: bool = False) -> str:
        self.indexes.append((keys, unique))
        return f"index-{len(self.indexes)}"

    @staticmethod
    def _matches(document: dict[str, Any], query: dict[str, Any]) -> bool:
        return all(document.get(key) == value for key, value in query.items())

    @staticmethod
    def _project(
        document: dict[str, Any],
        projection: dict[str, int] | None,
    ) -> dict[str, Any]:
        if not projection:
            return deepcopy(document)
        included = {key for key, value in projection.items() if value and key != "_id"}
        if included:
            result = {key: deepcopy(document[key]) for key in included if key in document}
            if projection.get("_id", 1) and "_id" in document:
                result["_id"] = document["_id"]
            return result
        return {
            key: deepcopy(value)
            for key, value in document.items()
            if projection.get(key, 1)
        }

    def insert_one(self, document: dict[str, Any]) -> object:
        identity = (
            document.get("student_id"),
            document.get("exam_id"),
            document.get("question_number"),
        )
        if any(
            existing.get("_id") == document.get("_id")
            or (
                existing.get("student_id"),
                existing.get("exam_id"),
                existing.get("question_number"),
            )
            == identity
            for existing in self.documents
        ):
            raise DuplicateKeyError("duplicate")
        self.documents.append(deepcopy(document))
        return object()

    def find_one(
        self,
        query: dict[str, Any],
        projection: dict[str, int] | None = None,
    ) -> dict[str, Any] | None:
        for document in self.documents:
            if self._matches(document, query):
                return self._project(document, projection)
        return None

    def find(
        self,
        query: dict[str, Any],
        projection: dict[str, int] | None = None,
    ) -> FakeCursor:
        return FakeCursor(
            self._project(document, projection)
            for document in self.documents
            if self._matches(document, query)
        )

    def find_one_and_update(
        self,
        query: dict[str, Any],
        update: dict[str, dict[str, Any]],
        *,
        upsert: bool,
        return_document: Any,
    ) -> dict[str, Any] | None:
        del return_document
        document = next(
            (
                item
                for item in self.documents
                if self._matches(item, query)
            ),
            None,
        )
        if document is None and upsert:
            document = {"_id": f"thread-{len(self.documents) + 1}"}
            document.update(deepcopy(update.get("$setOnInsert", {})))
            self.documents.append(document)
        if document is None:
            return None
        document.update(deepcopy(update.get("$set", {})))
        return deepcopy(document)


class FakeDatabase:
    def __init__(self) -> None:
        self.collections: dict[str, FakeCollection] = {}

    def __getitem__(self, name: str) -> FakeCollection:
        return self.collections.setdefault(name, FakeCollection())


class FakeAdmin:
    def __init__(self) -> None:
        self.pings = 0

    def command(self, name: str) -> dict[str, int]:
        assert name == "ping"
        self.pings += 1
        return {"ok": 1}


class FakeMongoClient:
    def __init__(self) -> None:
        self.admin = FakeAdmin()
        self.databases: dict[str, FakeDatabase] = {}
        self.closed = False

    def __getitem__(self, name: str) -> FakeDatabase:
        return self.databases.setdefault(name, FakeDatabase())

    def close(self) -> None:
        self.closed = True


class FakeMongoSaver:
    def __init__(self, client: FakeMongoClient, *, db_name: str) -> None:
        self.client = client
        self.db_name = db_name

    def close(self) -> None:
        self.client.close()


def _event(
    *,
    student_id: str,
    exam_id: str,
    question_number: int,
    score: int,
    adaptive: bool = False,
    recovered: bool | None = None,
) -> MasteryEvidenceEvent:
    concept = "pooling spatial dimensions"
    strong = score >= 8
    return MasteryEvidenceEvent(
        student_id=student_id,
        exam_id=exam_id,
        question_number=question_number,
        course="Deep Learning",
        concept=concept,
        score=score,
        maximum_score=10,
        factual_accuracy=4 if strong else 0,
        completeness=3 if strong else 0,
        conceptual_understanding=3 if strong else 0,
        demonstrated_concepts=[concept] if strong else [],
        weak_concepts=[] if strong else [concept],
        misconceptions=[] if strong else ["Pooling increases dimensions."],
        adaptive_follow_up=adaptive,
        adaptive_target_concepts=[concept] if adaptive else [],
        recovery_outcome=recovered,
        recovered_concepts=[concept] if recovered else [],
        assessed_at=datetime(
            2026,
            8,
            8,
            10,
            question_number,
            tzinfo=timezone.utc,
        ).isoformat(),
    )


def test_official_mongodb_saver_is_the_production_integration() -> None:
    from langgraph.checkpoint.mongodb import MongoDBSaver

    assert MongoDBSaver.__module__ == "langgraph.checkpoint.mongodb.saver"


def test_runtime_uses_one_client_and_expected_collections(monkeypatch: Any) -> None:
    client = FakeMongoClient()
    monkeypatch.setattr(
        "app.mongodb_persistence.MongoClient",
        lambda *args, **kwargs: client,
    )
    monkeypatch.setattr(
        "app.mongodb_persistence.MongoDBSaver",
        FakeMongoSaver,
    )
    settings = Settings(
        mongodb_uri="mongodb://configured-but-not-contacted",
        mongodb_database="coursepilot",
    )

    runtime = create_mongodb_runtime(settings)

    assert runtime.checkpointer.client is client
    assert runtime.checkpointer.db_name == "coursepilot"
    assert client.admin.pings == 1
    assert set(client.databases["coursepilot"].collections) == {
        "chat_threads",
        "mastery_events",
        "booking_workflows",
        "exam_artifacts",
    }
    runtime.close()
    assert client.closed is True


def test_missing_mongodb_uri_fails_without_exposing_credentials() -> None:
    settings = Settings(mongodb_uri=None)

    with pytest.raises(PersistenceConfigurationError) as raised:
        create_mongodb_runtime(settings)

    assert "MONGODB_URI" in str(raised.value)
    assert "mongodb+srv" not in str(raised.value)

    secret_settings = Settings(
        mongodb_uri="mongodb+srv://private-user:private-password@example.invalid"
    )
    assert "private-user" not in repr(secret_settings)
    assert "private-password" not in repr(secret_settings)


def test_chat_metadata_is_persistent_ordered_and_keeps_first_title() -> None:
    collection = FakeCollection()
    first_repository = MongoChatThreadRepository(collection)  # type: ignore[arg-type]
    first = first_repository.upsert(thread_id="thread-a", title="First question")
    second = first_repository.upsert(thread_id="thread-b", title="Second question")
    updated = first_repository.upsert(thread_id="thread-a", title="Replacement")

    reconstructed = MongoChatThreadRepository(collection)  # type: ignore[arg-type]
    listed = reconstructed.list_threads()

    assert first.title == updated.title == "First question"
    assert second.thread_id == "thread-b"
    assert [item.thread_id for item in listed] == ["thread-a", "thread-b"]


def test_chat_metadata_persists_one_immutable_active_course() -> None:
    collection = FakeCollection()
    repository = MongoChatThreadRepository(collection)  # type: ignore[arg-type]

    created = repository.upsert(
        thread_id="thread-course",
        title="Signals and Systems chat",
        active_course="Signals and Systems",
    )
    refreshed = repository.upsert(
        thread_id="thread-course",
        title="Replacement",
        active_course="Signals and Systems",
    )

    assert created.active_course == refreshed.active_course == "Signals and Systems"
    assert repository.get("thread-course") == refreshed
    with pytest.raises(PersistenceUnavailableError):
        repository.upsert(
            thread_id="thread-course",
            title="Deep Learning chat",
            active_course="Deep Learning",
        )


def test_mongo_mastery_matches_sqlite_and_preserves_idempotency() -> None:
    collection = FakeCollection()
    mongo = MongoMasteryRepository(collection)  # type: ignore[arg-type]
    sqlite = MasteryStore(":memory:")
    events = [
        _event(
            student_id="alice",
            exam_id="exam-1",
            question_number=1,
            score=0,
        ),
        _event(
            student_id="alice",
            exam_id="exam-1",
            question_number=2,
            score=10,
            adaptive=True,
            recovered=True,
        ),
        _event(
            student_id="bob",
            exam_id="exam-2",
            question_number=1,
            score=0,
        ),
    ]
    for event in events:
        assert mongo.record_event(event) is True
        assert sqlite.record_event(event) is True

    assert mongo.record_event(events[0]) is False
    reconstructed = MongoMasteryRepository(collection)  # type: ignore[arg-type]
    assert reconstructed.get_student_mastery("alice").model_dump() == (
        sqlite.get_student_mastery("alice").model_dump()
    )
    assert len(reconstructed.list_events("alice")) == 2
    assert len(reconstructed.list_events("bob")) == 1
    assert reconstructed.get_student_mastery("alice").concepts[0].recovered is True

    conflict = events[0].model_copy(update={"score": 5})
    with pytest.raises(MasteryPersistenceError):
        reconstructed.record_event(conflict)
