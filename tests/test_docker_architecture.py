"""Deterministic safety tests for the CoursePilot Compose deployment."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml
from pydantic import SecretStr
from qdrant_client import models

import app.qdrant_connection as connection_module
from app.agents.retrieval_specialist import build_coursepilot_mcp_connection
from app.core.config import Settings
from app.qdrant_bootstrap import (
    BootstrapExpectations,
    QdrantBootstrapConflictError,
    bootstrap_collection,
)
from app.qdrant_connection import create_qdrant_client, qdrant_connection


def test_qdrant_client_selects_embedded_path_or_server_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    class FakeQdrantClient:
        def __init__(self, **kwargs: Any):
            calls.append(kwargs)

    monkeypatch.setattr(connection_module, "QdrantClient", FakeQdrantClient)

    embedded = create_qdrant_client(path="candidate/local")
    server = create_qdrant_client(
        path="unused",
        url="http://vector-db:6333/",
        timeout_seconds=12,
    )

    assert isinstance(embedded, FakeQdrantClient)
    assert isinstance(server, FakeQdrantClient)
    assert calls == [
        {"path": "candidate/local"},
        {"url": "http://vector-db:6333", "timeout": 12},
    ]
    assert qdrant_connection(path="candidate/local").mode == "embedded"
    assert qdrant_connection(
        path="unused", url="http://vector-db:6333"
    ).mode == "server"


@pytest.mark.parametrize(
    "url",
    [
        "file:///private/qdrant",
        "http://user:password@vector-db:6333",
        "http://vector-db:6333/collections",
        "http://vector-db:6333?api_key=secret",
    ],
)
def test_qdrant_server_url_rejects_unsafe_locations(url: str) -> None:
    with pytest.raises(ValueError):
        qdrant_connection(path="unused", url=url)


def test_docker_mcp_transport_uses_server_token_without_secret_repr() -> None:
    settings = Settings(
        mcp_transport="streamable_http",
        mcp_http_url="http://mcp-server:8002/mcp",
        mcp_bearer_token=SecretStr("private-local-token"),
        mcp_http_bearer_token=None,
    )

    connection = build_coursepilot_mcp_connection(settings)

    assert connection["transport"] == "streamable_http"
    assert connection["url"] == "http://mcp-server:8002/mcp"
    assert connection["headers"]["Authorization"].startswith("Bearer ")
    assert "private-local-token" not in repr(settings)


class FakeCollectionClient:
    def __init__(
        self,
        *,
        points: list[SimpleNamespace] | None = None,
        exists: bool = True,
        vector_size: int = 3,
        distance: models.Distance = models.Distance.COSINE,
    ) -> None:
        self.exists = exists
        self.points = {point.id: point for point in points or []}
        self.vector_size = vector_size
        self.distance = distance
        self.create_calls = 0
        self.upsert_calls = 0

    def collection_exists(self, _: str) -> bool:
        return self.exists

    def get_collection(self, _: str) -> SimpleNamespace:
        return SimpleNamespace(
            config=SimpleNamespace(
                params=SimpleNamespace(
                    vectors=models.VectorParams(
                        size=self.vector_size,
                        distance=self.distance,
                    )
                )
            )
        )

    def count(self, *, collection_name: str, exact: bool) -> SimpleNamespace:
        del collection_name, exact
        return SimpleNamespace(count=len(self.points))

    def scroll(
        self,
        *,
        collection_name: str,
        limit: int,
        offset: int | None,
        with_payload: bool,
        with_vectors: bool,
    ) -> tuple[list[SimpleNamespace], int | None]:
        del collection_name, with_payload, with_vectors
        ordered = list(self.points.values())
        start = int(offset or 0)
        end = min(start + limit, len(ordered))
        return ordered[start:end], end if end < len(ordered) else None

    def create_collection(self, *, collection_name: str, vectors_config: Any):
        del collection_name
        self.create_calls += 1
        self.exists = True
        self.vector_size = int(vectors_config.size)
        self.distance = vectors_config.distance

    def upsert(self, *, collection_name: str, points: list[Any], wait: bool):
        del collection_name, wait
        self.upsert_calls += 1
        for point in points:
            self.points[point.id] = SimpleNamespace(
                id=point.id,
                vector=point.vector,
                payload=point.payload,
            )


def _points() -> list[SimpleNamespace]:
    return [
        SimpleNamespace(
            id="point-1",
            vector=[1.0, 0.0, 0.0],
            payload={"document_id": "doc-1"},
        ),
        SimpleNamespace(
            id="point-2",
            vector=[0.0, 1.0, 0.0],
            payload={"document_id": "doc-2"},
        ),
    ]


def _expectations() -> BootstrapExpectations:
    return BootstrapExpectations(
        collection="coursepilot_corpus_v2_nomic",
        point_count=2,
        document_count=2,
        vector_size=3,
        distance="Cosine",
        batch_size=1,
    )


def test_qdrant_bootstrap_is_idempotent_and_skips_exact_collection(
    tmp_path: Path,
) -> None:
    source = FakeCollectionClient(points=_points())
    target = FakeCollectionClient(exists=False)
    artifact = tmp_path / "bootstrap.json"

    first = bootstrap_collection(
        source_client=source,
        target_client=target,
        expectations=_expectations(),
        artifact_path=artifact,
        source_fingerprint="frozen-source-sha",
        source_file_count=3,
    )
    upserts_after_first = target.upsert_calls
    second = bootstrap_collection(
        source_client=source,
        target_client=target,
        expectations=_expectations(),
        artifact_path=artifact,
        source_fingerprint="frozen-source-sha",
        source_file_count=3,
    )

    assert first["status"] == "copied_and_verified"
    assert second["status"] == "verified_existing"
    assert target.create_calls == 1
    assert target.upsert_calls == upserts_after_first
    assert second["copied_points_this_run"] == 0
    assert second["source_mutated"] is False


def test_qdrant_bootstrap_refuses_conflicting_existing_collection(
    tmp_path: Path,
) -> None:
    source = FakeCollectionClient(points=_points())
    target = FakeCollectionClient(points=_points()[:1])

    with pytest.raises(QdrantBootstrapConflictError):
        bootstrap_collection(
            source_client=source,
            target_client=target,
            expectations=_expectations(),
            artifact_path=tmp_path / "bootstrap.json",
            source_fingerprint="frozen-source-sha",
            source_file_count=3,
        )

    assert target.create_calls == 0
    assert target.upsert_calls == 0
    assert len(target.points) == 1


def test_compose_declares_isolated_healthy_service_boundaries() -> None:
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    mandatory = {
        "agent-system-a",
        "agent-system-b",
        "mcp-server",
        "vector-db",
        "chatbot-ui",
    }

    assert mandatory.issubset(services)
    assert {"embedding-runtime", "embedding-model-init", "qdrant-bootstrap"}.issubset(
        services
    )
    for name in mandatory:
        service = services[name]
        assert service.get("build", {}).get("dockerfile")
        assert service.get("healthcheck")
        assert service.get("restart") == "on-failure:3"
        assert "coursepilot-internal" in service.get("networks", [])

    assert services["chatbot-ui"]["environment"]["COURSEPILOT_API_URL"] == (
        "http://agent-system-a:8000"
    )
    assert services["agent-system-a"]["environment"]["TUTOR_CONNECT_BASE_URL"] == (
        "http://agent-system-b:8010"
    )


def test_agent_container_mounts_visual_assets_read_only_and_cache_writable() -> None:
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    service = services["agent-system-a"]
    environment = service["environment"]
    assert environment["MULTIMODAL_ACADEMIC_ENABLED"] == "true"
    assert environment["MULTIMODAL_ASSET_ROOT"] == "/visual-assets"
    assert environment["MULTIMODAL_RUNTIME_CACHE_DIR"] == "/runtime-multimodal"
    volumes = service["volumes"]
    bindings = {
        item["target"]: item
        for item in volumes
        if isinstance(item, dict) and item.get("target")
    }
    assert bindings["/visual-assets/data/source_documents"]["read_only"] is True
    assert bindings["/visual-assets/data/normalized_documents"]["read_only"] is True
    assert bindings["/visual-metadata/coursepilot_corpus_v2_manifest.json"][
        "read_only"
    ] is True
    assert "coursepilot-multimodal-cache:/runtime-multimodal" in volumes
    dockerfile = Path("docker/agent-system-a/Dockerfile").read_text(encoding="utf-8")
    assert "libreoffice-impress" in dockerfile
    assert services["agent-system-a"]["environment"]["MCP_HTTP_URL"] == (
        "http://mcp-server:8002/mcp"
    )
    assert services["agent-system-a"]["environment"]["MCP_HTTP_BEARER_TOKEN"] == (
        "${MCP_BEARER_TOKEN:-}"
    )
    assert services["mcp-server"]["environment"]["QDRANT_URL"] == (
        "http://vector-db:6333"
    )
    assert services["mcp-server"]["environment"]["MCP_BEARER_TOKEN"] == (
        "${MCP_BEARER_TOKEN:-}"
    )
    assert services["mcp-server"]["environment"]["OLLAMA_BASE_URL"] == (
        "http://embedding-runtime:11434"
    )
    assert services["qdrant-bootstrap"]["volumes"][0]["read_only"] is True
    assert services["agent-system-a"]["environment"]["CORPUS_VERSION"] == "v2"
    assert services["agent-system-a"]["environment"]["CORPUS_DOCUMENT_COUNT"] == "141"

    serialized = Path("docker-compose.yml").read_text(encoding="utf-8")
    for forbidden in ("mongodb+srv://", "Bearer ", "GEMINI_API_KEY="):
        assert forbidden not in serialized


def test_each_mandatory_service_has_explicit_dependency_file() -> None:
    expected = {
        "agent-system-a": Path("docker/agent-system-a/requirements.txt"),
        "agent-system-b": Path("services/tutor_connect/requirements.txt"),
        "mcp-server": Path("docker/mcp-server/requirements.txt"),
        "vector-db": Path("docker/vector-db/requirements.txt"),
        "chatbot-ui": Path("docker/chatbot-ui/requirements.txt"),
    }
    assert all(path.is_file() and path.stat().st_size > 0 for path in expected.values())


def test_container_requirements_cover_eager_runtime_imports() -> None:
    system_a = Path("docker/agent-system-a/requirements.txt").read_text(
        encoding="utf-8"
    )
    mcp = Path("docker/mcp-server/requirements.txt").read_text(encoding="utf-8")
    vector = Path("docker/vector-db/requirements.txt").read_text(encoding="utf-8")

    for dependency in ("openai==", "matplotlib==", "langfuse==", "sympy=="):
        assert dependency in system_a
    for dependency in (
        "google-genai==",
        "pymupdf==",
        "python-docx==",
        "python-pptx==",
    ):
        assert dependency in mcp
    agent_dockerfile = Path("docker/agent-system-a/Dockerfile").read_text(
        encoding="utf-8"
    )
    assert "COPY configs /app/configs" in agent_dockerfile
    ui = Path("docker/chatbot-ui/requirements.txt").read_text(encoding="utf-8")
    assert "mcp==1.29.0" in ui
    assert "langgraph==1.2.10" in ui
    assert "no Python dependencies" in vector
    assert "qdrant/qdrant:v1.18.0" in vector
