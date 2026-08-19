"""Read-only CoursePilot pre-demo dependency readiness checks."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx
from pymongo import MongoClient

from app.core.config import Settings, get_settings


class ServiceNotRunning(RuntimeError):
    """A configured local process is not currently accepting connections."""


class ReadinessDefect(RuntimeError):
    """A reachable or configured dependency failed its safe contract."""


JsonFetcher = Callable[[str, float], dict[str, Any]]
TextFetcher = Callable[[str, float], str]
MongoProbe = Callable[[Settings, float], dict[str, Any]]
McpProbe = Callable[[], dict[str, Any]]


def _fetch_json(url: str, timeout_seconds: float) -> dict[str, Any]:
    try:
        response = httpx.get(
            url,
            timeout=timeout_seconds,
            follow_redirects=False,
            trust_env=False,
        )
    except (httpx.ConnectError, httpx.TimeoutException) as error:
        raise ServiceNotRunning("service is not running") from error
    except httpx.HTTPError as error:
        raise ReadinessDefect("service request failed") from error
    if response.status_code != 200:
        raise ReadinessDefect("service returned a non-success status")
    try:
        payload = response.json()
    except ValueError as error:
        raise ReadinessDefect("service returned malformed JSON") from error
    if not isinstance(payload, dict):
        raise ReadinessDefect("service returned an invalid JSON envelope")
    return payload


def _fetch_text(url: str, timeout_seconds: float) -> str:
    try:
        response = httpx.get(
            url,
            timeout=timeout_seconds,
            follow_redirects=False,
            trust_env=False,
        )
    except (httpx.ConnectError, httpx.TimeoutException) as error:
        raise ServiceNotRunning("service is not running") from error
    except httpx.HTTPError as error:
        raise ReadinessDefect("service request failed") from error
    if response.status_code != 200:
        raise ReadinessDefect("service returned a non-success status")
    return response.text.strip()


def _probe_mongodb(
    settings: Settings,
    timeout_seconds: float,
) -> dict[str, Any]:
    uri = settings.get_mongodb_uri()
    if not uri:
        raise ReadinessDefect("MongoDB is not configured")
    client: MongoClient[dict[str, Any]] | None = None
    try:
        timeout_ms = max(100, int(timeout_seconds * 1000))
        client = MongoClient(
            uri,
            serverSelectionTimeoutMS=timeout_ms,
            connectTimeoutMS=timeout_ms,
            appname="CoursePilot-readiness",
            tz_aware=True,
        )
        client.admin.command("ping")
        collections = set(
            client[settings.mongodb_database].list_collection_names()
        )
    except Exception as error:
        raise ServiceNotRunning("MongoDB is not reachable") from error
    finally:
        if client is not None:
            client.close()
    required = {"checkpoints", "checkpoint_writes", "chat_threads"}
    missing = sorted(required - collections)
    if missing:
        raise ReadinessDefect("MongoDB checkpointer collections are incomplete")
    return {
        "database": settings.mongodb_database,
        "checkpointer_collections_present": True,
    }


def _probe_mcp_registration() -> dict[str, Any]:
    from app.mcp_server import mcp

    async def inspect() -> tuple[list[Any], list[Any]]:
        return await mcp.list_tools(), await mcp.list_resources()

    tools, resources = asyncio.run(inspect())
    tool_names = {str(tool.name) for tool in tools}
    resource_uris = {str(resource.uri) for resource in resources}
    required_tools = {"retrieve_course_evidence", "get_document_details"}
    if not required_tools <= tool_names:
        raise ReadinessDefect("MCP retrieval tools are incomplete")
    if "coursepilot://catalog" not in resource_uris:
        raise ReadinessDefect("MCP catalog resource is unavailable")
    return {
        "transport": get_settings().mcp_transport,
        "required_tools_present": True,
        "catalog_resource_present": True,
    }


def _probe_local_qdrant(settings: Settings, root: Path) -> dict[str, Any]:
    if settings.qdrant_url:
        raise ReadinessDefect("URL-backed Qdrant requires the HTTP probe")
    qdrant_root = (root / settings.qdrant_path).resolve()
    metadata_path = qdrant_root / "meta.json"
    if not metadata_path.is_file():
        raise ReadinessDefect("Qdrant metadata is unavailable")
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        collection = metadata["collections"][settings.qdrant_collection]
        vectors = collection["vectors"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise ReadinessDefect("Qdrant collection metadata is invalid") from error
    if int(vectors.get("size") or 0) != settings.nomic_embedding_dimension:
        raise ReadinessDefect("Qdrant vector dimension is incompatible")
    return {
        "collection": settings.qdrant_collection,
        "vector_dimension": int(vectors["size"]),
        "distance": str(vectors.get("distance") or ""),
    }


def _qdrant_http_health_url(settings: Settings) -> str:
    parsed = urlsplit(str(settings.qdrant_url or ""))
    return urlunsplit((parsed.scheme, parsed.netloc, "/collections/" + settings.qdrant_collection, "", ""))


def _record(
    checks: list[dict[str, Any]],
    name: str,
    probe: Callable[[], dict[str, Any]],
    *,
    startup_command: str | None = None,
) -> None:
    try:
        detail = probe()
    except ServiceNotRunning as error:
        entry: dict[str, Any] = {
            "name": name,
            "status": "not_running",
            "detail": str(error),
        }
        if startup_command:
            entry["startup_command"] = startup_command
        checks.append(entry)
    except ReadinessDefect as error:
        checks.append({"name": name, "status": "defect", "detail": str(error)})
    except Exception:
        checks.append(
            {
                "name": name,
                "status": "defect",
                "detail": "unexpected readiness-check failure",
            }
        )
    else:
        checks.append({"name": name, "status": "ready", "detail": detail})


def run_readiness(
    *,
    settings: Settings,
    fastapi_url: str,
    streamlit_url: str,
    timeout_seconds: float,
    root: Path,
    json_fetcher: JsonFetcher = _fetch_json,
    text_fetcher: TextFetcher = _fetch_text,
    mongo_probe: MongoProbe = _probe_mongodb,
    mcp_probe: McpProbe = _probe_mcp_registration,
) -> dict[str, Any]:
    """Run only safe health, metadata, registration, and ping probes."""

    checks: list[dict[str, Any]] = []

    def fastapi_probe() -> dict[str, Any]:
        payload = json_fetcher(f"{fastapi_url.rstrip('/')}/health", timeout_seconds)
        if payload.get("status") != "ok":
            raise ReadinessDefect("FastAPI health payload is invalid")
        return {"service": "CoursePilot Chat", "status": "ok"}

    def tutor_health_probe() -> dict[str, Any]:
        payload = json_fetcher(
            f"{settings.tutor_connect_base_url.rstrip('/')}/health",
            timeout_seconds,
        )
        if payload.get("status") != "healthy" or payload.get("service") != "TutorConnect":
            raise ReadinessDefect("TutorConnect health payload is invalid")
        return {"service": "TutorConnect", "status": "healthy"}

    def tutor_card_probe() -> dict[str, Any]:
        payload = json_fetcher(
            f"{settings.tutor_connect_base_url.rstrip('/')}/.well-known/agent-card.json",
            timeout_seconds,
        )
        skills = payload.get("skills")
        skill_ids = {
            str(item.get("id"))
            for item in skills or []
            if isinstance(item, dict)
        }
        if payload.get("name") != "TutorConnect" or "find_tutoring_options" not in skill_ids:
            raise ReadinessDefect("TutorConnect Agent Card is invalid")
        return {"agent": "TutorConnect", "skill": "find_tutoring_options"}

    def streamlit_probe() -> dict[str, Any]:
        body = text_fetcher(
            f"{streamlit_url.rstrip('/')}/_stcore/health",
            timeout_seconds,
        )
        if body.casefold() != "ok":
            raise ReadinessDefect("Streamlit health payload is invalid")
        return {"status": "ok"}

    def qdrant_probe() -> dict[str, Any]:
        if not settings.qdrant_url:
            return _probe_local_qdrant(settings, root)
        payload = json_fetcher(_qdrant_http_health_url(settings), timeout_seconds)
        if payload.get("status") not in {"ok", "green"} and "result" not in payload:
            raise ReadinessDefect("Qdrant collection response is invalid")
        return {"collection": settings.qdrant_collection, "transport": "http"}

    _record(checks, "fastapi", fastapi_probe)
    _record(checks, "mcp", mcp_probe)
    tutor_start = (
        r".\.venv\Scripts\python.exe -m uvicorn "
        "services.tutor_connect.app.main:app --host 127.0.0.1 --port 8010"
    )
    _record(
        checks,
        "tutor_connect_health",
        tutor_health_probe,
        startup_command=tutor_start,
    )
    _record(
        checks,
        "tutor_connect_agent_card",
        tutor_card_probe,
        startup_command=tutor_start,
    )
    _record(checks, "mongodb_checkpointer", lambda: mongo_probe(settings, timeout_seconds))
    _record(checks, "qdrant", qdrant_probe)
    _record(checks, "streamlit", streamlit_probe)
    return {
        "status": "ready" if all(item["status"] == "ready" for item in checks) else "not_ready",
        "checks": checks,
        "side_effects": "none",
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read-only CoursePilot pre-demo readiness checks."
    )
    parser.add_argument("--fastapi-url", default="http://127.0.0.1:8000")
    parser.add_argument("--streamlit-url", default="http://127.0.0.1:8501")
    parser.add_argument("--timeout-seconds", type=float, default=5.0)
    args = parser.parse_args()
    if args.timeout_seconds <= 0 or args.timeout_seconds > 30:
        parser.error("--timeout-seconds must be greater than 0 and at most 30")
    result = run_readiness(
        settings=get_settings(),
        fastapi_url=args.fastapi_url,
        streamlit_url=args.streamlit_url,
        timeout_seconds=args.timeout_seconds,
        root=Path.cwd(),
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["status"] == "ready" else 1


if __name__ == "__main__":
    sys.exit(main())
