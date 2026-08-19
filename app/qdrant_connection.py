"""Safe selection between local embedded and network Qdrant clients."""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlsplit

from qdrant_client import QdrantClient


@dataclass(frozen=True)
class QdrantConnection:
    """Credential-free Qdrant connection description."""

    mode: str
    location: str


def validated_qdrant_url(value: str | None) -> str | None:
    """Validate an optional credential-free HTTP Qdrant server URL."""

    cleaned = str(value or "").strip()
    if not cleaned:
        return None
    parsed = urlsplit(cleaned)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
        or parsed.path not in {"", "/"}
    ):
        raise ValueError(
            "QDRANT_URL must be a credential-free HTTP server root URL"
        )
    return cleaned.rstrip("/")


def qdrant_connection(
    *,
    path: str,
    url: str | None = None,
) -> QdrantConnection:
    """Return a sanitized description without opening a connection."""

    selected_url = validated_qdrant_url(url)
    if selected_url is not None:
        return QdrantConnection(mode="server", location=selected_url)
    cleaned_path = str(path).strip()
    if not cleaned_path:
        raise ValueError("QDRANT_PATH must not be blank in embedded mode")
    return QdrantConnection(mode="embedded", location=cleaned_path)


def create_qdrant_client(
    *,
    path: str,
    url: str | None = None,
    timeout_seconds: float = 10.0,
) -> QdrantClient:
    """Create exactly one configured Qdrant client for local or Docker use."""

    if timeout_seconds <= 0:
        raise ValueError("Qdrant timeout must be positive")
    connection = qdrant_connection(path=path, url=url)
    if connection.mode == "server":
        return QdrantClient(
            url=connection.location,
            timeout=timeout_seconds,
        )
    return QdrantClient(path=connection.location)
