"""Streamable-HTTP entry point for the existing CoursePilot FastMCP server."""

from __future__ import annotations

import os
import secrets
from dataclasses import dataclass, field
from typing import Mapping

from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from app.core.config import get_settings
from app.mcp_server import mcp

DEFAULT_HTTP_HOST = "0.0.0.0"
DEFAULT_HTTP_PORT = 8000
DEFAULT_MCP_PATH = "/mcp"


@dataclass(frozen=True)
class MCPHTTPServerConfig:
    """Non-secret network settings for the container HTTP entry point."""

    host: str = DEFAULT_HTTP_HOST
    port: int = DEFAULT_HTTP_PORT
    path: str = DEFAULT_MCP_PATH
    bearer_token: str = field(default="", repr=False)


class BearerTokenAuthMiddleware:
    """Require one shared bearer token for the configured MCP HTTP path."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        token: str,
        protected_path: str,
    ) -> None:
        cleaned_token = token.strip()
        if not cleaned_token:
            raise ValueError("MCP bearer token must be configured")
        self.app = app
        self._token = cleaned_token
        self._protected_path = protected_path.rstrip("/") or "/"

    def _is_protected(self, path: str) -> bool:
        return path == self._protected_path or path.startswith(
            f"{self._protected_path}/"
        )

    async def __call__(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
    ) -> None:
        if scope["type"] != "http" or not self._is_protected(
            str(scope.get("path") or "")
        ):
            await self.app(scope, receive, send)
            return

        authorization = Headers(scope=scope).get("authorization")
        scheme, separator, candidate = (authorization or "").partition(" ")
        authorized = (
            bool(separator)
            and scheme.casefold() == "bearer"
            and bool(candidate)
            and secrets.compare_digest(candidate, self._token)
        )
        if not authorized:
            response = JSONResponse(
                {"error": "unauthorized"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
            await response(scope, receive, send)
            return
        await self.app(scope, receive, send)


def load_http_server_config(
    environment: Mapping[str, str] | None = None,
) -> MCPHTTPServerConfig:
    """Parse bounded host, port, and MCP path values from the environment."""

    values = environment if environment is not None else os.environ
    host = str(values.get("MCP_HTTP_HOST", DEFAULT_HTTP_HOST)).strip()
    raw_port = str(values.get("MCP_HTTP_PORT", DEFAULT_HTTP_PORT)).strip()
    path = str(values.get("MCP_HTTP_PATH", DEFAULT_MCP_PATH)).strip()
    bearer_token = str(values.get("MCP_BEARER_TOKEN", "")).strip()
    if environment is None and not bearer_token:
        bearer_token = get_settings().get_mcp_server_bearer_token().strip()
    if not host or any(character.isspace() for character in host):
        raise ValueError("MCP_HTTP_HOST must be a nonblank host value")
    try:
        port = int(raw_port)
    except ValueError as error:
        raise ValueError("MCP_HTTP_PORT must be an integer") from error
    if not 1 <= port <= 65535:
        raise ValueError("MCP_HTTP_PORT must be between 1 and 65535")
    if (
        not path.startswith("/")
        or ".." in path
        or "?" in path
        or "#" in path
        or any(character.isspace() for character in path)
    ):
        raise ValueError("MCP_HTTP_PATH must be a safe absolute URL path")
    if not bearer_token:
        raise ValueError("MCP_BEARER_TOKEN is required for HTTP transport")
    return MCPHTTPServerConfig(
        host=host,
        port=port,
        path=path,
        bearer_token=bearer_token,
    )


def authentication_middleware(
    config: MCPHTTPServerConfig,
) -> list[Middleware]:
    """Create HTTP-only authentication without logging the shared token."""

    return [
        Middleware(
            BearerTokenAuthMiddleware,
            token=config.bearer_token,
            protected_path=config.path,
        )
    ]


@mcp.custom_route(
    "/health",
    methods=["GET"],
    name="coursepilot_mcp_health",
    include_in_schema=False,
)
async def health_check(_: Request) -> JSONResponse:
    """Report process health without invoking tools, retrieval, or models."""

    settings = get_settings()
    return JSONResponse(
        {
            "status": "healthy",
            "service": "coursepilot-mcp",
            "transport": "streamable-http",
            "corpus_version": settings.corpus_version,
            "corpus_collection": settings.qdrant_collection,
            "corpus_document_count": settings.corpus_document_count,
        }
    )


def main() -> None:
    """Run the shared FastMCP server over native streamable HTTP."""

    config = load_http_server_config()
    mcp.run(
        transport="streamable-http",
        host=config.host,
        port=config.port,
        path=config.path,
        middleware=authentication_middleware(config),
        show_banner=False,
    )


if __name__ == "__main__":
    main()
