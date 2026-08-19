"""Independent FastAPI entrypoint for the TutorConnect A2A service."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from a2a.server.request_handlers import DefaultRequestHandler
from a2a.server.routes import (
    add_a2a_routes_to_fastapi,
    create_agent_card_routes,
    create_jsonrpc_routes,
)
from a2a.server.tasks import InMemoryTaskStore
from a2a.types import (
    AgentCapabilities,
    AgentCard,
    AgentInterface,
    AgentSkill,
)
from fastapi import FastAPI

from services.tutor_connect.app.a2a_executor import TutorConnectA2AExecutor
from services.tutor_connect.app.agent import TutorConnectAdkRuntime

DEFAULT_PUBLIC_URL = "http://127.0.0.1:8010"
A2A_RPC_PATH = "/a2a"


def build_agent_card(public_base_url: str = DEFAULT_PUBLIC_URL) -> AgentCard:
    """Describe TutorConnect using the current A2A 1.0 Agent Card."""
    return AgentCard(
        name="TutorConnect",
        description=(
            "Matches grounded CoursePilot learning objectives to synthetic "
            "tutoring-session options; it does not provide academic answers."
        ),
        supported_interfaces=[
            AgentInterface(
                url=f"{public_base_url.rstrip('/')}{A2A_RPC_PATH}",
                protocol_binding="JSONRPC",
                protocol_version="1.0",
            )
        ],
        version="0.1.0",
        default_input_modes=["application/json"],
        default_output_modes=["application/json"],
        capabilities=AgentCapabilities(
            streaming=False,
            push_notifications=False,
            extended_agent_card=False,
        ),
        skills=[
            AgentSkill(
                id="find_tutoring_options",
                name="Find tutoring options",
                description=(
                    "Accepts a course, topic, grounded learning objectives, "
                    "duration, timezone, and optional preferences; returns "
                    "synthetic candidate tutor/session options."
                ),
                tags=["tutoring", "matching", "coursepilot", "synthetic-demo"],
                examples=[
                    "Find synthetic Deep Learning tutoring options for grounded CNN objectives."
                ],
                input_modes=["application/json"],
                output_modes=["application/json"],
            )
        ],
    )


def build_app(
    *,
    runtime: TutorConnectAdkRuntime | None = None,
    public_base_url: str = DEFAULT_PUBLIC_URL,
) -> FastAPI:
    """Build a standalone service without importing CoursePilot System A."""
    owned_runtime = runtime or TutorConnectAdkRuntime()
    agent_card = build_agent_card(public_base_url)
    request_handler = DefaultRequestHandler(
        agent_executor=TutorConnectA2AExecutor(owned_runtime),
        task_store=InMemoryTaskStore(),
        agent_card=agent_card,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        await request_handler.aclose()
        await owned_runtime.close()

    service = FastAPI(
        title="TutorConnect",
        version="0.1.0",
        description="Independent Google ADK agent exposed through A2A 1.0.",
        lifespan=lifespan,
    )

    @service.get("/health", tags=["service"])
    async def health() -> dict[str, str]:
        return {"status": "healthy", "service": "TutorConnect"}

    add_a2a_routes_to_fastapi(
        service,
        agent_card_routes=create_agent_card_routes(agent_card),
        jsonrpc_routes=create_jsonrpc_routes(
            request_handler, rpc_url=A2A_RPC_PATH
        ),
    )
    return service


app = build_app(
    public_base_url=os.getenv("TUTOR_CONNECT_PUBLIC_URL", DEFAULT_PUBLIC_URL)
)
