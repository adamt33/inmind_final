"""LangGraph orchestration for CoursePilot specialist agents.

Keep the graph export lazy so clients that only deserialize specialist output
models do not import the complete backend graph and all runtime dependencies.
"""

from __future__ import annotations

from typing import Any

__all__ = ["build_coursepilot_agent_graph"]


def __getattr__(name: str) -> Any:
    if name != "build_coursepilot_agent_graph":
        raise AttributeError(name)
    from app.agents.graph import build_coursepilot_agent_graph

    return build_coursepilot_agent_graph
