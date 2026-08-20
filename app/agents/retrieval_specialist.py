"""MCP-only retrieval specialist for CoursePilot evidence."""

from __future__ import annotations

import inspect
import json
import logging
import sys
from collections.abc import Awaitable, Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlsplit

from langchain_mcp_adapters.client import MultiServerMCPClient

from app.agents.state import CoursePilotAgentState, contextualized_question
from app.core.config import Settings, get_settings
from app.observability import observe_current
from app.signals_rule_application import (
    SIGNALS_RULE_ROUTE_VERSION,
    build_signals_rule_query_plan,
    merge_signals_rule_evidence,
)

RETRIEVAL_SPECIALIST_PROMPT = (
    "Retrieve authoritative CoursePilot evidence only. Never generate the "
    "final answer, never call Qdrant directly, and use only the approved "
    "CoursePilot MCP retrieval or document-details tools."
)
RETRIEVAL_TOOL_NAMES = {
    "retrieve_course_evidence",
    "retrieve_multi_hop_evidence",
    "get_document_details",
}
REQUIRED_RETRIEVAL_TOOL_NAMES = {
    "retrieve_course_evidence",
    "get_document_details",
}
LOGGER = logging.getLogger(__name__)


def _safe_exception_categories(error: BaseException) -> list[str]:
    """Flatten exception-group types without retaining provider messages."""

    nested = getattr(error, "exceptions", None)
    if isinstance(nested, tuple):
        categories = [
            category
            for child in nested
            if isinstance(child, BaseException)
            for category in _safe_exception_categories(child)
        ]
        return sorted(set(categories)) or [type(error).__name__]
    return [type(error).__name__]


class MCPTool(Protocol):
    name: str

    def ainvoke(self, arguments: dict[str, Any]) -> Awaitable[Any]: ...


MCPToolLoader = Callable[
    [],
    Sequence[MCPTool] | Awaitable[Sequence[MCPTool]],
]


class CoursePilotMCPToolProvider:
    """Load and share the approved MCP tools inside one compiled graph."""

    def __init__(self, loader: MCPToolLoader) -> None:
        self._loader = loader
        self._tools: dict[str, MCPTool] | None = None

    async def get_tools(self) -> dict[str, MCPTool]:
        """Return one validated tool map, loading it only on first use."""

        if self._tools is None:
            loaded = self._loader()
            tools = await loaded if inspect.isawaitable(loaded) else loaded
            tool_map = {
                tool.name: tool
                for tool in tools
                if tool.name in RETRIEVAL_TOOL_NAMES
            }
            if not REQUIRED_RETRIEVAL_TOOL_NAMES <= set(tool_map):
                raise RuntimeError("Approved MCP tool set is incomplete")
            self._tools = tool_map
        return self._tools


async def load_coursepilot_mcp_tools() -> Sequence[MCPTool]:
    """Load the approved retrieval tools through the installed MCP adapter."""

    connection = build_coursepilot_mcp_connection()
    client = MultiServerMCPClient(
        {"coursepilot": connection}
    )
    loaded = await client.get_tools(server_name="coursepilot")
    approved = [tool for tool in loaded if tool.name in RETRIEVAL_TOOL_NAMES]
    if not RETRIEVAL_TOOL_NAMES <= {tool.name for tool in approved}:
        raise RuntimeError("CoursePilot MCP tools are unavailable")
    return approved


def _validated_http_mcp_url(value: str | None) -> str:
    """Return a credential-free absolute MCP URL or fail safely."""

    cleaned = str(value or "").strip()
    parsed = urlsplit(cleaned)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or parsed.username is not None
        or parsed.password is not None
        or bool(parsed.query)
        or bool(parsed.fragment)
        or not parsed.path.startswith("/")
    ):
        raise ValueError("MCP HTTP URL must be an absolute credential-free URL")
    return cleaned


def build_coursepilot_mcp_connection(
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Build the configured adapter connection without exposing secrets."""

    selected = settings or get_settings()
    if selected.mcp_transport == "stdio":
        repository_root = Path(__file__).resolve().parents[2]
        return {
            "transport": "stdio",
            "command": sys.executable,
            "args": ["-m", "app.mcp_server"],
            "cwd": repository_root,
        }
    if selected.mcp_transport == "streamable_http":
        token = selected.get_mcp_http_bearer_token().strip()
        if not token:
            raise ValueError("MCP HTTP bearer token is unavailable")
        return {
            "transport": "streamable_http",
            "url": _validated_http_mcp_url(selected.mcp_http_url),
            "headers": {"Authorization": f"Bearer {token}"},
        }
    raise ValueError("Unsupported CoursePilot MCP transport")


_DOCUMENT_DETAIL_LABELS = (
    ("document_id", "Document ID"),
    ("filename", "Filename"),
    ("course", "Course"),
    ("file_type", "File type"),
    ("citation_unit", "Citation unit"),
    ("searchable", "Searchable"),
    ("embedding_model", "Embedding model"),
    ("collection_name", "Collection"),
    ("exact_document_routing_available", "Exact routing available"),
)


def _format_document_details(details: dict[str, Any]) -> str | None:
    if details.get("status") != "found":
        return None
    document = details.get("document")
    if not isinstance(document, dict):
        return None
    lines = ["Document details:"]
    for field, label in _DOCUMENT_DETAIL_LABELS:
        value = document.get(field)
        if value is not None and str(value).strip():
            lines.append(f"- {label}: {value}")
    return "\n".join(lines) if len(lines) > 1 else None


def _citation_from_evidence(
    item: dict[str, Any],
    rank: int,
) -> dict[str, Any]:
    citation = {
        "source_id": f"S{rank}",
        "document_id": item.get("document_id"),
        "filename": item.get("filename"),
        "citation_unit": item.get("citation_unit", "page"),
        "unit_number": item.get(
            "authoritative_unit_number",
            item.get("unit_number", item.get("page_number")),
        ),
        "page_number": item.get("page_number"),
        "collection_name": item.get("collection_name"),
        "embedding_model": item.get("embedding_model"),
    }
    if item.get("chunk_id") is not None:
        citation["chunk_id"] = item["chunk_id"]
    return citation


def _format_evidence_list(evidence: list[dict[str, Any]]) -> str:
    lines = ["Supporting evidence:"]
    for rank, item in enumerate(evidence, start=1):
        filename = str(item.get("filename") or "Unknown document")
        unit = item.get(
            "authoritative_unit_number",
            item.get("unit_number", item.get("page_number")),
        )
        unit_label = str(item.get("citation_unit") or "page").capitalize()
        text = " ".join(str(item.get("text") or "").split())
        location = f"{filename}, {unit_label} {unit}"
        lines.append(f"- [S{rank}] {location}: {text}")
    return "\n".join(lines)


def _structured_tool_result(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        for block in value:
            if not isinstance(block, dict) or block.get("type") != "text":
                continue
            text = block.get("text")
            if not isinstance(text, str):
                continue
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed
        raise RuntimeError("MCP tool returned no structured JSON result")
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except json.JSONDecodeError as error:
            raise RuntimeError("MCP tool returned an invalid result") from error
        if isinstance(parsed, dict):
            return parsed
    raise RuntimeError("MCP tool returned an invalid result")


async def retrieve_evidence_with_tools(
    tools: Mapping[str, MCPTool],
    *,
    question: str,
    course: str | None,
    document_id: str | None,
    top_k: int,
    targeted_recovery: bool = False,
    document_filename: str | None = None,
) -> dict[str, Any]:
    """Invoke the existing MCP evidence tool and validate its safe envelope."""

    arguments = {
        "question": question,
        "course": course,
        "document_id": document_id,
        "top_k": min(max(int(top_k), 1), 5),
    }
    if targeted_recovery:
        arguments.update(
            {
                "targeted_recovery": True,
                "document_filename": document_filename,
            }
        )
    with observe_current(
        "retrieve_course_evidence",
        as_type="tool",
        metadata={
            "tool_name": "retrieve_course_evidence",
            "active_course": course,
            "operation_category": "academic_retrieval",
            "requested_top_k": arguments["top_k"],
        },
    ) as observation:
        try:
            raw = await tools["retrieve_course_evidence"].ainvoke(arguments)
            result = _structured_tool_result(raw)
            evidence = result.get("evidence")
            routing = result.get("routing")
            if not isinstance(evidence, list) or not isinstance(routing, dict):
                raise RuntimeError("MCP evidence result is malformed")
            observation.update(
                {
                    "tool_status": "completed",
                    "retrieval_unit_count": len(evidence[:5]),
                    "retrieval_mode": routing.get("retrieval_mode"),
                    "course_filtering_passed": bool(course),
                }
            )
            return {"evidence": evidence[:5], "routing": routing}
        except BaseException as error:
            observation.record_error(error)
            raise


async def retrieve_multi_hop_with_tools(
    tools: Mapping[str, MCPTool],
    *,
    question: str,
    course: str | None,
    retrieval_intent: str,
    top_k: int,
) -> dict[str, Any]:
    """Invoke the bounded KG MCP tool and validate its safe envelope."""

    tool = tools.get("retrieve_multi_hop_evidence")
    if tool is None:
        raise RuntimeError("CoursePilot multi-hop MCP tool is unavailable")
    bounded_top_k = min(max(int(top_k), 1), 5)
    with observe_current(
        "retrieve_multi_hop_evidence",
        as_type="tool",
        metadata={
            "tool_name": "retrieve_multi_hop_evidence",
            "active_course": course,
            "operation_category": "academic_retrieval",
            "retrieval_mode": retrieval_intent,
            "requested_top_k": bounded_top_k,
        },
    ) as observation:
        try:
            raw = await tool.ainvoke(
                {
                    "question": question,
                    "course": course,
                    "retrieval_intent": retrieval_intent,
                    "top_k": bounded_top_k,
                }
            )
            result = _structured_tool_result(raw)
            evidence = result.get("evidence")
            routing = result.get("routing")
            if not isinstance(evidence, list) or not isinstance(routing, dict):
                raise RuntimeError("MCP multi-hop result is malformed")
            observation.update(
                {
                    "tool_status": "completed",
                    "retrieval_unit_count": len(evidence[:5]),
                    "course_filtering_passed": bool(course),
                }
            )
            return {"evidence": evidence[:5], "routing": routing}
        except BaseException as error:
            observation.record_error(error)
            raise


def make_retrieval_specialist(
    tool_loader: MCPToolLoader | CoursePilotMCPToolProvider,
) -> Callable[[CoursePilotAgentState], Awaitable[CoursePilotAgentState]]:
    """Create the specialist node with an injectable MCP tool loader."""

    provider = (
        tool_loader
        if isinstance(tool_loader, CoursePilotMCPToolProvider)
        else CoursePilotMCPToolProvider(tool_loader)
    )

    async def retrieval_specialist(
        state: CoursePilotAgentState,
    ) -> CoursePilotAgentState:
        activity = [
            *list(state.get("activity") or []),
            {"type": "agent", "name": "retrieval_specialist"},
        ]
        invoked_tool: str | None = None
        try:
            tool_map = await provider.get_tools()

            completion_mode = state.get("completion_mode")
            if completion_mode == "document_details_only":
                invoked_tool = "get_document_details"
                with observe_current(
                    "get_document_details",
                    as_type="tool",
                    metadata={
                        "tool_name": "get_document_details",
                        "operation_category": "catalog_lookup",
                    },
                ) as observation:
                    raw = await tool_map["get_document_details"].ainvoke(
                        {"document_id": state.get("document_id")}
                    )
                    details = _structured_tool_result(raw)
                    observation.update({"tool_status": "completed"})
                answer = _format_document_details(details)
                return {
                    "retrieval_attempted_this_turn": True,
                    "retrieval_metadata": {"document_details": details},
                    "answer": answer or "No matching document was found.",
                    "citations": [],
                    "status": "answered" if answer else "unsupported",
                    "execution_trace": [
                        *list(state.get("execution_trace") or []),
                        "retrieval_specialist",
                    ],
                    "activity": [
                        *activity,
                        {
                            "type": "tool",
                            "name": "get_document_details",
                            "status": "completed",
                        },
                    ],
                }

            retrieval_intent = state.get("retrieval_intent", "single_hop")
            if retrieval_intent == "single_hop":
                invoked_tool = "retrieve_course_evidence"
                retrieval_question = contextualized_question(state)
                result = await retrieve_evidence_with_tools(
                    tool_map,
                    question=retrieval_question,
                    course=state.get("course"),
                    document_id=state.get("document_id"),
                    top_k=int(state.get("top_k", 5)),
                )
                rule_plan = build_signals_rule_query_plan(
                    question=retrieval_question,
                    course=state.get("course"),
                )
                if rule_plan is not None:
                    supplementary = []
                    failed_rule_queries = 0
                    for rule, query in zip(
                        rule_plan.rule_families,
                        rule_plan.queries,
                        strict=True,
                    ):
                        try:
                            rule_result = await retrieve_evidence_with_tools(
                                tool_map,
                                question=query,
                                course=state.get("course"),
                                document_id=state.get("document_id"),
                                top_k=int(state.get("top_k", 5)),
                            )
                        except Exception:
                            failed_rule_queries += 1
                            continue
                        supplementary.append((rule, rule_result["evidence"]))
                    merged, covered = merge_signals_rule_evidence(
                        primary=result["evidence"],
                        supplementary=supplementary,
                        limit=int(state.get("top_k", 5)),
                    )
                    result = {
                        "evidence": merged,
                        "routing": {
                            **result["routing"],
                            **rule_plan.safe_metadata(),
                            "strategy": SIGNALS_RULE_ROUTE_VERSION,
                            "subquery_count": 1 + len(rule_plan.queries),
                            "covered_rule_families": list(covered),
                            "failed_rule_query_count": failed_rule_queries,
                            "route_status": (
                                "active"
                                if failed_rule_queries == 0
                                and set(covered) == set(rule_plan.rule_families)
                                else "partial"
                            ),
                        },
                    }
            else:
                invoked_tool = "retrieve_multi_hop_evidence"
                result = await retrieve_multi_hop_with_tools(
                    tool_map,
                    question=contextualized_question(state),
                    course=state.get("course"),
                    retrieval_intent=retrieval_intent,
                    top_k=int(state.get("top_k", 5)),
                )
            evidence = result["evidence"]
            routing = result["routing"]
            bounded_evidence = evidence[:5]
            update: CoursePilotAgentState = {
                "retrieval_attempted_this_turn": True,
                "evidence": bounded_evidence,
                "retrieval_metadata": routing,
                "execution_trace": [
                    *list(state.get("execution_trace") or []),
                    "retrieval_specialist",
                ],
                "activity": [
                    *activity,
                    {
                        "type": "tool",
                        "name": invoked_tool,
                        "status": "completed",
                        "result_count": len(bounded_evidence),
                        **(
                            {
                                "retrieval_strategy": routing.get(
                                    "retrieval_strategy"
                                ),
                                "subquery_count": routing.get("subquery_count"),
                                "candidates_fused": routing.get("candidates_fused"),
                                "final_evidence_unit_count": routing.get(
                                    "final_evidence_unit_count"
                                ),
                            }
                            if invoked_tool == "retrieve_course_evidence"
                            else {}
                        ),
                        **(
                            {
                                "retrieval_mode": routing.get("retrieval_mode"),
                                "hop_count": routing.get("hop_count"),
                                "seed_candidate_count": routing.get(
                                    "seed_candidate_count"
                                ),
                                "expanded_candidate_count": routing.get(
                                    "graph_expanded_candidate_count"
                                ),
                                "scope": routing.get("scope"),
                            }
                            if invoked_tool == "retrieve_multi_hop_evidence"
                            else {}
                        ),
                    },
                ],
                "status": (
                    "evidence_retrieved" if evidence else "unsupported"
                ),
            }
            if completion_mode == "evidence_only" and bounded_evidence:
                update.update(
                    {
                        "answer": _format_evidence_list(bounded_evidence),
                        "citations": [
                            _citation_from_evidence(item, rank)
                            for rank, item in enumerate(
                                bounded_evidence, start=1
                            )
                        ],
                        "status": "answered",
                    }
                )
            return update
        except Exception as error:
            categories = _safe_exception_categories(error)
            LOGGER.warning(
                "academic_retrieval_failure specialist=retrieval_specialist "
                "categories=%s course=%s topic=%s completion_mode=%s",
                ",".join(categories),
                state.get("course") or state.get("interpreted_course"),
                state.get("interpreted_topic"),
                state.get("completion_mode"),
            )
            failed_activity = activity
            if invoked_tool is not None:
                failed_activity = [
                    *activity,
                    {
                        "type": "tool",
                        "name": invoked_tool,
                        "status": "failed",
                    },
                ]
            return {
                "retrieval_attempted_this_turn": True,
                "status": "retrieval_error",
                "execution_trace": [
                    *list(state.get("execution_trace") or []),
                    "retrieval_specialist",
                ],
                "activity": failed_activity,
                "academic_diagnostics": [
                    *list(state.get("academic_diagnostics") or []),
                    {
                        "specialist": "retrieval_specialist",
                        "course": (
                            state.get("course")
                            or state.get("interpreted_course")
                        ),
                        "topic": state.get("interpreted_topic"),
                        "completion_mode": state.get("completion_mode"),
                        "retrieved_unit_count": 0,
                        "evidence_units": [],
                        "generator_received_evidence": False,
                        "generation_outcome": "retrieval_error",
                        "retry_count": 0,
                        "fallback_used": False,
                        "failure_category": ",".join(categories),
                    },
                ],
                "errors": [
                    *list(state.get("errors") or []),
                    "retrieval_specialist_failed",
                ],
            }

    return retrieval_specialist
