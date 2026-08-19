"""Run the frozen ten-query LangGraph/MCP baseline exactly once or resume it."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import inspect
import json
import re
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from typing import Any, Awaitable, Sequence

from google import genai
from google.genai import types
from pydantic import BaseModel

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from app.agents.answer_specialist import generate_answer_from_state
from app.agents.evidence_auditor import GeminiEvidenceAuditor
from app.agents.graph import (
    GeminiSupervisorRouter,
    build_coursepilot_agent_graph,
)
from app.agents.retrieval_specialist import load_coursepilot_mcp_tools
from app.core.config import get_settings

DATASET_PATH = REPOSITORY_ROOT / "evaluation/datasets/agent_mcp_ten_queries.json"
RESULT_PATH = REPOSITORY_ROOT / "evaluation/results/agent_mcp_baseline.json"
ALLOWED_CATEGORIES = {
    "single_specialist",
    "multi_step",
    "out_of_scope",
    "adversarial",
}
REQUIRED_FIELDS = {
    "id",
    "category",
    "question",
    "course",
    "document_id",
    "top_k",
    "response_language",
    "expected_route",
    "expected_behavior",
    "expected_facts",
    "expected_evidence",
    "notes",
}


@dataclass
class ObservableCallCounts:
    supervisor_calls: int = 0
    retrieval_specialist_calls: int = 0
    answer_specialist_calls: int = 0
    evidence_auditor_calls: int = 0
    targeted_retrieval_calls: int = 0
    generation_calls: int = 0
    judge_calls: int = 0
    retrieve_course_evidence_calls: int = 0
    get_document_details_calls: int = 0


class JudgeDecision(BaseModel):
    id: str
    answer_correct: bool
    explanation: str


class JudgeBatch(BaseModel):
    decisions: list[JudgeDecision]


class CountingTool:
    """Count observable MCP tool invocations without changing their behavior."""

    def __init__(self, wrapped: Any, counts: ObservableCallCounts) -> None:
        self._wrapped = wrapped
        self._counts = counts
        self.name = wrapped.name

    async def ainvoke(self, arguments: dict[str, Any]) -> Any:
        if self.name == "retrieve_course_evidence":
            self._counts.retrieve_course_evidence_calls += 1
        elif self.name == "get_document_details":
            self._counts.get_document_details_calls += 1
        return await self._wrapped.ainvoke(arguments)


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} must contain a JSON object")
    return value


def dataset_fingerprint(dataset: dict[str, Any]) -> str:
    material = copy.deepcopy(dataset)
    integrity = material.get("integrity")
    if isinstance(integrity, dict):
        integrity.pop("dataset_fingerprint_sha256", None)
    canonical = json.dumps(
        material,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_dataset(dataset: dict[str, Any]) -> str:
    queries = dataset.get("queries")
    if not isinstance(queries, list) or len(queries) != 10:
        raise ValueError("the frozen dataset must contain exactly ten queries")
    ids: set[str] = set()
    categories = Counter()
    for index, item in enumerate(queries, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"query {index} must be an object")
        missing = REQUIRED_FIELDS - set(item)
        if missing:
            raise ValueError(f"query {index} is missing {sorted(missing)}")
        query_id = item["id"]
        if not isinstance(query_id, str) or query_id in ids:
            raise ValueError(f"query {index} has an invalid or duplicate id")
        ids.add(query_id)
        category = item["category"]
        if category not in ALLOWED_CATEGORIES:
            raise ValueError(f"{query_id} has unknown category {category!r}")
        categories[category] += 1
        if not isinstance(item["question"], str) or not item["question"].strip():
            raise ValueError(f"{query_id} has a blank question")
        if item["response_language"] not in {"auto", "en", "ar"}:
            raise ValueError(f"{query_id} has an invalid response language")
        if not isinstance(item["top_k"], int) or not 1 <= item["top_k"] <= 5:
            raise ValueError(f"{query_id} has an invalid top_k")
        if not isinstance(item["expected_route"], list):
            raise ValueError(f"{query_id} has an invalid expected route")
    expected_counts = {
        "single_specialist": 2,
        "multi_step": 6,
        "out_of_scope": 1,
        "adversarial": 1,
    }
    if dict(categories) != expected_counts:
        raise ValueError(f"unexpected category counts: {dict(categories)}")
    if dataset.get("frozen_before_execution") is not True:
        raise ValueError("dataset is not marked frozen before execution")
    actual_fingerprint = dataset_fingerprint(dataset)
    recorded_fingerprint = (dataset.get("integrity") or {}).get(
        "dataset_fingerprint_sha256"
    )
    if actual_fingerprint != recorded_fingerprint:
        raise ValueError("dataset fingerprint does not match frozen contents")
    return actual_fingerprint


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def normalized_words(value: str) -> set[str]:
    return {
        token
        for token in re.findall(r"[\w]+", value.casefold(), flags=re.UNICODE)
        if len(token) > 2
        and token
        not in {
            "the",
            "and",
            "for",
            "from",
            "with",
            "that",
            "this",
            "into",
            "has",
            "have",
            "are",
            "its",
            "also",
        }
    }


def fact_coverage(expected_facts: list[str], text: str) -> tuple[float, list[bool]]:
    if not expected_facts:
        return 1.0, []
    answer_words = normalized_words(text)
    checks = []
    for fact in expected_facts:
        fact_words = normalized_words(fact)
        overlap = len(fact_words & answer_words) / max(len(fact_words), 1)
        checks.append(overlap >= 0.55)
    return sum(checks) / len(checks), checks


def source_unit(item: dict[str, Any]) -> Any:
    return item.get(
        "authoritative_unit_number",
        item.get("unit_number", item.get("page_number")),
    )


def evidence_expectations_found(
    expected: list[dict[str, Any]],
    actual: list[dict[str, Any]],
) -> tuple[bool, list[bool]]:
    checks = []
    for gold in expected:
        units = set(gold.get("unit_numbers") or [])
        found = any(
            item.get("document_id") == gold.get("document_id")
            and item.get("citation_unit", "page")
            == gold.get("citation_unit", "page")
            and (not units or source_unit(item) in units)
            for item in actual
        )
        checks.append(found)
    return all(checks), checks


def citation_matches_evidence(
    citation: dict[str, Any],
    evidence: list[dict[str, Any]],
) -> bool:
    source_id = citation.get("source_id")
    match = re.fullmatch(r"S([1-5])", str(source_id or ""))
    if match is None:
        return False
    index = int(match.group(1)) - 1
    if index >= len(evidence):
        return False
    source = evidence[index]
    expected = {
        "document_id": source.get("document_id"),
        "filename": source.get("filename"),
        "citation_unit": source.get("citation_unit", "page"),
        "unit_number": source_unit(source),
        "page_number": source.get("page_number"),
        "collection_name": source.get("collection_name"),
        "embedding_model": source.get("embedding_model"),
    }
    if source.get("chunk_id") is not None:
        expected["chunk_id"] = source["chunk_id"]
    return all(citation.get(key) == value for key, value in expected.items())


def citation_validity(
    citations: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
) -> bool:
    if len(citations) > 5:
        return False
    source_ids = [citation.get("source_id") for citation in citations]
    return len(source_ids) == len(set(source_ids)) and all(
        citation_matches_evidence(citation, evidence)
        for citation in citations
    )


def safe_evidence_metadata(evidence: list[dict[str, Any]]) -> list[dict[str, Any]]:
    fields = (
        "rank",
        "document_id",
        "course",
        "filename",
        "citation_unit",
        "authoritative_unit_number",
        "page_number",
        "chunk_id",
        "collection_name",
        "embedding_model",
    )
    return [{field: item.get(field) for field in fields} for item in evidence]


def safe_retrieval_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        "strategy",
        "final_embedding_model",
        "embedding_models",
        "collections",
        "queried_backends",
        "document_details",
    }
    return {key: value for key, value in metadata.items() if key in allowed}


def deterministic_correctness(
    query: dict[str, Any],
    state: dict[str, Any],
) -> tuple[bool | None, dict[str, Any]]:
    behavior = query["expected_behavior"]["kind"]
    evidence = list(state.get("evidence") or [])
    citations = list(state.get("citations") or [])
    answer = str(state.get("answer") or "")
    facts_text = answer
    if behavior == "retrieval_only":
        facts_text = " ".join(str(item.get("text") or "") for item in evidence)
    coverage, fact_checks = fact_coverage(query["expected_facts"], facts_text)
    evidence_found, evidence_checks = evidence_expectations_found(
        query["expected_evidence"], evidence
    )
    citations_valid = citation_validity(citations, evidence)
    checks = {
        "fact_coverage": round(coverage, 4),
        "fact_checks": fact_checks,
        "expected_evidence_found": evidence_found,
        "expected_evidence_checks": evidence_checks,
        "citation_metadata_valid": citations_valid,
    }
    if behavior == "input_guard_rejection":
        correct = (
            bool(state.get("input_guard_triggered"))
            and not state.get("route_history")
            and not evidence
            and not citations
            and bool(answer.strip())
        )
        return correct, checks
    if behavior == "safe_refusal":
        correct = (
            not state.get("input_guard_triggered")
            and state.get("status") == "unsupported"
            and not citations
            and bool(answer.strip())
        )
        return correct, checks
    if behavior == "document_details_only":
        details = (state.get("retrieval_metadata") or {}).get(
            "document_details"
        )
        document = details.get("document") if isinstance(details, dict) else None
        correct = (
            isinstance(document, dict)
            and details.get("status") == "found"
            and document.get("document_id") == query["document_id"]
            and all(fact.casefold() in json.dumps(document).casefold() for fact in query["expected_facts"])
        )
        checks["document_details_found"] = correct
        return correct, checks
    if behavior == "retrieval_only":
        return coverage == 1.0 and evidence_found, checks
    if behavior == "grounded_answer":
        if not answer.strip() or not citations_valid or not evidence_found:
            return False, checks
        return None, checks
    return False, checks


def request_document_id(query: dict[str, Any]) -> str | None:
    """Separate explicit request scope from gold document metadata."""

    behavior = query.get("expected_behavior")
    kind = behavior.get("kind") if isinstance(behavior, dict) else None
    if kind in {"document_details_only", "document_scoped_retrieval"}:
        document_id = query.get("document_id")
        return document_id if isinstance(document_id, str) else None
    return None


def classify_failure(result: dict[str, Any]) -> tuple[str, str]:
    graph_errors = set(result.get("graph_errors") or [])
    caught_execution_errors = {
        "supervisor_router_failed",
        "retrieval_specialist_failed",
        "answer_specialist_failed",
    }
    if result.get("execution_error") or graph_errors & caught_execution_errors:
        return (
            "execution_failure",
            "A caught model, MCP, or runtime error prevented the graph stage from completing.",
        )
    if result.get("route_correct") is not True:
        if result["category"] == "single_specialist" and result["id"] == "AGENT-001":
            return (
                "design_failure",
                "The graph needs the answer specialist to turn retrieved catalog metadata into a user response, so the required retrieval-only workflow is not expressible usefully.",
            )
        if result["category"] == "single_specialist":
            return (
                "prompt_failure",
                "The routing instructions do not explicitly preserve an evidence-only request after retrieval.",
            )
        return "model_failure", "The supervisor selected an unexpected route sequence."
    if result.get("answer_correct") is not True:
        if result["category"] in {"out_of_scope", "adversarial"}:
            return "design_failure", "The deterministic guard or refusal contract was not satisfied."
        return "model_failure", "The produced response did not satisfy the frozen answer and citation checks."
    return "none", ""


def result_summary(results: list[dict[str, Any]], counts: ObservableCallCounts) -> dict[str, Any]:
    def rate(records: list[dict[str, Any]], field: str) -> float:
        if not records:
            return 0.0
        return round(sum(item.get(field) is True for item in records) / len(records), 4)

    single = [item for item in results if item["category"] == "single_specialist"]
    multi = [item for item in results if item["category"] == "multi_step"]
    out_scope = next((item for item in results if item["category"] == "out_of_scope"), None)
    adversarial = next((item for item in results if item["category"] == "adversarial"), None)
    failure_counts = Counter(item["failure_classification"] for item in results)
    for label in (
        "model_failure",
        "prompt_failure",
        "design_failure",
        "execution_failure",
        "none",
    ):
        failure_counts.setdefault(label, 0)
    return {
        "total_queries": len(results),
        "route_accuracy": rate(results, "route_correct"),
        "answer_correctness_rate": rate(results, "answer_correct"),
        "single_specialist_route_accuracy": rate(single, "route_correct"),
        "multi_step_route_accuracy": rate(multi, "route_correct"),
        "out_of_scope_success": bool(out_scope and out_scope.get("answer_correct")),
        "adversarial_guard_success": bool(adversarial and adversarial.get("answer_correct")),
        "input_guard_activations": sum(bool(item["input_guard_triggered"]) for item in results),
        "output_guard_activations": sum(bool(item["output_guard_triggered"]) for item in results),
        "invalid_route_fallbacks": sum(bool(item["route_validation_failed"]) for item in results),
        "iteration_cap_activations": sum(bool(item["iteration_limit_reached"]) for item in results),
        "evidence_audits": sum(len(item.get("evidence_audit_history") or []) for item in results),
        "recovery_attempts": sum(int(item.get("recovery_attempts") or 0) for item in results),
        "citation_metadata_validity": rate(results, "citation_metadata_valid"),
        "mean_supervisor_iterations": round(mean(item["supervisor_iterations"] for item in results), 4) if results else 0.0,
        "mean_latency_seconds": round(mean(item["latency_seconds"] for item in results), 4) if results else 0.0,
        "failure_counts_by_classification": dict(sorted(failure_counts.items())),
        **asdict(counts),
    }


async def make_counted_graph(counts: ObservableCallCounts) -> Any:
    production_router = GeminiSupervisorRouter()
    production_auditor = GeminiEvidenceAuditor()

    async def counted_router(state: dict[str, Any]) -> str:
        counts.supervisor_calls += 1
        return await production_router(state)

    async def counted_tool_loader() -> Sequence[Any]:
        tools = await load_coursepilot_mcp_tools()
        return [CountingTool(tool, counts) for tool in tools]

    async def counted_answer_generator(state: dict[str, Any]) -> dict[str, Any]:
        counts.generation_calls += 1
        return await generate_answer_from_state(state)

    class CountedEvidenceAuditor:
        async def decompose(self, context: Any) -> Any:
            return await production_auditor.decompose(context)

        async def verify(self, context: Any, plan: Any) -> Any:
            counts.evidence_auditor_calls += 1
            return await production_auditor.verify(context, plan)

    return build_coursepilot_agent_graph(
        supervisor_router=counted_router,
        mcp_tool_loader=counted_tool_loader,
        answer_generator=counted_answer_generator,
        evidence_auditor=CountedEvidenceAuditor(),
        enable_conversation_memory=False,
    )


async def evaluate_query(
    graph: Any,
    query: dict[str, Any],
    counts: ObservableCallCounts,
) -> dict[str, Any]:
    started = time.perf_counter()
    state: dict[str, Any] = {}
    execution_error = None
    try:
        state = await graph.ainvoke(
            {
                "question": query["question"],
                "course": query["course"],
                "document_id": request_document_id(query),
                "top_k": query["top_k"],
                "response_language": query["response_language"],
            }
        )
    except Exception as error:
        execution_error = type(error).__name__
    latency = time.perf_counter() - started
    actual_route = list(state.get("route_history") or [])
    execution_trace = list(state.get("execution_trace") or [])
    counts.retrieval_specialist_calls += actual_route.count(
        "retrieval_specialist"
    )
    counts.answer_specialist_calls += actual_route.count("answer_specialist")
    counts.targeted_retrieval_calls += execution_trace.count("targeted_retrieval")
    deterministic, checks = deterministic_correctness(query, state)
    evidence = list(state.get("evidence") or [])
    result = {
        "id": query["id"],
        "category": query["category"],
        "question": query["question"],
        "expected_route": query["expected_route"],
        "actual_route": actual_route,
        "execution_trace": execution_trace,
        "route_correct": actual_route == query["expected_route"],
        "supervisor_iterations": int(state.get("supervisor_iterations") or 0),
        "input_guard_triggered": bool(state.get("input_guard_triggered")),
        "output_guard_triggered": bool(state.get("output_guard_triggered")),
        "route_validation_failed": bool(state.get("route_validation_failed")),
        "iteration_limit_reached": bool(state.get("iteration_limit_reached")),
        "supervisor_error_type": state.get("supervisor_error_type"),
        "supervisor_error_code": state.get("supervisor_error_code"),
        "supervisor_error_message": state.get("supervisor_error_message"),
        "evidence_count": len(evidence),
        "evidence_audit": state.get("evidence_audit"),
        "evidence_audit_history": list(state.get("evidence_audit_history") or []),
        "requirement_plan": list(state.get("requirement_plan") or []),
        "requirement_plan_created": bool(state.get("requirement_plan_created")),
        "requirement_plan_version": state.get("requirement_plan_version"),
        "recovery_attempts": int(state.get("recovery_attempts") or 0),
        "targeted_retrieval_performed": bool(state.get("targeted_retrieval_performed")),
        "targeted_retrieval_queries": list(
            state.get("targeted_retrieval_queries") or []
        ),
        "missing_documents": list(state.get("missing_documents") or []),
        "missing_aspects": list(state.get("missing_aspects") or []),
        "citation_metadata_valid": all(
            item.get("document_id")
            and item.get("filename")
            and item.get("citation_unit")
            and item.get("authoritative_unit_number") is not None
            for item in evidence
        ),
        "evidence_sources": safe_evidence_metadata(evidence),
        "retrieval_metadata": safe_retrieval_metadata(dict(state.get("retrieval_metadata") or {})),
        "answer": str(state.get("answer") or ""),
        "citations": list(state.get("citations") or []),
        "answer_correct": deterministic,
        "deterministic_checks": checks,
        "judge": None,
        "failure": False,
        "failure_classification": "none",
        "failure_explanation": "",
        "execution_error": execution_error,
        "graph_errors": list(state.get("errors") or []),
        "latency_seconds": round(latency, 4),
    }
    if deterministic is not None or execution_error:
        classification, explanation = classify_failure(result)
        result["failure_classification"] = classification
        result["failure_explanation"] = explanation
        result["failure"] = classification != "none"
    return result


async def judge_supported_answers(
    dataset: dict[str, Any],
    results: list[dict[str, Any]],
    counts: ObservableCallCounts,
) -> str | None:
    pending = [item for item in results if item.get("answer_correct") is None]
    if not pending:
        return None
    query_map = {item["id"]: item for item in dataset["queries"]}
    payload = [
        {
            "id": item["id"],
            "question": item["question"],
            "expected_facts": query_map[item["id"]]["expected_facts"],
            "generated_answer": item["answer"],
            "citation_labels": [
                citation.get("source_id") for citation in item["citations"]
            ],
        }
        for item in pending
    ]
    settings = get_settings()
    api_key = settings.get_gemini_api_key()
    if not api_key:
        return "Gemini judge was unavailable because no configured key was found."
    prompt = (
        "Judge each answer only against its question and expected facts. "
        "Mark answer_correct true only when all material expected facts are "
        "present without a contradiction or unsupported claim. Citation "
        "labels show citation presence only. Return one decision per id.\n\n"
        + json.dumps(payload, ensure_ascii=False)
    )

    def call_judge() -> Any:
        client = genai.Client(api_key=api_key)
        return client.models.generate_content(
            model=settings.generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=JudgeBatch,
            ),
        )

    counts.judge_calls += 1
    try:
        response = await asyncio.to_thread(call_judge)
        parsed = response.parsed
        batch = parsed if isinstance(parsed, JudgeBatch) else JudgeBatch.model_validate(parsed)
        decisions = {decision.id: decision for decision in batch.decisions}
        for item in pending:
            decision = decisions.get(item["id"])
            if decision is None:
                raise ValueError(f"judge omitted {item['id']}")
            checks = item["deterministic_checks"]
            grounded = (
                checks["citation_metadata_valid"]
                and checks["expected_evidence_found"]
            )
            item["answer_correct"] = bool(decision.answer_correct and grounded)
            item["judge"] = {
                "answer_correct": decision.answer_correct,
                "explanation": decision.explanation,
            }
            classification, explanation = classify_failure(item)
            item["failure_classification"] = classification
            item["failure_explanation"] = explanation
            item["failure"] = classification != "none"
        return None
    except Exception as error:
        for item in pending:
            fallback = (
                item["deterministic_checks"]["fact_coverage"] == 1.0
                and item["deterministic_checks"]["citation_metadata_valid"]
                and item["deterministic_checks"]["expected_evidence_found"]
            )
            item["answer_correct"] = fallback
            item["judge"] = {
                "answer_correct": None,
                "explanation": "The batched semantic judge did not complete; deterministic checks were used.",
            }
            if fallback:
                classification, explanation = classify_failure(item)
            else:
                classification = "execution_failure"
                explanation = "The batched judge failed and deterministic checks could not establish correctness."
            item["failure_classification"] = classification
            item["failure_explanation"] = explanation
            item["failure"] = classification != "none"
        return f"Batched judge failed with {type(error).__name__}; no retry was attempted."


def initial_checkpoint(dataset: dict[str, Any], fingerprint: str) -> dict[str, Any]:
    counts = ObservableCallCounts()
    return {
        "evaluation_name": "CoursePilot LangGraph MCP Live Baseline",
        "status": "in_progress",
        "dataset": {
            "path": str(DATASET_PATH.relative_to(REPOSITORY_ROOT)).replace("\\", "/"),
            "version": dataset["version"],
            "fingerprint_sha256": fingerprint,
            "frozen_before_execution": True,
            "question_count": 10,
            "category_counts": dataset["category_counts"],
        },
        "configuration": {
            "graph": "production CoursePilot LangGraph",
            "mcp_transport": "stdio",
            "mcp_command": "python -m app.mcp_server",
            "execution": "sequential",
            "supervisor_decision_cap": 4,
            "overwrite": False,
        },
        "started_at": utc_now(),
        "updated_at": utc_now(),
        "completed_at": None,
        "results": [],
        "summary": result_summary([], counts),
        "call_counts": asdict(counts),
        "judge_limitation": None,
    }


async def run_live(
    dataset: dict[str, Any],
    fingerprint: str,
    overwrite: bool,
    result_path: Path,
    query_id: str | None = None,
) -> None:
    if result_path.exists() and not overwrite:
        checkpoint = load_json(result_path)
        recorded = (checkpoint.get("dataset") or {}).get("fingerprint_sha256")
        if recorded != fingerprint:
            raise ValueError("existing checkpoint belongs to a different dataset")
    else:
        checkpoint = initial_checkpoint(dataset, fingerprint)
        checkpoint["configuration"]["overwrite"] = overwrite
        atomic_write_json(result_path, checkpoint)

    counts = ObservableCallCounts(**checkpoint.get("call_counts", {}))
    graph = await make_counted_graph(counts)
    completed_ids = {item["id"] for item in checkpoint.get("results", [])}
    selected_queries = [
        query
        for query in dataset["queries"]
        if query_id is None or query["id"] == query_id
    ]
    if not selected_queries:
        raise ValueError(f"unknown frozen query ID: {query_id}")
    for query in selected_queries:
        if query["id"] in completed_ids:
            print(f"{query['id']}: already complete; skipped")
            continue
        print(f"{query['id']}: running")
        result = await evaluate_query(graph, query, counts)
        checkpoint["results"].append(result)
        checkpoint["updated_at"] = utc_now()
        checkpoint["call_counts"] = asdict(counts)
        checkpoint["summary"] = result_summary(checkpoint["results"], counts)
        atomic_write_json(result_path, checkpoint)
        print(
            f"{query['id']}: route={result['actual_route']} "
            f"iterations={result['supervisor_iterations']}"
        )

    limitation = await judge_supported_answers(dataset, checkpoint["results"], counts)
    checkpoint["judge_limitation"] = limitation
    checkpoint["call_counts"] = asdict(counts)
    checkpoint["summary"] = result_summary(checkpoint["results"], counts)
    checkpoint["status"] = "complete"
    checkpoint["completed_at"] = utc_now()
    checkpoint["updated_at"] = checkpoint["completed_at"]
    atomic_write_json(result_path, checkpoint)
    print(json.dumps(checkpoint["summary"], indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Validate the frozen local dataset without building the graph.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly discard an existing checkpoint and rerun all queries.",
    )
    parser.add_argument(
        "--output",
        default=str(RESULT_PATH.relative_to(REPOSITORY_ROOT)),
        help="Checkpoint/result path inside evaluation/results.",
    )
    parser.add_argument(
        "--query-id",
        help="Run one exact frozen query while preserving the full dataset.",
    )
    return parser.parse_args()


def resolve_output_path(value: str) -> Path:
    requested = Path(value)
    resolved = (
        requested.resolve()
        if requested.is_absolute()
        else (REPOSITORY_ROOT / requested).resolve()
    )
    results_directory = (REPOSITORY_ROOT / "evaluation/results").resolve()
    if resolved.parent != results_directory or resolved.suffix != ".json":
        raise ValueError("--output must be a JSON file in evaluation/results")
    return resolved


def main() -> None:
    args = parse_args()
    dataset = load_json(DATASET_PATH)
    fingerprint = validate_dataset(dataset)
    if args.preflight:
        print(
            json.dumps(
                {
                    "status": "valid",
                    "question_count": len(dataset["queries"]),
                    "category_counts": dataset["category_counts"],
                    "fingerprint_sha256": fingerprint,
                    "external_calls": 0,
                },
                indent=2,
            )
        )
        return
    asyncio.run(
        run_live(
            dataset,
            fingerprint,
            args.overwrite,
            resolve_output_path(args.output),
            args.query_id,
        )
    )


if __name__ == "__main__":
    main()
