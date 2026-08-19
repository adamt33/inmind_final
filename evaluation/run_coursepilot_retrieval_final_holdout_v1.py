"""Execute and score CoursePilot's one-time Retrieval Final Holdout V1."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Awaitable, Callable, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import get_settings
from app.mcp_server import retrieve_course_evidence
from app.qdrant_connection import create_qdrant_client
from evaluation.coursepilot_retrieval_final_holdout_v1 import (
    FINAL_K,
    SCHEMA_VERSION,
    FinalHoldoutValidationError,
    build_blind_packet,
    canonical_unit_id,
    score_holdout,
    validate_population,
)
from evaluation.run_hybrid_bm25_v1 import collection_fingerprint
from evaluation.validate_coursepilot_retrieval_final_holdout_v1 import (
    validate_frozen_files,
)


DATASET = ROOT / "evaluation/datasets/coursepilot_retrieval_final_holdout_v1.json"
FREEZE = ROOT / "evaluation/results/coursepilot_retrieval_final_holdout_v1_freeze.json"
RESULTS = ROOT / "evaluation/results"
CONFIGURATION = RESULTS / "coursepilot_retrieval_final_holdout_v1_configuration.json"
CHECKPOINT = RESULTS / "coursepilot_retrieval_final_holdout_v1_retrieval_checkpoint.json"
BLIND_PACKET = RESULTS / "coursepilot_retrieval_final_holdout_v1_blind_context_review.json"
LABELS = RESULTS / "coursepilot_retrieval_final_holdout_v1_contextual_relevance_labels.json"
METRICS = RESULTS / "coursepilot_retrieval_final_holdout_v1_metrics.json"
FINAL = RESULTS / "coursepilot_retrieval_final_holdout_v1_final.json"

DATASET_SHA256 = "d937382f3dea73f3750a393189e9b4d3b000f9fb01e5b9a22d4c729534ad671e"
FREEZE_SHA256 = "4d2387df26b739c826d3a389d61d07c9be7fe51b846e3ec2e5db00f645b5c500"
NOMIC_COLLECTION = "coursepilot_corpus_v2_nomic"
ARABIC_COLLECTION = "coursepilot_corpus_v2_arabic_bge_m3"
NOMIC_MODEL = "nomic-embed-text:latest"
ARABIC_MODEL = "bge-m3:latest"

PRODUCTION_FILES = (
    ROOT / "app/core/config.py",
    ROOT / "app/document_routing.py",
    ROOT / "app/mcp_server.py",
    ROOT / "app/vector_store.py",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as stream:
            json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)


def production_hashes() -> dict[str, str]:
    return {
        path.relative_to(ROOT).as_posix(): sha256_file(path)
        for path in PRODUCTION_FILES
    }


def safe_collection_fingerprints(settings: Any) -> dict[str, dict[str, Any]]:
    client = create_qdrant_client(
        path=settings.qdrant_path,
        url=settings.qdrant_url,
        timeout_seconds=settings.qdrant_timeout_seconds,
    )
    try:
        values = {
            name: collection_fingerprint(client, name)
            for name in (NOMIC_COLLECTION, ARABIC_COLLECTION)
        }
    finally:
        client.close()
    return {
        name: {
            key: value
            for key, value in fingerprint.items()
            if key != "canonical_unit_ids"
        }
        for name, fingerprint in values.items()
    }


def validate_runtime(settings: Any) -> None:
    if sha256_file(DATASET) != DATASET_SHA256 or sha256_file(FREEZE) != FREEZE_SHA256:
        raise FinalHoldoutValidationError("sealed final-holdout hash mismatch")
    validation = validate_frozen_files()
    if validation.get("status") != "pass" or validation.get("questions") != 60:
        raise FinalHoldoutValidationError("sealed final holdout failed validation")
    if settings.qdrant_collection != NOMIC_COLLECTION:
        raise FinalHoldoutValidationError("production Nomic collection changed")
    if settings.ollama_embed_model != NOMIC_MODEL:
        raise FinalHoldoutValidationError("production Nomic model changed")
    if not settings.arabic_bge_m3_enabled:
        raise FinalHoldoutValidationError("Arabic BGE-M3 route is disabled")
    if settings.arabic_bge_m3_collection != ARABIC_COLLECTION:
        raise FinalHoldoutValidationError("Arabic BGE-M3 collection changed")
    if settings.bge_embed_model != ARABIC_MODEL:
        raise FinalHoldoutValidationError("Arabic BGE-M3 model changed")
    if settings.retrieval_top_k != FINAL_K:
        raise FinalHoldoutValidationError("production retrieval Top-K changed")
    if settings.multi_query_retrieval_enabled:
        raise FinalHoldoutValidationError("rejected multi-query retrieval is enabled")
    if settings.visual_parent_child_enabled:
        raise FinalHoldoutValidationError("experimental visual parent-child route is enabled")


def frozen_configuration(
    dataset: Mapping[str, Any],
    settings: Any,
    qdrant_before: Mapping[str, Any],
    production_before: Mapping[str, str],
) -> dict[str, Any]:
    cases = validate_population(dataset)
    return {
        "schema_version": f"{SCHEMA_VERSION}-configuration",
        "evaluation_role": "one-time untouched final retrieval holdout",
        "dataset_sha256": DATASET_SHA256,
        "freeze_sha256": FREEZE_SHA256,
        "question_count": len(cases),
        "retrieval_contract": {
            "boundary": "production MCP retrieve_course_evidence implementation",
            "top_k": FINAL_K,
            "single_course_filter": "frozen primary course",
            "cross_course_filter": None,
            "non_arabic": {
                "model": NOMIC_MODEL,
                "collection": NOMIC_COLLECTION,
                "query_prefix": "search_query: ",
            },
            "arabic_course": {
                "model": ARABIC_MODEL,
                "collection": ARABIC_COLLECTION,
                "query_prefix": "",
            },
            "multi_query": False,
            "reranker": None,
            "parent_neighbor": False,
            "bm25": False,
        },
        "metric_policy": dataset["frozen_metric_policy"],
        "metric_policy_sha256": sha256_json(dataset["frozen_metric_policy"]),
        "qdrant_before": qdrant_before,
        "production_source_sha256_before": production_before,
        "no_post_result_tuning": True,
    }


def safe_result(result: Mapping[str, Any]) -> dict[str, Any]:
    evidence = []
    for item in result.get("evidence") or []:
        safe = dict(item)
        safe["canonical_unit_id"] = canonical_unit_id(item)
        safe["citation_valid"] = bool(
            item.get("document_id")
            and item.get("filename")
            and item.get("citation_unit")
            and item.get("authoritative_unit_number")
        )
        evidence.append(safe)
    return {
        "status": "success",
        "result_count": len(evidence),
        "routing": dict(result.get("routing") or {}),
        "evidence": evidence,
        "latency_ms": float((result.get("routing") or {}).get("latency_ms") or 0),
    }


def prepare_interrupted_resume(checkpoint: dict[str, Any]) -> list[str]:
    """Permit one transparent retry only when no result was persisted."""

    completed = checkpoint.setdefault("completed_cases", {})
    pending = [
        query_id
        for query_id, row in completed.items()
        if row.get("status") == "pending_call_started"
    ]
    if not pending:
        return []
    if int(checkpoint.get("technical_resume_retry_count", 0)) != 0:
        for query_id in pending:
            completed[query_id].update(
                {
                    "status": "failed",
                    "failure_category": "interrupted_twice_no_further_retry",
                    "result_count": 0,
                    "routing": {},
                    "evidence": [],
                    "latency_ms": 0.0,
                }
            )
        return []
    checkpoint["technical_resume_retry_count"] = len(pending)
    checkpoint["technical_resume_query_ids"] = sorted(pending)
    for query_id in pending:
        del completed[query_id]
    return pending


async def execute_retrieval(
    *,
    cases: Sequence[Mapping[str, Any]],
    checkpoint: dict[str, Any],
    retrieve: Callable[..., Awaitable[Mapping[str, Any]]],
    save: Callable[[dict[str, Any]], None],
) -> None:
    completed = checkpoint.setdefault("completed_cases", {})
    for case in cases:
        query_id = str(case["query_id"])
        existing = completed.get(query_id)
        if existing is not None:
            if existing.get("question_sha256") != hashlib.sha256(
                str(case["question"]).encode("utf-8")
            ).hexdigest():
                raise FinalHoldoutValidationError(f"resume mismatch for {query_id}")
            continue
        question_sha = hashlib.sha256(str(case["question"]).encode("utf-8")).hexdigest()
        completed[query_id] = {
            "status": "pending_call_started",
            "question_sha256": question_sha,
        }
        checkpoint["retrieval_attempt_count"] = int(
            checkpoint.get("retrieval_attempt_count", 0)
        ) + 1
        checkpoint["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        save(checkpoint)
        course = None if case["cross_course"] else str(case["primary_course"])
        try:
            result = await retrieve(
                question=str(case["question"]),
                course=course,
                top_k=FINAL_K,
            )
            completed[query_id] = {
                "question_sha256": question_sha,
                "course_filter": course,
                "technical_resume_retry": query_id
                in set(checkpoint.get("technical_resume_query_ids") or []),
                **safe_result(result),
            }
        except Exception as error:
            completed[query_id] = {
                "status": "failed",
                "question_sha256": question_sha,
                "course_filter": course,
                "failure_category": type(error).__name__,
                "result_count": 0,
                "routing": {},
                "evidence": [],
                "latency_ms": 0.0,
            }
        checkpoint["updated_at_utc"] = datetime.now(timezone.utc).isoformat()
        save(checkpoint)
        print(f"retrieved {len(completed)}/{len(cases)} {query_id}", flush=True)


def load_or_create_configuration(
    dataset: Mapping[str, Any], settings: Any
) -> tuple[dict[str, Any], str]:
    production_before = production_hashes()
    qdrant_before = safe_collection_fingerprints(settings)
    configuration = frozen_configuration(
        dataset, settings, qdrant_before, production_before
    )
    config_hash = sha256_json(configuration)
    if CONFIGURATION.exists():
        if sha256_json(read_json(CONFIGURATION)) != config_hash:
            raise FinalHoldoutValidationError("existing final configuration mismatch")
    else:
        atomic_json(CONFIGURATION, configuration)
    return configuration, config_hash


async def run_retrieval(resume: bool) -> int:
    settings = get_settings()
    validate_runtime(settings)
    dataset = read_json(DATASET)
    cases = validate_population(dataset)
    configuration, config_hash = load_or_create_configuration(dataset, settings)
    if CHECKPOINT.exists():
        if not resume:
            raise FinalHoldoutValidationError(
                "final retrieval checkpoint already exists; use --resume only for this same run"
            )
        checkpoint = read_json(CHECKPOINT)
        if checkpoint.get("configuration_sha256") != config_hash:
            raise FinalHoldoutValidationError("final retrieval checkpoint mismatch")
        prepare_interrupted_resume(checkpoint)
    else:
        checkpoint = {
            "schema_version": f"{SCHEMA_VERSION}-retrieval-checkpoint",
            "configuration_sha256": config_hash,
            "retrieval_attempt_count": 0,
            "completed_cases": {},
        }
        atomic_json(CHECKPOINT, checkpoint)
    await execute_retrieval(
        cases=cases,
        checkpoint=checkpoint,
        retrieve=retrieve_course_evidence,
        save=lambda value: atomic_json(CHECKPOINT, value),
    )
    qdrant_after = safe_collection_fingerprints(settings)
    production_after = production_hashes()
    checkpoint["qdrant_after"] = qdrant_after
    checkpoint["production_source_sha256_after"] = production_after
    checkpoint["qdrant_unchanged"] = qdrant_after == configuration["qdrant_before"]
    checkpoint["production_sources_unchanged"] = (
        production_after == configuration["production_source_sha256_before"]
    )
    checkpoint["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    atomic_json(CHECKPOINT, checkpoint)
    packet = build_blind_packet(dataset, checkpoint)
    atomic_json(BLIND_PACKET, packet)
    print(
        json.dumps(
            {
                "status": "retrieval_complete",
                "attempts": checkpoint["retrieval_attempt_count"],
                "success": sum(
                    row.get("status") == "success"
                    for row in checkpoint["completed_cases"].values()
                ),
                "blind_packet": BLIND_PACKET.relative_to(ROOT).as_posix(),
            },
            indent=2,
        )
    )
    return 0


def score() -> int:
    settings = get_settings()
    validate_runtime(settings)
    for path in (CONFIGURATION, CHECKPOINT, BLIND_PACKET, LABELS):
        if not path.is_file():
            raise FinalHoldoutValidationError(f"missing required artifact: {path.name}")
    dataset = read_json(DATASET)
    checkpoint = read_json(CHECKPOINT)
    packet = read_json(BLIND_PACKET)
    labels = read_json(LABELS)
    metrics = score_holdout(dataset, checkpoint, packet, labels)
    atomic_json(METRICS, metrics)
    qdrant_after_scoring = safe_collection_fingerprints(settings)
    production_after = production_hashes()
    configuration = read_json(CONFIGURATION)
    preservation = {
        "dataset_sha256_unchanged": sha256_file(DATASET) == DATASET_SHA256,
        "freeze_sha256_unchanged": sha256_file(FREEZE) == FREEZE_SHA256,
        "qdrant_unchanged": qdrant_after_scoring == configuration["qdrant_before"],
        "production_sources_unchanged": production_after
        == configuration["production_source_sha256_before"],
    }
    final = {
        "schema_version": f"{SCHEMA_VERSION}-final",
        "status": "completed" if all(preservation.values()) else "invalid_preservation_failure",
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "headline_metric": metrics["headline_metric"],
        "overall": metrics["overall"],
        "route_counts": metrics["route_counts"],
        "retrieval_attempt_count": checkpoint["retrieval_attempt_count"],
        "technical_resume_retry_count": checkpoint.get(
            "technical_resume_retry_count", 0
        ),
        "contextual_judgment_count": sum(
            len(row.get("decisions") or []) for row in labels.get("cases") or []
        ),
        "judge": "Codex, blinded to rank, score, and configuration identity",
        "external_judge_calls": 0,
        "preservation": preservation,
        "artifacts": {
            path.relative_to(ROOT).as_posix(): sha256_file(path)
            for path in (CONFIGURATION, CHECKPOINT, BLIND_PACKET, LABELS, METRICS)
        },
    }
    atomic_json(FINAL, final)
    print(json.dumps(final, ensure_ascii=False, indent=2))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--execute-retrieval", action="store_true")
    action.add_argument("--score", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    if args.execute_retrieval:
        return asyncio.run(run_retrieval(args.resume))
    if args.resume:
        raise FinalHoldoutValidationError("--resume is valid only for retrieval")
    return score()


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except FinalHoldoutValidationError as error:
        print(f"validation_error: {error}", file=sys.stderr)
        raise SystemExit(2) from None
