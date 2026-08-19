"""Frozen, evaluation-only Gemini/Groq comparison for the Signals exam generator."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import time
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Protocol

import httpx
from pydantic import ValidationError

from app.agents.exam_generator import ExamGenerationContext
from app.exam_contracts import CitationMetadata, Difficulty, ExamRequest, QuestionType
from app.exam_generation import (
    ExamGenerationTracker,
    ExamStructuredOutputError,
    GeminiStructuredExamGenerator,
    _part_repair_provider_prompt,
    _question_parts_provider_prompt,
)
from app.exam_parts_contracts import (
    BlueprintQuestionSpecificationV2,
    ExamBlueprintV2,
)
from app.exam_parts_validation import validate_parts_question_bundle
from app.exam_parts_wire import (
    ExamPartsWireNormalizationError,
    GeminiExamPartRepairWireV1,
    GeminiExamQuestionPartsWireV1,
    GeneratedQuestionPartsBundle,
    apply_part_repair_wire_v1,
    gemini_exam_part_repair_wire_v1_schema,
    gemini_exam_parts_wire_v1_schema,
    normalize_question_parts_wire_v1,
)
from app.exam_retrieval import ExamEvidenceBundle, ExamEvidenceUnit
from app.exam_similarity import load_private_signals_question_inventory
from app.exam_style_profiles import load_signals_style_profile
from app.core.config import get_settings


DATASET_SHA256 = "eeaae092b4575f44aff1e234489ffdaae780cce076a80a0e8dd71ef48bef8370"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "openai/gpt-oss-120b"
GEMINI_MODEL = "gemini-3.5-flash-lite"
GROQ_TPM_LIMIT = 8_000


class ComparisonError(RuntimeError):
    """Sanitized comparison failure."""

    def __init__(
        self,
        category: str,
        *,
        retryable: bool = False,
        retry_after: float | None = None,
        calls: int = 0,
        technical_retries: int = 0,
        usage: "ProviderUsage | None" = None,
        latency_ms: float = 0.0,
        diagnostic: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(category)
        self.category = category
        self.retryable = retryable
        self.retry_after = retry_after
        self.calls = calls
        self.technical_retries = technical_retries
        self.usage = usage or ProviderUsage()
        self.latency_ms = latency_ms
        self.diagnostic = dict(diagnostic or {})


@dataclass(frozen=True)
class ProviderUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


@dataclass(frozen=True)
class ProviderResult:
    bundle: GeneratedQuestionPartsBundle
    latency_ms: float
    usage: ProviderUsage
    calls: int
    technical_retries: int


class QuestionProvider(Protocol):
    name: str
    model: str

    def generate(
        self,
        context: ExamGenerationContext,
        specification: BlueprintQuestionSpecificationV2,
        instruction: str,
    ) -> ProviderResult: ...

    def repair(
        self,
        context: ExamGenerationContext,
        specification: BlueprintQuestionSpecificationV2,
        previous: GeneratedQuestionPartsBundle,
        *,
        part_key: str,
        validation_code: str,
        validation_field: str | None,
    ) -> ProviderResult: ...


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen_dataset(path: Path) -> dict[str, Any]:
    if sha256_file(path) != DATASET_SHA256:
        raise ComparisonError("dataset_hash_mismatch")
    value = json.loads(path.read_text(encoding="utf-8"))
    if value.get("frozen_before_provider_execution") is not True or len(value.get("cases", [])) != 6:
        raise ComparisonError("invalid_frozen_dataset")
    if sum(item["blueprint"]["marks"] for item in value["cases"]) != 100:
        raise ComparisonError("invalid_blueprint_marks")
    return value


def load_frozen_evidence(dataset: dict[str, Any], *, chunks_root: Path) -> ExamEvidenceBundle:
    units: dict[str, ExamEvidenceUnit] = {}
    for item in dataset["evidence"]:
        artifact = chunks_root / f"{item['document_id']}.json"
        payload = json.loads(artifact.read_text(encoding="utf-8"))
        matches = [
            row for row in payload.get("chunks", [])
            if str(row.get("unit_number", row.get("page_number"))) == str(item["unit_number"])
            and row.get("citation_unit") == item["citation_unit"]
        ]
        if len(matches) != 1:
            raise ComparisonError("evidence_unit_mismatch")
        row = matches[0]
        if (
            payload.get("filename") != item["filename"]
            or hashlib.sha256(row["text"].encode("utf-8")).hexdigest() != item["content_sha256"]
        ):
            raise ComparisonError("evidence_hash_mismatch")
        citation = CitationMetadata(
            source_id=item["source_id"],
            course="Signals and Systems",
            document_id=item["document_id"],
            filename=item["filename"],
            citation_unit=item["citation_unit"],
            unit_number=item["unit_number"],
            page_number=item["unit_number"] if item["citation_unit"] == "page" else None,
        )
        units[item["source_id"]] = ExamEvidenceUnit(
            citation=citation,
            text=row["text"],
            topic="frozen_provider_comparison",
        )
    return ExamEvidenceBundle(
        units=units,
        topic_source_ids={"frozen_provider_comparison": tuple(units)},
        retrieval_calls=0,
        retrieved_results=len(units),
        latency_ms=0.0,
    )


def build_context(dataset: dict[str, Any], evidence: ExamEvidenceBundle) -> ExamGenerationContext:
    specs = [BlueprintQuestionSpecificationV2.model_validate(item["blueprint"]) for item in dataset["cases"]]
    request = ExamRequest(
        course="Signals and Systems",
        topics=[spec.topic for spec in specs],
        question_count=6,
        difficulty=Difficulty.MIXED,
        question_types=[QuestionType.CONCEPTUAL, QuestionType.CALCULATION, QuestionType.DERIVATION, QuestionType.MCQ],
        duration_minutes=120,
        total_marks=100,
        past_exam_style=True,
        assignment_style=True,
    )
    blueprint = ExamBlueprintV2(
        exam_id="provider-comparison-v1",
        topics=request.topics,
        duration_minutes=request.duration_minutes,
        total_marks=100,
        question_specs=specs,
    )
    return ExamGenerationContext(
        exam_id=blueprint.exam_id,
        request=request,
        style_profile=load_signals_style_profile(),
        evidence=evidence,
        blueprint=blueprint,
        tracker=ExamGenerationTracker(),
    )


class GeminiComparisonProvider:
    """Thin evaluation seam over the unchanged production Gemini adapter."""

    name = "gemini"
    model = GEMINI_MODEL

    def __init__(self, adapter: GeminiStructuredExamGenerator | None = None) -> None:
        self.adapter = adapter or GeminiStructuredExamGenerator()

    def generate(self, context: ExamGenerationContext, specification: BlueprintQuestionSpecificationV2, instruction: str) -> ProviderResult:
        before = _tracker_snapshot(context.tracker)
        try:
            attempt = self.adapter._request_question_parts(
                context, specification, mode="primary", instruction=instruction
            )
        except ExamStructuredOutputError as error:
            after = _tracker_snapshot(context.tracker)
            raise ComparisonError(
                error.diagnostic.failure_category.value,
                retryable=error.diagnostic.retryable,
                calls=after[0] - before[0],
                technical_retries=after[1] - before[1],
                usage=ProviderUsage(after[2] - before[2], after[3] - before[3], (after[2] - before[2]) + (after[3] - before[3])),
                latency_ms=after[4] - before[4],
                diagnostic=error.diagnostic.model_dump(mode="json", exclude_none=True),
            ) from None
        return _gemini_result(attempt.bundle, context.tracker, before)

    def repair(self, context: ExamGenerationContext, specification: BlueprintQuestionSpecificationV2, previous: GeneratedQuestionPartsBundle, *, part_key: str, validation_code: str, validation_field: str | None) -> ProviderResult:
        before = _tracker_snapshot(context.tracker)
        try:
            attempt = self.adapter._request_part_repair(
                context,
                specification,
                previous,
                part_key=part_key,
                validation_code=validation_code,
                validation_field=validation_field,
            )
        except ExamStructuredOutputError as error:
            after = _tracker_snapshot(context.tracker)
            raise ComparisonError(
                error.diagnostic.failure_category.value,
                retryable=False,
                calls=after[0] - before[0],
                technical_retries=after[1] - before[1],
                usage=ProviderUsage(after[2] - before[2], after[3] - before[3], (after[2] - before[2]) + (after[3] - before[3])),
                latency_ms=after[4] - before[4],
                diagnostic=error.diagnostic.model_dump(mode="json", exclude_none=True),
            ) from None
        return _gemini_result(attempt.bundle, context.tracker, before)


def _tracker_snapshot(tracker: ExamGenerationTracker) -> tuple[int, int, int, int, float]:
    return tracker.requests, tracker.technical_retries, tracker.prompt_tokens, tracker.completion_tokens, tracker.latency_ms


def _gemini_result(bundle: GeneratedQuestionPartsBundle, tracker: ExamGenerationTracker, before: tuple[int, int, int, int, float]) -> ProviderResult:
    requests, retries, prompt, completion, latency = before
    prompt_delta = tracker.prompt_tokens - prompt
    completion_delta = tracker.completion_tokens - completion
    return ProviderResult(
        bundle=bundle,
        latency_ms=tracker.latency_ms - latency,
        usage=ProviderUsage(prompt_delta, completion_delta, prompt_delta + completion_delta),
        calls=tracker.requests - requests,
        technical_retries=tracker.technical_retries - retries,
    )


def groq_strict_schema(schema: dict[str, Any]) -> dict[str, Any]:
    value = deepcopy(schema)
    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object":
                node["additionalProperties"] = False
            for child in node.values():
                visit(child)
        elif isinstance(node, list):
            for child in node:
                visit(child)
    visit(value)
    return value


class GroqTokenPacer:
    """Conservative sliding-window limiter for the documented 8k-token free tier."""

    def __init__(self, *, limit: int = GROQ_TPM_LIMIT, clock: Callable[[], float] = time.monotonic, sleeper: Callable[[float], None] = time.sleep) -> None:
        self.limit = limit
        self.clock = clock
        self.sleeper = sleeper
        self._reservations: list[tuple[float, int]] = []

    def reserve(self, token_budget: int) -> None:
        token_budget = min(max(token_budget, 1), self.limit)
        while True:
            now = self.clock()
            self._reservations = [(stamp, tokens) for stamp, tokens in self._reservations if now - stamp < 60.0]
            if sum(tokens for _, tokens in self._reservations) + token_budget <= self.limit:
                self._reservations.append((now, token_budget))
                return
            wait = max(0.01, 60.0 - (now - self._reservations[0][0]))
            self.sleeper(wait)


class GroqComparisonProvider:
    name = "groq"
    model = GROQ_MODEL

    def __init__(self, *, api_key: str, client: Any | None = None, pacer: GroqTokenPacer | None = None, sleeper: Callable[[float], None] = time.sleep) -> None:
        if not api_key:
            raise ComparisonError("missing_groq_api_key")
        self.api_key = api_key
        self.client = client or httpx.Client(timeout=httpx.Timeout(90.0, connect=15.0))
        self.pacer = pacer or GroqTokenPacer()
        self.sleeper = sleeper

    def generate(self, context: ExamGenerationContext, specification: BlueprintQuestionSpecificationV2, instruction: str) -> ProviderResult:
        prompt = _question_parts_provider_prompt(context, specification, instruction=instruction, previous=None)
        return self._call(prompt, gemini_exam_parts_wire_v1_schema(), GeminiExamQuestionPartsWireV1, lambda wire: normalize_question_parts_wire_v1(context, specification, wire), "exam_question_parts")

    def repair(self, context: ExamGenerationContext, specification: BlueprintQuestionSpecificationV2, previous: GeneratedQuestionPartsBundle, *, part_key: str, validation_code: str, validation_field: str | None) -> ProviderResult:
        prompt = _part_repair_provider_prompt(context, specification, previous, part_key=part_key, validation_code=validation_code, validation_field=validation_field)
        return self._call(prompt, gemini_exam_part_repair_wire_v1_schema(), GeminiExamPartRepairWireV1, lambda wire: apply_part_repair_wire_v1(context, specification, previous, part_key, wire), "exam_part_repair")

    def _call(self, prompt: str, schema: dict[str, Any], wire_model: Any, normalize: Callable[[Any], GeneratedQuestionPartsBundle], schema_name: str) -> ProviderResult:
        estimated = min(GROQ_TPM_LIMIT, max(1800, math.ceil(len(prompt) / 4) + 1200))
        calls = retries = 0
        total_latency = 0.0
        for attempt in range(2):
            self.pacer.reserve(estimated)
            calls += 1
            started = time.perf_counter()
            try:
                response = self.client.post(
                    GROQ_URL,
                    headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
                    json={
                        "model": self.model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": 0,
                        "reasoning_effort": "low",
                        "response_format": {"type": "json_schema", "json_schema": {"name": schema_name, "strict": True, "schema": groq_strict_schema(schema)}},
                    },
                )
                elapsed = (time.perf_counter() - started) * 1000
                total_latency += elapsed
            except httpx.HTTPError:
                if attempt == 0:
                    retries += 1
                    continue
                raise ComparisonError("provider_transport_failure", calls=calls, technical_retries=retries, latency_ms=total_latency) from None
            if response.status_code == 429 or response.status_code >= 500:
                if attempt == 0:
                    retries += 1
                    delay = _retry_after_seconds(response.headers.get("Retry-After"))
                    self.sleeper(delay)
                    continue
                category = "provider_rate_limit" if response.status_code == 429 else "provider_server_failure"
                raise ComparisonError(category, calls=calls, technical_retries=retries, latency_ms=total_latency)
            if response.status_code >= 400:
                category = "provider_auth_failure" if response.status_code in {401, 403} else "provider_request_rejected"
                raise ComparisonError(category, calls=calls, technical_retries=retries, latency_ms=total_latency)
            try:
                payload = response.json()
                content = payload["choices"][0]["message"]["content"]
                wire = wire_model.model_validate(json.loads(content))
                bundle = normalize(wire)
                usage_raw = payload.get("usage") or {}
                usage = ProviderUsage(
                    int(usage_raw.get("prompt_tokens") or 0),
                    int(usage_raw.get("completion_tokens") or 0),
                    int(usage_raw.get("total_tokens") or 0),
                )
            except (KeyError, TypeError, ValueError, json.JSONDecodeError, ValidationError, ExamPartsWireNormalizationError):
                raise ComparisonError("provider_schema_validation_failure", calls=calls, technical_retries=retries, latency_ms=total_latency) from None
            return ProviderResult(bundle, total_latency, usage, calls, retries)
        raise AssertionError("bounded Groq loop exhausted")


def _retry_after_seconds(value: str | None) -> float:
    try:
        return min(max(float(value or 1.0), 0.0), 60.0)
    except ValueError:
        return 1.0


def evaluate_provider(dataset: dict[str, Any], provider: QuestionProvider, evidence: ExamEvidenceBundle) -> dict[str, Any]:
    context = build_context(dataset, evidence)
    inventory = load_private_signals_question_inventory()
    rows: list[dict[str, Any]] = []
    for case in dataset["cases"]:
        spec = BlueprintQuestionSpecificationV2.model_validate(case["blueprint"])
        row: dict[str, Any] = {
            "case_id": case["case_id"], "provider": provider.name, "model": provider.model,
            "first_attempt_strict_valid": False, "final_strict_valid": False,
            "semantic_or_part_repairs": 0, "technical_retries": 0, "provider_calls": 0,
            "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0,
            "latency_ms": 0.0, "failure_category": None, "failure_stage": None,
            "validation_code": None, "validation_field": None, "partial_artifact_persisted": False,
            "normalized_question": None, "academic_review": {"status": "pending"},
        }
        try:
            primary = provider.generate(context, spec, case["generation_brief"])
            _accumulate_row(row, primary)
            bundle = primary.bundle
            validation = validate_parts_question_bundle(spec, bundle, allowed_evidence=evidence.citations)
            row["first_attempt_strict_valid"] = validation.valid
            if not validation.valid:
                issue = validation.issues[0]
                part_key = _part_key_from_issue(spec, issue.field)
                if part_key is None:
                    row.update(failure_category="canonical_validation_failure", failure_stage="canonical_validation", validation_code=issue.code, validation_field=issue.field)
                    rows.append(row)
                    continue
                repair = provider.repair(context, spec, bundle, part_key=part_key, validation_code=issue.code, validation_field=issue.field)
                _accumulate_row(row, repair)
                row["semantic_or_part_repairs"] = 1
                bundle = repair.bundle
                validation = validate_parts_question_bundle(spec, bundle, allowed_evidence=evidence.citations)
            if not validation.valid:
                issue = validation.issues[0]
                row.update(failure_category="canonical_validation_failure", failure_stage="canonical_validation", validation_code=issue.code, validation_field=issue.field)
                rows.append(row)
                continue
            combined = " ".join([bundle.question.shared_stem, *[part.prompt for part in bundle.question.parts]])
            similarity = inventory.compare(combined)
            row["similarity"] = similarity.model_dump(mode="json")
            if not similarity.accepted:
                row.update(failure_category="historical_similarity_rejection", failure_stage="similarity_validation", validation_code=similarity.category)
                rows.append(row)
                continue
            row["final_strict_valid"] = True
            row["normalized_question"] = {
                "question": bundle.question.model_dump(mode="json"),
                "solution": bundle.solution.model_dump(mode="json"),
            }
        except ComparisonError as error:
            row.update(failure_category=error.category, failure_stage="provider_boundary")
        rows.append(row)
    return {"provider": provider.name, "model": provider.model, "rows": rows, "metrics": aggregate_metrics(rows)}


def _part_key_from_issue(spec: BlueprintQuestionSpecificationV2, field: str | None) -> str | None:
    for part in spec.parts:
        if field and field.startswith(part.part_key):
            return part.part_key
    return spec.parts[0].part_key if len(spec.parts) == 1 else None


def _accumulate_row(row: dict[str, Any], result: ProviderResult) -> None:
    row["provider_calls"] += result.calls
    row["technical_retries"] += result.technical_retries
    row["prompt_tokens"] += result.usage.prompt_tokens
    row["completion_tokens"] += result.usage.completion_tokens
    row["total_tokens"] += result.usage.total_tokens
    row["latency_ms"] = round(row["latency_ms"] + result.latency_ms, 3)


def aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    latencies = [float(row["latency_ms"]) for row in rows]
    def rate(key: str) -> float:
        return round(sum(bool(row.get(key)) for row in rows) / count, 4) if count else 0.0
    return {
        "question_count": count,
        "first_attempt_strict_valid_rate": rate("first_attempt_strict_valid"),
        "final_strict_valid_rate": rate("final_strict_valid"),
        "provider_failure_rate": round(sum(row.get("failure_stage") == "provider_boundary" for row in rows) / count, 4) if count else 0.0,
        "technical_retry_rate": round(sum(row["technical_retries"] > 0 for row in rows) / count, 4) if count else 0.0,
        "semantic_or_part_repair_rate": round(sum(row["semantic_or_part_repairs"] > 0 for row in rows) / count, 4) if count else 0.0,
        "provider_calls": sum(row["provider_calls"] for row in rows),
        "technical_retries": sum(row["technical_retries"] for row in rows),
        "semantic_or_part_repairs": sum(row["semantic_or_part_repairs"] for row in rows),
        "prompt_tokens": sum(row["prompt_tokens"] for row in rows),
        "completion_tokens": sum(row["completion_tokens"] for row in rows),
        "total_tokens": sum(row["total_tokens"] for row in rows),
        "mean_latency_ms": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "median_latency_ms": round(statistics.median(latencies), 3) if latencies else 0.0,
        "p95_latency_ms": round(_percentile(latencies, 0.95), 3) if latencies else 0.0,
    }


def _percentile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = (len(ordered) - 1) * q
    lower = math.floor(position); upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def atomic_write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def run_comparison(dataset_path: Path, output_path: Path, *, chunks_root: Path = Path("data/corpus_v2_staging/chunks")) -> dict[str, Any]:
    if output_path.exists():
        raise ComparisonError("output_already_exists")
    configured_key = get_settings().groq_api_key
    groq_key = configured_key.get_secret_value() if configured_key is not None else ""
    if not groq_key:
        raise ComparisonError("missing_groq_api_key")
    dataset = load_frozen_dataset(dataset_path)
    evidence = load_frozen_evidence(dataset, chunks_root=chunks_root)
    results = {
        "schema_version": "1.0",
        "comparison_id": dataset["comparison_id"],
        "dataset_sha256": DATASET_SHA256,
        "production_provider_changed": False,
        "exam_generator_enabled_changed": False,
        "providers": [],
    }
    for provider in (GeminiComparisonProvider(), GroqComparisonProvider(api_key=groq_key)):
        results["providers"].append(evaluate_provider(dataset, provider, evidence))
        atomic_write_json(output_path, results)
    return results
