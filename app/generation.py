import json
import time
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, ConfigDict, Field

from app.academic_generation_provider import (
    TerraGenerationOutputV1,
    TerraLanguageRepairOutputV1,
    generate_structured_academic_content,
)
from app.core.config import Settings
from app.document_routing import (
    ARABIC_NARRATIVE_STRATEGY,
    SINGLE_CORPUS_STRATEGY,
    VISUAL_PARENT_CHILD_STRATEGY,
    retrieve_active_documents,
)
from app.language_control import (
    ResponseLanguageOverride,
    abstention_answer,
    answer_matches_target_language,
    determine_response_language,
    target_language_instruction,
)
from app.signals_rule_application import (
    SIGNALS_COURSE,
    SIGNALS_RULE_ROUTE_VERSION,
)

ABSTENTION_ANSWER = "I cannot answer this from the provided course materials."
BASELINE_PROMPT_VERSION = "baseline-grounded-v1"
STRUCTURED_PROMPT_VERSION = "structured-evidence-planning-v1"
BASELINE_PROMPT_INSTRUCTIONS = (
    "Use only the supplied document context. Do not use outside knowledge. "
    "Answer clearly in approximately 2-6 sentences unless the question "
    "requires a short list. Respond in the same language or languages as "
    "the question. Do not mention information unsupported by the supplied "
    "context. If the context is insufficient, set answerable to false. "
    "Return only the structured output."
)
STRUCTURED_PROMPT_INSTRUCTIONS = (
    "Use only the supplied document context. Do not use outside knowledge. "
    "Return only the requested structured JSON. First create a concise "
    "coverage checklist containing every independently requested aspect of "
    "the question. Each checklist item must contain only a short aspect, "
    "whether it is supported, the supported fact when available, and "
    "supporting source identifiers. This checklist is an evidence-planning "
    "artifact, not a reasoning trace. Then list every supported answer claim "
    "and its source identifiers. Construct the final answer from those "
    "supported claims only and cover every supported aspect, not only the "
    "easiest one. If some requested parts are unsupported, answer the "
    "supported portion and clearly state what the sources do not establish. "
    "If no useful answer is supported, set answerable=false. Answer in the "
    "question's language unless it explicitly requests another language. "
    "Use only supplied identifiers such as S1. Never generate filenames, "
    "pages, sections, slides, document IDs, or citation metadata. The "
    "citations field must contain only identifiers that support claims in "
    "the final answer."
)
SUPPORT_REASSESSMENT_INSTRUCTIONS = (
    "The previous structured response marked the request unanswerable even "
    "though authoritative course units were supplied. Reassess the same "
    "evidence exactly once. Treat an explicit definition, equation, transform "
    "pair, property, table entry, or worked example as direct evidence for the "
    "fact it states. A derivation is supported only when every rule it applies "
    "is explicitly present in the supplied units. This does not permit outside "
    "knowledge, unsupported claims, or invented citations. If the supplied "
    "units directly support the request, answer from them and cite only their "
    "supplied source identifiers. Otherwise keep answerable=false."
)

_SIGNALS_TRANSFORM_FAMILIES = frozenset({"fourier", "laplace", "z_transform"})
_SIGNALS_RULE_FAMILIES = frozenset(
    {
        "transform_pair",
        "time_scaling",
        "time_shift",
        "duality",
        "convolution",
        "differentiation",
        "integration",
        "frequency_shift",
    }
)


class GenerationOutput(BaseModel):
    answerable: bool
    answer: str
    used_source_ids: list[str]


class LanguageRepairOutput(BaseModel):
    answer: str


class CoverageItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    aspect: str = Field(min_length=1)
    supported: bool
    fact: str | None = None
    citation_ids: list[str] = Field(default_factory=list)


class SupportedClaim(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1)
    citation_ids: list[str] = Field(min_length=1)


class StructuredGenerationOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answerable: bool
    coverage: list[CoverageItem]
    claims: list[SupportedClaim]
    answer: str
    citations: list[str]


class CoverageItemWire(BaseModel):
    aspect: str
    supported: bool
    fact: str | None = None
    citation_ids: list[str]


class SupportedClaimWire(BaseModel):
    text: str
    citation_ids: list[str]


class StructuredGenerationWireOutput(BaseModel):
    """Gemini-compatible schema; strict validation happens after transport."""

    answerable: bool
    coverage: list[CoverageItemWire]
    claims: list[SupportedClaimWire]
    answer: str
    citations: list[str]


def citation_label(source: dict[str, Any]) -> str:
    if source.get("entry_marker"):
        return str(source["entry_marker"])
    citation_unit = str(source.get("citation_unit", "page"))
    unit_number = source.get("unit_number", source.get("page_number"))
    label = f"{citation_unit.title()} {unit_number}"
    title = source.get("section_heading") or source.get("slide_title")
    if title:
        label += f": {title}"
    return label


def sanitized_exception_message(error: Exception, api_key: str) -> str:
    messages = []
    current: BaseException | None = error
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current)
        if api_key:
            message = message.replace(api_key, "[REDACTED]")
        messages.append(f"{type(current).__name__}: {message}")
        current = current.__cause__ or current.__context__
    return " <- ".join(messages)


def _routing_result(
    *,
    routing: dict[str, Any],
    document_id: str | None,
) -> dict[str, Any]:
    queried_backends = routing["queried_backends"]
    return {
        "embedding_model": routing["final_embedding_model"],
        "collection_name": (
            queried_backends[0]["collection_name"]
            if (
                queried_backends
                and (
                    document_id
                    or routing.get("strategy")
                    in {
                        ARABIC_NARRATIVE_STRATEGY,
                        SINGLE_CORPUS_STRATEGY,
                    }
                )
            )
            else "multiple_active_collections"
        ),
        "embedding_models": sorted(
            {
                backend["embedding_model"]
                for backend in queried_backends
            }
        ),
        "collection_names": [
            backend["collection_name"] for backend in queried_backends
        ],
        "routing_reason": _routing_reason(routing, document_id),
        "routing": routing,
    }


def _routing_reason(
    routing: dict[str, Any],
    document_id: str | None,
) -> str:
    if document_id:
        return "Exact document routing with its stored embedding backend"
    if routing.get("strategy") == ARABIC_NARRATIVE_STRATEGY:
        return "Frozen Arabic Narrative Elements course route"
    if routing.get("strategy") == VISUAL_PARENT_CHILD_STRATEGY:
        return (
            "Atomic visual child retrieval grouped into unique parent pages"
        )
    if routing.get("strategy") == SINGLE_CORPUS_STRATEGY:
        return (
            "Dense retrieval from the promoted CoursePilot Corpus v2 "
            "collection"
        )
    return (
        "Per-collection dense retrieval followed by BGE-M3 "
        "common-space dense reranking"
    )


def _citation_from_source(
    source_id: str,
    source: dict[str, Any],
) -> dict[str, Any]:
    return {
        "source_id": source_id,
        "course": source["course"],
        "document_id": source["document_id"],
        "filename": source["filename"],
        "file_type": source.get("file_type", "pdf"),
        "page_number": source.get("page_number"),
        "entry_marker": source.get("entry_marker"),
        "citation_unit": source.get("citation_unit", "page"),
        "unit_number": source.get(
            "unit_number",
            source.get("page_number"),
        ),
        "section_heading": source.get("section_heading"),
        "slide_title": source.get("slide_title"),
        "chunk_id": source["chunk_id"],
        "retrieval_score": source["score"],
        "backend_rank": source["backend_rank"],
        "backend_score": source["backend_score"],
        "common_rerank_score": source.get("common_rerank_score"),
        "matched_content_types": source.get(
            "matched_content_types",
            [source.get("content_type", "native_text")],
        ),
        "retrieval_sources": source.get("retrieval_sources", []),
        "collection_name": source["collection_name"],
        "embedding_model": source["embedding_model"],
    }


def _source_contexts(
    labelled_sources: dict[str, dict[str, Any]],
) -> str:
    return "\n\n".join(
        (
            f"[{source_id}]\n"
            f"Document: {source['filename']}\n"
            f"Citation: {citation_label(source)}\n"
            f"Content:\n{source['text']}"
        )
        for source_id, source in labelled_sources.items()
    )


def _parse_generation_output(response: Any) -> GenerationOutput:
    parsed = response.parsed
    if isinstance(parsed, GenerationOutput):
        return parsed
    return GenerationOutput.model_validate(parsed)


def _language_controlled_prompt(
    *,
    question: str,
    labelled_sources: dict[str, dict[str, Any]],
    target_language: str,
    rule_application_instruction: str = "",
) -> str:
    bounded_rule_instruction = (
        f"\n\n{rule_application_instruction.strip()}"
        if rule_application_instruction.strip()
        else ""
    )
    return (
        f"{target_language_instruction(target_language)}\n\n"
        f"{BASELINE_PROMPT_INSTRUCTIONS}"
        f"{bounded_rule_instruction}\n\n"
        f"Question:\n{question}\n\n"
        f"Document context:\n{_source_contexts(labelled_sources)}"
    )


def signals_rule_composition_instruction(routing: dict[str, Any]) -> str:
    """Return one answer-free instruction for verified Signals rule coverage.

    The instruction contains only closed-enum retrieval metadata. It never
    contains a transform pair, a student expression, or an expected answer.
    Incomplete, unknown, or non-Signals metadata leaves normal generation
    unchanged.
    """

    if (
        routing.get("active_course") != SIGNALS_COURSE
        or routing.get("strategy") != SIGNALS_RULE_ROUTE_VERSION
        or routing.get("signals_rule_route_version")
        != SIGNALS_RULE_ROUTE_VERSION
        or routing.get("route_status") != "active"
    ):
        return ""
    transform_family = routing.get("transform_family")
    required_raw = routing.get("required_rule_families")
    covered_raw = routing.get("covered_rule_families")
    if (
        transform_family not in _SIGNALS_TRANSFORM_FAMILIES
        or not isinstance(required_raw, list)
        or not isinstance(covered_raw, list)
    ):
        return ""
    required = tuple(str(item) for item in required_raw)
    covered = tuple(str(item) for item in covered_raw)
    if (
        not required
        or "transform_pair" not in required
        or len(required) != len(set(required))
        or any(item not in _SIGNALS_RULE_FAMILIES for item in required)
        or any(item not in _SIGNALS_RULE_FAMILIES for item in covered)
        or not set(required).issubset(covered)
    ):
        return ""
    readable_family = {
        "fourier": "Fourier transform",
        "laplace": "Laplace transform",
        "z_transform": "Z-transform",
    }[str(transform_family)]
    readable_rules = ", ".join(item.replace("_", " ") for item in required)
    return (
        "VERIFIED COURSE RULE-COMPOSITION MODE: The retrieval specialist "
        f"verified authoritative {readable_family} units for every required "
        f"rule family: {readable_rules}. You may algebraically compose only "
        "those supplied rules and substitute numeric or symbolic parameters "
        "from the student's expression. The derived expression does not need "
        "to appear verbatim in a lecture example when every applied rule is "
        "present. Show a concise derivation and cite the supplied sources for "
        "the transform pair and properties used. Do not use an unstated pair "
        "or property. If the actual supplied units do not establish every "
        "required rule, set answerable=false. Render all mathematics as valid "
        "LaTeX inside $...$ or $$...$$."
    )


def _repair_prompt(
    *,
    question: str,
    labelled_sources: dict[str, dict[str, Any]],
    answer: str,
    citation_ids: list[str],
    target_language: str,
) -> str:
    language_name = "English" if target_language == "en" else "Arabic"
    return (
        f"TARGET RESPONSE LANGUAGE: {language_name}\n"
        "Rewrite the answer in the required target language. Preserve every "
        "supported fact and preserve every citation identifier. Do not add, "
        "remove, reinterpret, or elaborate on information. Do not answer in "
        "the evidence's language when it differs from the target language. "
        "Return only the corrected final answer in the requested structured "
        "field.\n\n"
        f"Original question:\n{question}\n\n"
        f"Authoritative citation identifiers (unchanged): "
        f"{', '.join(citation_ids)}\n\n"
        f"Original answer:\n{answer}\n\n"
        f"Same document context:\n{_source_contexts(labelled_sources)}"
    )


def _has_valid_reassessment_evidence(
    labelled_sources: dict[str, dict[str, Any]],
) -> bool:
    """Return whether one authoritative source clears the bounded retry gate.

    Dense and multilingual embedding scores are not calibrated to the same
    numeric range, so an absolute score threshold can suppress a safe retry
    even when retrieval returned a real, cited course unit.  The retry remains
    bounded to one attempt and the provider must still decide that the fixed
    evidence supports an answer.
    """

    for source in labelled_sources.values():
        unit_number = source.get(
            "authoritative_unit_number",
            source.get("unit_number", source.get("page_number")),
        )
        if all(
            (
                bool(str(source.get("text") or "").strip()),
                bool(str(source.get("document_id") or "").strip()),
                bool(str(source.get("course") or "").strip()),
                unit_number is not None,
            )
        ):
            return True
    return False


def generate_language_controlled_answer_from_evidence(
    *,
    question: str,
    retrieved: list[dict[str, Any]],
    routing: dict[str, Any],
    settings: Settings,
    document_id: str | None = None,
    explicit_override: ResponseLanguageOverride | None = None,
    allow_repair: bool = True,
) -> dict[str, Any]:
    """Generate from fixed evidence with deterministic language enforcement."""

    labelled_sources = {
        f"S{index}": source
        for index, source in enumerate(retrieved[:5], start=1)
    }
    selection = determine_response_language(question, explicit_override)
    rule_application_instruction = signals_rule_composition_instruction(routing)
    prompt = _language_controlled_prompt(
        question=question,
        labelled_sources=labelled_sources,
        target_language=selection.target_language,
        rule_application_instruction=rule_application_instruction,
    )
    started = time.perf_counter()
    try:
        provider_result = generate_structured_academic_content(
            prompt=prompt,
            terra_schema=TerraGenerationOutputV1,
            gemini_schema=GenerationOutput,
            capability="grounded_answer",
            settings=settings,
        )
        output = GenerationOutput.model_validate(provider_result.parsed.model_dump())
    except Exception as error:
        raise RuntimeError(
            f"Academic generation failed: {type(error).__name__}"
        ) from None
    primary_seconds = time.perf_counter() - started
    provider_fallback_used = provider_result.fallback_used
    provider_name = provider_result.provider_name
    provider_model = provider_result.model_name
    provider_primary_failure = provider_result.primary_failure_category

    support_reassessment_attempted = False
    support_reassessment_succeeded = False
    support_reassessment_error_category: str | None = None
    support_reassessment_seconds = 0.0
    if (
        output.answerable is False
        and _has_valid_reassessment_evidence(labelled_sources)
    ):
        support_reassessment_attempted = True
        reassessment_started = time.perf_counter()
        try:
            reassessment_result = generate_structured_academic_content(
                prompt=f"{prompt}\n\n{SUPPORT_REASSESSMENT_INSTRUCTIONS}",
                terra_schema=TerraGenerationOutputV1,
                gemini_schema=GenerationOutput,
                capability="grounded_answer",
                settings=settings,
            )
            reassessed = GenerationOutput.model_validate(
                reassessment_result.parsed.model_dump()
            )
            output = reassessed
            support_reassessment_succeeded = bool(reassessed.answerable)
            provider_fallback_used = (
                provider_fallback_used or reassessment_result.fallback_used
            )
            if reassessment_result.fallback_used:
                provider_name = reassessment_result.provider_name
                provider_model = reassessment_result.model_name
                provider_primary_failure = (
                    reassessment_result.primary_failure_category
                )
        except Exception as error:
            # The first validated abstention remains the safe fallback.
            support_reassessment_error_category = type(error).__name__
        support_reassessment_seconds = (
            time.perf_counter() - reassessment_started
        )

    valid_source_ids = [
        source_id
        for source_id in dict.fromkeys(output.used_source_ids)
        if source_id in labelled_sources
    ]
    answerable = bool(
        output.answerable and output.answer.strip() and valid_source_ids
    )
    first_answer = (
        output.answer.strip()
        if answerable
        else abstention_answer(selection.target_language)
    )
    if not answerable:
        valid_source_ids = []
    first_validation = answer_matches_target_language(
        first_answer,
        selection.target_language,
    )
    final_answer = first_answer
    final_validation = first_validation
    repair_answer: str | None = None
    repair_error: str | None = None
    repair_seconds = 0.0
    repair_applied = False

    if answerable and not first_validation.passed and allow_repair:
        repair_applied = True
        repair_started = time.perf_counter()
        try:
            repair_result = generate_structured_academic_content(
                prompt=_repair_prompt(
                    question=question,
                    labelled_sources=labelled_sources,
                    answer=first_answer,
                    citation_ids=valid_source_ids,
                    target_language=selection.target_language,
                ),
                terra_schema=TerraLanguageRepairOutputV1,
                gemini_schema=LanguageRepairOutput,
                capability="language_repair",
                settings=settings,
            )
            repair = LanguageRepairOutput.model_validate(
                repair_result.parsed.model_dump()
            )
            provider_fallback_used = provider_fallback_used or repair_result.fallback_used
            if repair_result.fallback_used:
                provider_name = repair_result.provider_name
                provider_model = repair_result.model_name
                provider_primary_failure = repair_result.primary_failure_category
            repair_answer = repair.answer.strip()
            repaired_validation = answer_matches_target_language(
                repair_answer,
                selection.target_language,
            )
            if repair_answer and repaired_validation.passed:
                final_answer = repair_answer
                final_validation = repaired_validation
        except Exception as error:
            # The original evidence-grounded answer is the safe fallback.
            repair_answer = None
            repair_error = type(error).__name__
        repair_seconds = time.perf_counter() - repair_started

    citations = [
        _citation_from_source(source_id, labelled_sources[source_id])
        for source_id in valid_source_ids
    ]
    return {
        "answer": final_answer,
        "answerable": answerable,
        "citations": citations,
        **_routing_result(routing=routing, document_id=document_id),
        "_language_control": {
            "selection": selection.as_dict(),
            "first_pass_answer": first_answer,
            "first_pass_validation": first_validation.as_dict(),
            "final_validation": final_validation.as_dict(),
            "repair_applied": repair_applied,
            "repair_answer": repair_answer,
            "repair_error": repair_error,
            "primary_generation_seconds": primary_seconds,
            "repair_seconds": repair_seconds,
            "end_to_end_generation_seconds": (
                primary_seconds
                + support_reassessment_seconds
                + repair_seconds
            ),
            "citation_ids_before_repair": valid_source_ids,
            "citation_ids_after_repair": valid_source_ids,
            "repair_attempt_count": int(repair_applied),
        },
        "_generation_diagnostics": {
            "retrieved_unit_count": len(labelled_sources),
            "generator_received_evidence": bool(labelled_sources),
            "generation_outcome": (
                "answered" if answerable else "abstained"
            ),
            "support_reassessment_attempted": (
                support_reassessment_attempted
            ),
            "support_reassessment_succeeded": (
                support_reassessment_succeeded
            ),
            "support_reassessment_error_category": (
                support_reassessment_error_category
            ),
            "retry_count": int(support_reassessment_attempted),
            "fallback_used": provider_fallback_used,
            "provider_name": provider_name,
            "model_name": provider_model,
            "provider_primary_failure_category": provider_primary_failure,
        },
        "_prompt_version": (
            "baseline-grounded-v1-language-control-v1-"
            "support-reassessment-v2"
        ),
    }


def _validate_structured_output(
    output: StructuredGenerationOutput,
    labelled_sources: dict[str, dict[str, Any]],
) -> list[str]:
    valid_ids = set(labelled_sources)
    returned_ids: list[str] = []

    for item in output.coverage:
        unknown = set(item.citation_ids) - valid_ids
        if unknown:
            raise ValueError(
                "Coverage contains an unknown citation identifier"
            )
        if item.supported and (
            not (item.fact or "").strip() or not item.citation_ids
        ):
            raise ValueError(
                "Supported coverage items require a fact and citation"
            )
        if not item.supported and item.citation_ids:
            raise ValueError(
                "Unsupported coverage items cannot cite evidence"
            )

    for claim in output.claims:
        unknown = set(claim.citation_ids) - valid_ids
        if unknown:
            raise ValueError("Claim contains an unknown citation identifier")
        returned_ids.extend(claim.citation_ids)

    unknown_citations = set(output.citations) - valid_ids
    if unknown_citations:
        raise ValueError("Output contains an unknown citation identifier")
    returned_ids.extend(output.citations)

    if output.answerable:
        if (
            not output.answer.strip()
            or not output.claims
            or not output.citations
        ):
            raise ValueError(
                "Answerable output requires an answer, claims, and citations"
            )
        claim_ids = {
            source_id
            for claim in output.claims
            for source_id in claim.citation_ids
        }
        if not set(output.citations).issubset(claim_ids):
            raise ValueError(
                "Final citations must support at least one returned claim"
            )
    elif output.claims or output.citations:
        raise ValueError(
            "Unanswerable output cannot contain claims or citations"
        )

    requested_ids = set(returned_ids)
    return [
        source_id
        for source_id in labelled_sources
        if source_id in requested_ids
    ]


def generate_structured_answer_from_evidence(
    *,
    question: str,
    retrieved: list[dict[str, Any]],
    routing: dict[str, Any],
    settings: Settings,
    document_id: str | None = None,
    include_plan: bool = False,
) -> dict[str, Any]:
    """Generate one validated structured answer from fixed retrieved evidence."""
    api_key = settings.get_gemini_api_key()
    if not api_key.strip():
        raise RuntimeError("Gemini API key is not configured")
    labelled_sources = {
        f"S{index}": source
        for index, source in enumerate(retrieved[:5], start=1)
    }
    prompt = (
        f"{STRUCTURED_PROMPT_INSTRUCTIONS}\n\n"
        f"Question:\n{question}\n\n"
        f"Document context:\n{_source_contexts(labelled_sources)}"
    )

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model=settings.generation_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=StructuredGenerationWireOutput,
            ),
        )
        raw_output = (
            json.loads(response.text)
            if isinstance(getattr(response, "text", None), str)
            else response.parsed
        )
        if isinstance(raw_output, BaseModel):
            raw_output = raw_output.model_dump()
        output = StructuredGenerationOutput.model_validate(
            raw_output,
        )
        valid_source_ids = _validate_structured_output(
            output,
            labelled_sources,
        )
    except Exception as error:
        safe_error = sanitized_exception_message(error, api_key)
        raise RuntimeError(
            f"Structured Gemini generation failed: {safe_error}"
        ) from None

    routing_result = _routing_result(
        routing=routing,
        document_id=document_id,
    )
    if not output.answerable:
        result = {
            "answer": ABSTENTION_ANSWER,
            "answerable": False,
            "citations": [],
            **routing_result,
        }
    else:
        result = {
            "answer": output.answer.strip(),
            "answerable": True,
            "citations": [
                _citation_from_source(
                    source_id,
                    labelled_sources[source_id],
                )
                for source_id in valid_source_ids
            ],
            **routing_result,
        }
    if include_plan:
        result["_structured_plan"] = output.model_dump()
        result["_prompt_version"] = STRUCTURED_PROMPT_VERSION
    return result


def generate_structured_grounded_answer(
    question: str,
    course: str | None,
    top_k: int,
    settings: Settings,
    retrieval_strategy: str | None = None,
    document_id: str | None = None,
) -> dict[str, Any]:
    """Retrieve once and generate through the structured candidate path."""
    retrieved, routing = retrieve_active_documents(
        question=question,
        course=course,
        top_k=top_k,
        settings=settings,
        retrieval_strategy=retrieval_strategy,
        document_id=document_id,
    )
    return generate_structured_answer_from_evidence(
        question=question,
        retrieved=retrieved,
        routing=routing,
        settings=settings,
        document_id=document_id,
    )


def generate_grounded_answer(
    question: str,
    course: str | None,
    top_k: int,
    settings: Settings,
    retrieval_strategy: str | None = None,
    document_id: str | None = None,
    response_language: ResponseLanguageOverride | None = None,
) -> dict[str, Any]:
    retrieved, routing = retrieve_active_documents(
        question=question,
        course=course,
        top_k=top_k,
        settings=settings,
        retrieval_strategy=retrieval_strategy,
        document_id=document_id,
    )
    return generate_language_controlled_answer_from_evidence(
        question=question,
        retrieved=retrieved,
        routing=routing,
        settings=settings,
        document_id=document_id,
        explicit_override=response_language,
    )
