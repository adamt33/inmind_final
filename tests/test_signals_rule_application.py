from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from app.agents.answer_specialist import _generation_routing
from app.agents.retrieval_specialist import make_retrieval_specialist
from app.core.config import Settings
from app.generation import (
    GenerationOutput,
    generate_language_controlled_answer_from_evidence,
    signals_rule_composition_instruction,
)
from app.signals_rule_application import (
    SIGNALS_RULE_ROUTE_VERSION,
    build_signals_rule_query_plan,
    merge_signals_rule_evidence,
)


def _unit(document: str, page: int, text: str) -> dict[str, Any]:
    return {
        "document_id": document,
        "filename": f"{document}.pdf",
        "course": "Signals and Systems",
        "citation_unit": "page",
        "page_number": page,
        "authoritative_unit_number": page,
        "text": text,
    }


def test_basic_transform_pair_activates_without_hardcoded_function() -> None:
    plan = build_signals_rule_query_plan(
        question="What is the Fourier transform of triangular_pulse(t)?",
        course="Signals and Systems",
    )
    assert plan is not None
    assert plan.transform_family == "fourier"
    assert plan.rule_families == ("transform_pair",)
    assert plan.queries == (
        "Fourier transform transform pairs and duality property",
    )


def test_ordinary_prose_does_not_create_a_symbolic_scaling_rule() -> None:
    plan = build_signals_rule_query_plan(
        question=(
            "Using the exact Fourier-transform convention in the Signals and "
            "Systems course, what is the Fourier transform of sinc(t)?"
        ),
        course="Signals and Systems",
    )
    assert plan is not None
    assert plan.rule_families == ("transform_pair",)
    assert plan.queries == (
        "Fourier transform transform pairs and duality property",
    )


def test_symbolic_scaling_and_shift_create_general_rule_queries() -> None:
    plan = build_signals_rule_query_plan(
        question="Derive the Fourier transform of triangular_pulse(3(t-4)).",
        course="Signals and Systems",
    )
    assert plan is not None
    assert plan.rule_families == (
        "transform_pair",
        "time_scaling",
        "time_shift",
    )
    assert plan.queries == (
        "Fourier transform transform pairs and duality property",
        "Fourier transform time-scaling property",
        "Fourier transform time-shifting property",
    )


def test_numeric_shift_variants_use_the_same_general_plan() -> None:
    for question in (
        "What is the Fourier transform of sinc(2(t-4))?",
        "Find the Fourier transform of pulse(3(t+2)).",
        "Derive the Fourier transform of triangular_pulse(0.5(t-7)).",
    ):
        plan = build_signals_rule_query_plan(
            question=question,
            course="Signals and Systems",
        )
        assert plan is not None
        assert plan.rule_families == (
            "transform_pair",
            "time_scaling",
            "time_shift",
        )


def test_other_courses_and_non_application_questions_are_unchanged() -> None:
    assert (
        build_signals_rule_query_plan(
            question="Find the Fourier transform of x(t).",
            course="Deep Learning",
        )
        is None
    )
    assert (
        build_signals_rule_query_plan(
            question="Explain why the region of convergence matters.",
            course="Signals and Systems",
        )
        is None
    )
    assert (
        build_signals_rule_query_plan(
            question="Explain convolution conceptually.",
            course="Signals and Systems",
        )
        is None
    )


def test_laplace_and_z_transform_use_the_same_general_planner() -> None:
    laplace = build_signals_rule_query_plan(
        question="Calculate the Laplace transform of pulse(t-2) using time shift.",
        course="Signals and Systems",
    )
    z_plan = build_signals_rule_query_plan(
        question="Find the Z-transform of x[n-3] using the time-shift property.",
        course="Signals and Systems",
    )
    assert laplace is not None and laplace.transform_family == "laplace"
    assert laplace.rule_families == ("transform_pair", "time_shift")
    assert z_plan is not None and z_plan.transform_family == "z_transform"
    assert z_plan.rule_families == ("transform_pair", "time_shift")


def test_merge_is_coverage_first_bounded_and_citation_preserving() -> None:
    base = _unit("base", 1, "A transform pair from the lecture.")
    scale = _unit("rules", 2, "The time-scaling property is stated here.")
    shift = _unit("rules", 3, "The time-shift property is stated here.")
    merged, covered = merge_signals_rule_evidence(
        primary=[base, _unit("extra", 4, "Other material")],
        supplementary=[
            ("time_scaling", [scale, base]),
            ("time_shift", [shift, base]),
        ],
    )
    assert [(item["document_id"], item["page_number"]) for item in merged[:3]] == [
        ("base", 1),
        ("rules", 2),
        ("rules", 3),
    ]
    assert covered == ("time_scaling", "time_shift")
    assert len(merged) <= 5


def test_fallback_evidence_is_not_misreported_as_rule_coverage() -> None:
    base = _unit("base", 1, "A transform pair from the lecture.")
    unrelated = _unit("other", 2, "A different lecture topic.")
    merged, covered = merge_signals_rule_evidence(
        primary=[base],
        supplementary=[("time_shift", [unrelated])],
    )
    assert [item["document_id"] for item in merged] == ["base", "other"]
    assert covered == ()


@dataclass
class FakeTool:
    name: str
    calls: list[dict[str, Any]] = field(default_factory=list)
    fail_rule_queries: bool = False

    async def ainvoke(self, arguments: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(dict(arguments))
        if self.name == "get_document_details":
            return {"status": "not_found"}
        question = str(arguments["question"])
        if self.fail_rule_queries and (
            "transform pairs" in question
            or "time-scaling" in question
            or "time-shifting" in question
        ):
            raise RuntimeError("safe fake supplementary retrieval failure")
        if "transform pairs" in question:
            evidence = [_unit("pair", 4, "Fourier transform pair from duality")]
        elif "time-scaling" in question:
            evidence = [_unit("scale", 2, "Fourier time-scaling property")]
        elif "time-shifting" in question:
            evidence = [_unit("shift", 3, "Fourier time-shift property")]
        else:
            evidence = [_unit("base", 1, "A lecture transform pair")]
        return {
            "evidence": evidence,
            "routing": {
                "strategy": "dense_single_corpus",
                "final_embedding_model": "nomic-embed-text:latest",
                "queried_backends": [],
            },
        }


def test_retrieval_specialist_applies_rule_coverage_only_for_signals() -> None:
    retrieve = FakeTool("retrieve_course_evidence")
    details = FakeTool("get_document_details")
    specialist = make_retrieval_specialist(lambda: [retrieve, details])
    result = asyncio.run(
        specialist(
            {
                "question": "Derive the Fourier transform of pulse(2(t-5)).",
                "course": "Signals and Systems",
                "top_k": 5,
                "retrieval_intent": "single_hop",
                "completion_mode": "grounded_answer",
            }
        )
    )
    assert len(retrieve.calls) == 4
    assert result["retrieval_metadata"]["strategy"] == SIGNALS_RULE_ROUTE_VERSION
    assert result["retrieval_metadata"]["covered_rule_families"] == [
        "transform_pair",
        "time_scaling",
        "time_shift",
    ]
    evidence_locations = [
        (item["document_id"], item["page_number"])
        for item in result["evidence"]
    ]
    assert evidence_locations == [
        ("base", 1),
        ("pair", 4),
        ("scale", 2),
        ("shift", 3),
    ]

    retrieve.calls.clear()
    result = asyncio.run(
        specialist(
            {
                "question": "Derive the Fourier transform of pulse(2(t-5)).",
                "course": "Deep Learning",
                "top_k": 5,
                "retrieval_intent": "single_hop",
                "completion_mode": "grounded_answer",
            }
        )
    )
    assert len(retrieve.calls) == 1
    assert result["retrieval_metadata"]["strategy"] == "dense_single_corpus"


def test_supplementary_failure_returns_original_evidence_and_partial_status() -> None:
    retrieve = FakeTool("retrieve_course_evidence", fail_rule_queries=True)
    details = FakeTool("get_document_details")
    specialist = make_retrieval_specialist(lambda: [retrieve, details])
    result = asyncio.run(
        specialist(
            {
                "question": "Find the Fourier transform of pulse(t).",
                "course": "Signals and Systems",
                "top_k": 5,
                "retrieval_intent": "single_hop",
                "completion_mode": "grounded_answer",
            }
        )
    )

    assert [item["document_id"] for item in result["evidence"]] == ["base"]
    assert result["retrieval_metadata"]["route_status"] == "partial"
    assert result["retrieval_metadata"]["failed_rule_query_count"] == 1


def test_signals_conceptual_question_keeps_single_query_path() -> None:
    retrieve = FakeTool("retrieve_course_evidence")
    details = FakeTool("get_document_details")
    specialist = make_retrieval_specialist(lambda: [retrieve, details])
    result = asyncio.run(
        specialist(
            {
                "question": "Explain why the region of convergence matters.",
                "course": "Signals and Systems",
                "top_k": 5,
                "retrieval_intent": "single_hop",
                "completion_mode": "grounded_answer",
            }
        )
    )

    assert len(retrieve.calls) == 1
    assert result["retrieval_metadata"]["strategy"] == "dense_single_corpus"


def _complete_rule_routing() -> dict[str, Any]:
    return {
        "strategy": SIGNALS_RULE_ROUTE_VERSION,
        "signals_rule_route_version": SIGNALS_RULE_ROUTE_VERSION,
        "active_course": "Signals and Systems",
        "transform_family": "fourier",
        "required_rule_families": [
            "transform_pair",
            "time_scaling",
            "time_shift",
        ],
        "covered_rule_families": [
            "transform_pair",
            "time_scaling",
            "time_shift",
        ],
        "route_status": "active",
        "final_embedding_model": "nomic-embed-text:latest",
        "queried_backends": [
            {
                "collection_name": "coursepilot_corpus_v2_nomic",
                "embedding_model": "nomic-embed-text:latest",
            }
        ],
    }


def test_rule_composition_instruction_is_general_and_requires_complete_coverage() -> None:
    instruction = signals_rule_composition_instruction(_complete_rule_routing())
    assert "transform pair, time scaling, time shift" in instruction
    assert "numeric or symbolic parameters" in instruction
    assert "sinc" not in instruction.casefold()
    assert "t-4" not in instruction.casefold()
    assert "rect" not in instruction.casefold()

    incomplete = _complete_rule_routing()
    incomplete["covered_rule_families"] = ["transform_pair", "time_scaling"]
    assert signals_rule_composition_instruction(incomplete) == ""

    wrong_course = _complete_rule_routing()
    wrong_course["active_course"] = "Deep Learning"
    assert signals_rule_composition_instruction(wrong_course) == ""


def test_answer_boundary_preserves_only_safe_rule_metadata() -> None:
    metadata = {
        **_complete_rule_routing(),
        "private_debug_value": "must-not-cross-boundary",
    }
    state = {
        "course": "Signals and Systems",
        "retrieval_metadata": metadata,
        "evidence": [
            {
                "collection_name": "coursepilot_corpus_v2_nomic",
                "embedding_model": "nomic-embed-text:latest",
            }
        ],
    }
    routing = _generation_routing(state)  # type: ignore[arg-type]
    assert routing["required_rule_families"] == [
        "transform_pair",
        "time_scaling",
        "time_shift",
    ]
    assert routing["route_status"] == "active"
    assert "private_debug_value" not in routing


def test_verified_rule_context_reaches_grounded_generation_prompt(
    monkeypatch: Any,
) -> None:
    prompts: list[str] = []

    def fake_provider(**kwargs: Any) -> Any:
        prompts.append(str(kwargs["prompt"]))
        return type(
            "ProviderResult",
            (),
            {
                "parsed": GenerationOutput(
                    answerable=True,
                    answer=(
                        "Applying the supplied rules gives a grounded result."
                    ),
                    used_source_ids=["S1"],
                ),
                "fallback_used": False,
                "provider_name": "terra",
                "model_name": "gpt-5.6-terra",
                "primary_failure_category": None,
            },
        )()

    monkeypatch.setattr(
        "app.generation.generate_structured_academic_content",
        fake_provider,
    )
    source = {
        **_unit("rules", 2, "The lecture states the required transform rules."),
        "chunk_id": "rules-2",
        "file_type": "pdf",
        "unit_number": 2,
        "collection_name": "coursepilot_corpus_v2_nomic",
        "embedding_model": "nomic-embed-text:latest",
        "score": 0.9,
        "backend_rank": 1,
        "backend_score": 0.9,
        "retrieval_sources": ["dense"],
    }
    result = generate_language_controlled_answer_from_evidence(
        question="What is the Fourier transform of sinc(2(t-4))?",
        retrieved=[source],
        routing=_complete_rule_routing(),
        settings=Settings(openai_api_key="test-key"),
    )

    assert result["answerable"] is True
    assert len(prompts) == 1
    assert "VERIFIED COURSE RULE-COMPOSITION MODE" in prompts[0]
    assert "numeric or symbolic parameters" in prompts[0]
