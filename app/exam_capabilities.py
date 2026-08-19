"""Frozen V2 contract loading and Signals-only capability enforcement."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from app.exam_contracts import (
    CANONICAL_EXAM_COURSES,
    QuestionType,
    SIGNALS_COURSE,
)


CONTRACT_PATH = Path("evaluation/datasets/exam_generator_contract_v2.json")
CONTRACT_SHA256 = "90468b74abf01f9e656898007a7dfdc4a9098f0ab0ee4a1099c37a4bd922aace"
INHERITED_V1_SHA256 = "ee8228b87719c336f1e8b90f04499eaa9a2a7d8bfa7c00f5aa0fefb7f48a4344"
SIGNALS_ALLOWED_TYPES = frozenset(QuestionType)


class ExamContractError(RuntimeError):
    """Raised when the frozen design contract is absent or changed."""


def load_exam_generator_contract(
    path: Path = CONTRACT_PATH,
    *,
    expected_sha256: str = CONTRACT_SHA256,
) -> dict[str, Any]:
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_sha256:
        raise ExamContractError("The frozen Exam Generator contract hash differs.")
    try:
        value = json.loads(payload)
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ExamContractError("The frozen Exam Generator contract is invalid.") from None
    if not isinstance(value, dict):
        raise ExamContractError("The frozen Exam Generator contract is invalid.")
    implementation = value.get("implementation_scope")
    inherited = value.get("inherits")
    matrix = value.get("capability_matrix")
    if (
        value.get("schema_version") != "2.0"
        or not isinstance(implementation, dict)
        or implementation.get("production_v1_courses") != [SIGNALS_COURSE]
        or not isinstance(inherited, dict)
        or inherited.get("sha256") != INHERITED_V1_SHA256
        or not isinstance(matrix, list)
        or len(matrix) != 11
    ):
        raise ExamContractError("The frozen Exam Generator contract is incompatible.")
    return value


def signals_capability(contract: dict[str, Any]) -> dict[str, Any]:
    return course_capability(contract, SIGNALS_COURSE)


def course_capability(contract: dict[str, Any], course: str) -> dict[str, Any]:
    if course not in CANONICAL_EXAM_COURSES:
        raise ExamContractError("The requested exam course is not canonical.")
    for item in contract.get("capability_matrix", []):
        if isinstance(item, dict) and item.get("canonical_course") == course:
            return item
    raise ExamContractError("Exam capability metadata is missing.")


def supported_question_types(course: str) -> tuple[QuestionType, ...]:
    capability = course_capability(load_exam_generator_contract(), course)
    return tuple(QuestionType(value) for value in capability["supported_question_types"])


def public_exam_capabilities(
    *,
    enabled: bool,
    course: str = SIGNALS_COURSE,
    configured: bool | None = None,
) -> dict[str, Any]:
    """Return the safe capability projection for one immutable course."""

    contract = load_exam_generator_contract()
    capability = course_capability(contract, course)
    signals = course == SIGNALS_COURSE
    provider_ready = enabled if configured is None else configured
    if not enabled:
        generator_status = "disabled"
    elif provider_ready:
        generator_status = "configured"
    else:
        generator_status = "unavailable"
    return {
        "enabled": enabled,
        "course": course,
        "selection": "explicit_exam_ui_mode",
        "question_types": list(capability["supported_question_types"]),
        "conditional_question_types": list(
            capability["conditionally_supported_types"]
        ),
        "difficulties": [
            "introductory",
            "intermediate",
            "advanced",
            "mixed",
        ],
        "past_exam_style_available": signals,
        "assignment_style_available": signals,
        "generator_status": generator_status,
    }
