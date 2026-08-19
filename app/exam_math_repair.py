"""Field-preserving mathematical-markup repair for generated exam questions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.exam_question_wire import GeneratedQuestionBundle


GEMINI_EXAM_MATH_REPAIR_VERSION = "gemini-exam-math-repair-v1"
_ALLOWED_LOCATION = re.compile(
    r"^(?:question_text|correct_answer|solution_steps\[[0-9]{1,2}\])$"
)


class GeminiExamMathPatchV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    field_location: str = Field(min_length=1, max_length=80)
    corrected_text: str = Field(min_length=1, max_length=8000)

    @field_validator("field_location")
    @classmethod
    def allow_known_locations(cls, value: str) -> str:
        if not _ALLOWED_LOCATION.fullmatch(value):
            raise ValueError("math patch location is not allowlisted")
        return value

    @field_validator("corrected_text")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("corrected text must not be blank")
        return value


class GeminiExamMathRepairWireV1(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question_key: str = Field(min_length=1, max_length=8)
    patches: list[GeminiExamMathPatchV1] = Field(min_length=1, max_length=20)


class ExamMathRepairError(ValueError):
    def __init__(self, code: str, location: str) -> None:
        super().__init__("Exam mathematical-markup repair failed.")
        self.code = code
        self.location = location


@dataclass(frozen=True)
class MathRepairRequest:
    question_key: str
    locations: tuple[str, ...]
    fields: tuple[tuple[str, str], ...]


def gemini_exam_math_repair_v1_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "question_key": {"type": "string"},
            "patches": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "field_location": {"type": "string"},
                        "corrected_text": {"type": "string"},
                    },
                    "required": ["field_location", "corrected_text"],
                },
            },
        },
        "required": ["question_key", "patches"],
    }


def build_math_repair_request(
    bundle: GeneratedQuestionBundle,
    locations: tuple[str, ...],
) -> MathRepairRequest:
    if not locations or len(locations) != len(set(locations)):
        raise ExamMathRepairError("invalid_requested_locations", "locations")
    fields: list[tuple[str, str]] = []
    for location in locations:
        fields.append((location, _field_text(bundle, location)))
    return MathRepairRequest(
        question_key=bundle.question.question_id,
        locations=locations,
        fields=tuple(fields),
    )


def apply_math_repair(
    original: GeneratedQuestionBundle,
    request: MathRepairRequest,
    wire: GeminiExamMathRepairWireV1,
) -> GeneratedQuestionBundle:
    if wire.question_key != request.question_key:
        raise ExamMathRepairError("question_key_mismatch", "question_key")
    returned_locations = [item.field_location for item in wire.patches]
    if len(returned_locations) != len(set(returned_locations)):
        raise ExamMathRepairError("duplicate_patch_location", "patches")
    if set(returned_locations) != set(request.locations):
        raise ExamMathRepairError("patch_scope_mismatch", "patches")

    question = original.question
    solution = original.solution
    original_question = question.model_dump(mode="json")
    original_solution = solution.model_dump(mode="json")
    for patch in wire.patches:
        old = _field_text(original, patch.field_location)
        if _content_signature(old) != _content_signature(patch.corrected_text):
            raise ExamMathRepairError(
                "material_content_changed", patch.field_location
            )
        if patch.field_location == "question_text":
            data = [
                patch.corrected_text if item == question.prompt else item
                for item in question.provided_formulas_data
            ]
            question = question.model_copy(
                update={
                    "prompt": patch.corrected_text,
                    "provided_formulas_data": data,
                }
            )
        elif patch.field_location == "correct_answer":
            solution = solution.model_copy(
                update={"final_answer": patch.corrected_text}
            )
        else:
            index = _step_index(patch.field_location)
            if index >= len(solution.worked_steps):
                raise ExamMathRepairError(
                    "invalid_solution_step_index", patch.field_location
                )
            steps = list(solution.worked_steps)
            steps[index] = patch.corrected_text
            solution = solution.model_copy(update={"worked_steps": steps})

    _verify_immutable_fields(original_question, question.model_dump(mode="json"))
    _verify_immutable_solution_fields(
        original_solution, solution.model_dump(mode="json"), request.locations
    )
    return GeneratedQuestionBundle(question=question, solution=solution)


def _field_text(bundle: GeneratedQuestionBundle, location: str) -> str:
    if location == "question_text":
        return bundle.question.prompt
    if location == "correct_answer":
        return bundle.solution.final_answer
    if _ALLOWED_LOCATION.fullmatch(location) and location.startswith("solution_steps["):
        index = _step_index(location)
        if index >= len(bundle.solution.worked_steps):
            raise ExamMathRepairError("invalid_solution_step_index", location)
        return bundle.solution.worked_steps[index]
    raise ExamMathRepairError("unallowlisted_patch_location", location)


def _step_index(location: str) -> int:
    return int(location.removeprefix("solution_steps[").removesuffix("]"))


def _content_signature(value: str) -> str:
    """Remove formatting-only syntax while retaining academic content exactly."""

    normalized = value.replace("\\*", "*").replace("$", "")
    normalized = re.sub(r"\\(?=[A-Za-z])", "", normalized)
    normalized = normalized.replace("{", "").replace("}", "")
    return " ".join(normalized.split())


def _verify_immutable_fields(before: dict[str, Any], after: dict[str, Any]) -> None:
    allowed = {"prompt", "provided_formulas_data"}
    if {key: value for key, value in before.items() if key not in allowed} != {
        key: value for key, value in after.items() if key not in allowed
    }:
        raise ExamMathRepairError("immutable_question_field_changed", "question")


def _verify_immutable_solution_fields(
    before: dict[str, Any], after: dict[str, Any], locations: tuple[str, ...]
) -> None:
    allowed: set[str] = set()
    if "correct_answer" in locations:
        allowed.add("final_answer")
    if any(item.startswith("solution_steps[") for item in locations):
        allowed.add("worked_steps")
    if {key: value for key, value in before.items() if key not in allowed} != {
        key: value for key, value in after.items() if key not in allowed
    }:
        raise ExamMathRepairError("immutable_solution_field_changed", "solution")
