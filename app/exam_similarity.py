"""Private deterministic anti-copy checks for generated exam questions."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable

import fitz

from app.exam_contracts import SimilarityDecision


CALIBRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "exam_similarity_calibration_v2.json"
)
DIVERSITY_CALIBRATION_PATH = (
    Path(__file__).resolve().parents[1]
    / "configs"
    / "exam_diversity_calibration_v3.json"
)


def _load_calibration() -> dict[str, object]:
    try:
        value = json.loads(CALIBRATION_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise RuntimeError("The exam similarity calibration is unavailable.") from None
    required = {
        "rule_version": str,
        "lexical_reject_threshold": (int, float),
        "shingle_reject_threshold": (int, float),
        "mathematical_structure_reject_score": (int, float),
        "trivial_numerical_substitution_reject_score": (int, float),
    }
    if not isinstance(value, dict) or any(
        key not in value or not isinstance(value[key], expected)
        for key, expected in required.items()
    ):
        raise RuntimeError("The exam similarity calibration is invalid.")
    if value.get("historical_text_included") is not False:
        raise RuntimeError("The exam similarity calibration is unsafe.")
    for key in required:
        if key == "rule_version":
            continue
        if not 0.0 <= float(value[key]) <= 1.0:
            raise RuntimeError("The exam similarity calibration is invalid.")
    return value


_CALIBRATION = _load_calibration()
RULE_VERSION = str(_CALIBRATION["rule_version"])
LEXICAL_REJECT_THRESHOLD = float(_CALIBRATION["lexical_reject_threshold"])
SHINGLE_REJECT_THRESHOLD = float(_CALIBRATION["shingle_reject_threshold"])
MATH_REJECT_SCORE = float(_CALIBRATION["mathematical_structure_reject_score"])
NUMBER_REJECT_SCORE = float(
    _CALIBRATION["trivial_numerical_substitution_reject_score"]
)
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z])[-+]?\d+(?:\.\d+)?")
TOKEN_PATTERN = re.compile(r"[a-z0-9]+|[+*/=^()-]", re.IGNORECASE)
MATH_TOKEN_PATTERN = re.compile(
    r"\\[A-Za-z]+|[A-Za-z](?:\[[^\]]+\])?|[-+*/=^()]|\d+(?:\.\d+)?"
)


def _load_diversity_calibration() -> dict[str, object]:
    try:
        value = json.loads(DIVERSITY_CALIBRATION_PATH.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise RuntimeError("The exam diversity calibration is unavailable.") from None
    if (
        not isinstance(value, dict)
        or value.get("rule_version") != "signals-within-exam-diversity-v3"
        or value.get("historical_text_included") is not False
    ):
        raise RuntimeError("The exam diversity calibration is invalid.")
    for key in ("task_overlap_threshold", "concept_overlap_threshold"):
        if not isinstance(value.get(key), (int, float)) or not 0 <= float(value[key]) <= 1:
            raise RuntimeError("The exam diversity calibration is invalid.")
    return value


_DIVERSITY = _load_diversity_calibration()
DIVERSITY_RULE_VERSION = str(_DIVERSITY["rule_version"])
TASK_OVERLAP_THRESHOLD = float(_DIVERSITY["task_overlap_threshold"])
CONCEPT_OVERLAP_THRESHOLD = float(_DIVERSITY["concept_overlap_threshold"])
_ACTION_STEMS = {
    "calculat", "comput", "determin", "deriv", "evaluat", "explain",
    "find", "identif", "interpret", "prov", "show", "sketch", "stat",
}
_TASK_STOP = {
    "a", "an", "and", "are", "as", "at", "by", "for", "from", "given",
    "in", "is", "its", "of", "on", "or", "signal", "system", "the", "to",
    "using", "with",
}


def _normalized(value: str) -> str:
    return " ".join(TOKEN_PATTERN.findall(value.casefold()))


def _number_template(value: str) -> str:
    return NUMBER_PATTERN.sub("<number>", _normalized(value))


def _shingles(value: str, size: int = 3) -> frozenset[tuple[str, ...]]:
    tokens = _normalized(value).split()
    if len(tokens) < size:
        return frozenset({tuple(tokens)}) if tokens else frozenset()
    return frozenset(tuple(tokens[index : index + size]) for index in range(len(tokens) - size + 1))


def _math_signature(value: str) -> str:
    regions = re.findall(r"\${1,2}(.+?)\${1,2}", value, flags=re.DOTALL)
    if not regions and not re.search(r"[=^]|\\(?:frac|sum|int|mathcal)", value):
        return ""
    tokens = MATH_TOKEN_PATTERN.findall(" ".join(regions) if regions else value)
    normalized = ["<number>" if NUMBER_PATTERN.fullmatch(token) else token.casefold() for token in tokens]
    return " ".join(normalized) if len(normalized) >= 4 else ""


def _jaccard(left: frozenset[object], right: frozenset[object]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 0.0


@dataclass(frozen=True)
class _PrivateQuestionFingerprint:
    digest: str
    normalized: str
    number_template: str
    shingles: frozenset[tuple[str, ...]]
    math_signature: str
    source_category: str


class PrivateQuestionInventory:
    """Keep historical representations private and expose safe decisions only."""

    def __init__(self, questions: Iterable[tuple[str, str]] = ()) -> None:
        self.__items: list[_PrivateQuestionFingerprint] = []
        for text, category in questions:
            self.add(text, source_category=category)

    def add(self, text: str, *, source_category: str) -> None:
        normalized = _normalized(text)
        if not normalized:
            raise ValueError("private comparison text must not be blank")
        self.__items.append(
            _PrivateQuestionFingerprint(
                digest=hashlib.sha256(normalized.encode("utf-8")).hexdigest(),
                normalized=normalized,
                number_template=_number_template(text),
                shingles=_shingles(text),
                math_signature=_math_signature(text),
                source_category=source_category,
            )
        )

    @property
    def count(self) -> int:
        return len(self.__items)

    def compare(self, candidate: str) -> SimilarityDecision:
        normalized = _normalized(candidate)
        if not normalized:
            return _decision("high_lexical_overlap", 1.0, accepted=False)
        digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
        template = _number_template(candidate)
        shingles = _shingles(candidate)
        math_signature = _math_signature(candidate)
        strongest = 0.0
        category = "none"
        for item in self.__items:
            if digest == item.digest:
                return _decision("exact_match", 1.0, accepted=False)
            lexical = SequenceMatcher(None, normalized, item.normalized).ratio()
            shingle_score = _jaccard(shingles, item.shingles)
            overlap = max(lexical, shingle_score)
            if template == item.number_template and normalized != item.normalized:
                return _decision(
                    "trivial_numerical_substitution",
                    max(overlap, NUMBER_REJECT_SCORE),
                    accepted=False,
                )
            if shingle_score >= SHINGLE_REJECT_THRESHOLD or lexical >= LEXICAL_REJECT_THRESHOLD:
                return _decision("high_lexical_overlap", overlap, accepted=False)
            if overlap > strongest:
                strongest = overlap
                category = "none"
        return _decision(category, strongest, accepted=True)


def load_private_signals_question_inventory(
    *,
    source_root: Path = Path("data/source_documents"),
) -> PrivateQuestionInventory:
    """Build an in-memory-only inventory from audited question artifacts.

    Solution artifacts are excluded. Text and fingerprints are never returned
    through API models, graph state, diagnostics, or persisted exam artifacts.
    """

    inventory = PrivateQuestionInventory()
    folders = (
        (source_root / "Signals Exams", "past_exam"),
        (source_root / "Signals Assignments", "assignment"),
    )
    for folder, category in folders:
        if not folder.is_dir():
            continue
        for path in sorted(folder.glob("*.pdf")):
            if "solution" in path.stem.casefold():
                continue
            try:
                with fitz.open(path) as document:
                    for page in document:
                        for block in page.get_text("blocks"):
                            text = " ".join(str(block[4]).split())
                            if 8 <= len(_normalized(text).split()) <= 220:
                                inventory.add(text, source_category=category)
            except (fitz.FileDataError, fitz.EmptyFileError, OSError):
                continue
    return inventory


def compare_within_exam(
    prompts: list[str],
    *,
    required_outputs: list[str] | None = None,
) -> dict[int, SimilarityDecision]:
    """Reject repeated tasks, not shared formulas or subject vocabulary.

    When available, immutable blueprint outputs are compared directly. Generated
    prose never creates a new required output. Formula signatures are retained as
    private diagnostics but are never sufficient to reject a question.
    """

    if required_outputs is not None and len(required_outputs) != len(prompts):
        raise ValueError("required output count must match prompt count")
    decisions: dict[int, SimilarityDecision] = {}
    for index, prompt in enumerate(prompts):
        decision = _decision("none", 0.0, accepted=True)
        for prior_index, prior in enumerate(prompts[:index]):
            if _normalized(prior) == _normalized(prompt):
                decision = _decision(
                    "within_exam_duplicate",
                    1.0,
                    accepted=False,
                    rule_version=DIVERSITY_RULE_VERSION,
                )
                break
            structural_score = _task_similarity(
                prior,
                prompt,
                left_output=(required_outputs[prior_index] if required_outputs else ""),
                right_output=(required_outputs[index] if required_outputs else ""),
            )
            if structural_score >= TASK_OVERLAP_THRESHOLD:
                decision = _decision(
                    "within_exam_duplicate",
                    structural_score,
                    accepted=False,
                    rule_version=DIVERSITY_RULE_VERSION,
                )
                break
        if not decision.accepted:
            decision = SimilarityDecision(
                category="within_exam_duplicate",
                score=decision.score,
                safe_band="reject",
                accepted=False,
                rule_version=(
                    decision.rule_version
                    if decision.rule_version == DIVERSITY_RULE_VERSION
                    else RULE_VERSION
                ),
            )
            decisions[index] = decision
    return decisions


def _task_similarity(
    left: str,
    right: str,
    *,
    left_output: str = "",
    right_output: str = "",
) -> float:
    left_actions, left_concepts = _task_fingerprint(left)
    right_actions, right_concepts = _task_fingerprint(right)
    left_results = _output_fingerprint(left_output or left)
    right_results = _output_fingerprint(right_output or right)
    action = _jaccard(frozenset(left_actions), frozenset(right_actions))
    result = _jaccard(frozenset(left_results), frozenset(right_results))
    concept = _jaccard(frozenset(left_concepts), frozenset(right_concepts))
    number_template_match = _number_template(left) == _number_template(right)
    if not left_actions & right_actions or result < 0.5:
        return 0.0
    score = 0.4 * action + 0.4 * result + 0.2 * concept
    if number_template_match:
        score = max(score, 0.93)
    elif result >= 0.5 and concept >= CONCEPT_OVERLAP_THRESHOLD:
        score = max(score, 0.72)
    return round(score, 4)


def _task_fingerprint(value: str) -> tuple[set[str], set[str]]:
    tokens = re.findall(r"[a-z]+", _number_template(value))
    stems = {token[:6] for token in tokens if len(token) > 2}
    actions = {
        stem
        for stem in stems
        if any(stem.startswith(item[:6]) or item.startswith(stem) for item in _ACTION_STEMS)
    }
    concepts = {
        stem
        for stem in stems
        if stem not in actions
        and not any(stem.startswith(item[:6]) for item in _TASK_STOP)
    }
    return actions, concepts


def _output_fingerprint(value: str) -> set[str]:
    tokens = re.findall(r"[a-z]+", _number_template(value))
    stems = {token[:6] for token in tokens if len(token) > 2}
    return {
        stem
        for stem in stems
        if not any(
            stem.startswith(item[:6]) or item.startswith(stem)
            for item in _ACTION_STEMS
        )
        and not any(stem.startswith(item[:6]) for item in _TASK_STOP)
    }


def _decision(
    category: str,
    score: float,
    *,
    accepted: bool,
    rule_version: str = RULE_VERSION,
) -> SimilarityDecision:
    return SimilarityDecision(
        category=category,
        score=round(min(max(score, 0.0), 1.0), 4),
        safe_band="low" if accepted and score < 0.65 else "review" if accepted else "reject",
        accepted=accepted,
        rule_version=rule_version,
    )
