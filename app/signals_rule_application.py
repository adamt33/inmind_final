"""Deterministic evidence planning for Signals transform-rule applications.

The planner never contains transform pairs or answers. It identifies which
lecture rule families a student's expression asks CoursePilot to apply, then
produces bounded retrieval queries for those rules.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

SIGNALS_COURSE = "Signals and Systems"
SIGNALS_RULE_ROUTE_VERSION = "signals-rule-coverage-v1"
MAX_RULE_QUERIES = 3
MAX_EVIDENCE_UNITS = 5

TransformFamily = Literal["fourier", "laplace", "z_transform"]
RuleFamily = Literal[
    "transform_pair",
    "time_scaling",
    "time_shift",
    "duality",
    "convolution",
    "differentiation",
    "integration",
    "frequency_shift",
]

_TRANSFORM_FAMILIES: tuple[tuple[TransformFamily, tuple[str, ...]], ...] = (
    ("fourier", ("fourier transform", "fourier", " ft ")),
    ("laplace", ("laplace transform", "laplace")),
    ("z_transform", ("z-transform", "z transform", "ztransform")),
)
_APPLICATION_TERMS = frozenset(
    {
        "apply",
        "calculate",
        "compute",
        "derive",
        "determine",
        "evaluate",
        "find",
        "obtain",
        "transform",
    }
)
_RULE_TERMS: tuple[tuple[RuleFamily, tuple[str, ...]], ...] = (
    (
        "time_scaling",
        (
            "time scaling",
            "time-scaling",
            "time scaling property",
            "time-scaling property",
            "scaled in time",
            "time compression",
            "time expansion",
        ),
    ),
    (
        "time_shift",
        (
            "time shift",
            "time-shift",
            "time shifting",
            "time-shifting",
            "shifted in time",
            "time delay",
            "time advance",
            "delayed",
        ),
    ),
    ("duality", ("duality", "dual property")),
    ("convolution", ("convolution", "convolve", "convolved")),
    (
        "differentiation",
        ("differentiation", "derivative", "differentiate"),
    ),
    ("integration", ("integration", "integral", "integrate")),
    (
        "frequency_shift",
        (
            "frequency shift",
            "frequency-shift",
            "modulation",
            "modulated",
        ),
    ),
)
_SYMBOLIC_TIME_SHIFT = re.compile(
    r"(?:\(|\[)\s*[tn]\s*[+-]\s*(?:\d+(?:\.\d+)?|[a-z])",
    re.IGNORECASE,
)
_SYMBOLIC_TIME_SCALING = re.compile(
    r"(?<![a-z0-9_])(?:\d+(?:\.\d+)?|[a-z])\s*(?:\*\s*)?"
    r"\(\s*[tn]\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SignalsRuleQueryPlan:
    """One safe, answer-free Signals retrieval plan."""

    transform_family: TransformFamily
    rule_families: tuple[RuleFamily, ...]
    queries: tuple[str, ...]

    def safe_metadata(self) -> dict[str, Any]:
        return {
            "signals_rule_route_version": SIGNALS_RULE_ROUTE_VERSION,
            "transform_family": self.transform_family,
            "required_rule_families": list(self.rule_families),
            "rule_query_count": len(self.queries),
        }


def _normalized(value: str) -> str:
    return " ".join(value.casefold().replace("_", " ").split())


def _transform_family(question: str) -> TransformFamily | None:
    padded = f" {_normalized(question)} "
    for family, markers in _TRANSFORM_FAMILIES:
        if any(marker in padded for marker in markers):
            return family
    return None


def _is_application_request(question: str, family: TransformFamily) -> bool:
    normalized = _normalized(question)
    tokens = set(re.findall(r"[a-z]+", normalized))
    family_name = {
        "fourier": "fourier transform",
        "laplace": "laplace transform",
        "z_transform": "z transform",
    }[family]
    direct_pair_request = bool(
        re.search(
            rf"(?:what\s+is\s+|find\s+|derive\s+|compute\s+|calculate\s+)"
            rf"(?:the\s+)?{re.escape(family_name)}\s+of\b",
            normalized,
        )
    )
    has_expression = bool(re.search(r"[a-z]+\s*[\(\[][^\)\]]+[\)\]]", question))
    has_property = any(
        marker in normalized for _, markers in _RULE_TERMS for marker in markers
    )
    return direct_pair_request or has_property or (
        bool(tokens & _APPLICATION_TERMS) and has_expression
    )


def _rule_families(question: str) -> tuple[RuleFamily, ...]:
    normalized = _normalized(question)
    selected: list[RuleFamily] = []
    for family, markers in _RULE_TERMS:
        if any(marker in normalized for marker in markers):
            selected.append(family)
    if _SYMBOLIC_TIME_SCALING.search(question) and "time_scaling" not in selected:
        selected.append("time_scaling")
    if _SYMBOLIC_TIME_SHIFT.search(question) and "time_shift" not in selected:
        selected.append("time_shift")
    return tuple(selected[:MAX_RULE_QUERIES])


def build_signals_rule_query_plan(
    *, question: str, course: str | None
) -> SignalsRuleQueryPlan | None:
    """Return a bounded plan only for exact-course transform applications."""

    if course != SIGNALS_COURSE:
        return None
    family = _transform_family(question)
    if family is None or not _is_application_request(question, family):
        return None
    rules = ("transform_pair", *_rule_families(question))[:MAX_RULE_QUERIES]
    family_label = {
        "fourier": "Fourier transform",
        "laplace": "Laplace transform",
        "z_transform": "Z-transform",
    }[family]
    rule_labels = {
        "transform_pair": (
            "transform pairs and duality property"
            if family == "fourier"
            else "transform pairs table"
        ),
        "time_scaling": "time-scaling property",
        "time_shift": "time-shifting property",
        "duality": "duality property",
        "convolution": "convolution property",
        "differentiation": "differentiation property",
        "integration": "integration property",
        "frequency_shift": "frequency-shifting modulation property",
    }
    return SignalsRuleQueryPlan(
        transform_family=family,
        rule_families=rules,
        queries=tuple(f"{family_label} {rule_labels[rule]}" for rule in rules),
    )


def _evidence_key(item: Mapping[str, Any]) -> tuple[str, str, str]:
    unit = item.get(
        "authoritative_unit_number",
        item.get("unit_number", item.get("page_number")),
    )
    return (
        str(item.get("document_id") or ""),
        str(item.get("citation_unit") or "page"),
        str(unit),
    )


def _rule_markers(rule: RuleFamily) -> tuple[str, ...]:
    if rule == "transform_pair":
        return ("transform pair", "duality")
    return dict(_RULE_TERMS)[rule]


def merge_signals_rule_evidence(
    *,
    primary: Sequence[Mapping[str, Any]],
    supplementary: Sequence[tuple[RuleFamily, Sequence[Mapping[str, Any]]]],
    limit: int = MAX_EVIDENCE_UNITS,
) -> tuple[list[dict[str, Any]], tuple[RuleFamily, ...]]:
    """Select coverage units first, then fill from unchanged dense rankings."""

    selected: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    covered: list[RuleFamily] = []

    def add(item: Mapping[str, Any]) -> bool:
        key = _evidence_key(item)
        if not key[0] or key in seen or len(selected) >= max(1, min(limit, 5)):
            return False
        seen.add(key)
        selected.append(dict(item))
        return True

    if primary:
        add(primary[0])
    for rule, candidates in supplementary:
        markers = _rule_markers(rule)
        matching = [
            item
            for item in candidates
            if any(
                marker in _normalized(str(item.get("text") or ""))
                for marker in markers
            )
        ]
        pool = matching or list(candidates)
        added = bool(pool) and add(pool[0])
        if matching and added:
            covered.append(rule)
    for item in primary:
        add(item)
    for _, candidates in supplementary:
        for item in candidates:
            add(item)
    return selected, tuple(covered)
