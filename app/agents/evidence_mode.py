"""Explicit, per-turn academic evidence-mode selection.

This detector recognizes only general requests to inspect visual material.  It
contains no course, document, topic, benchmark, or expected-answer rules.
"""

from __future__ import annotations

import re
from typing import Literal, cast

EvidenceMode = Literal["text", "hybrid"]
EvidenceModeReason = Literal[
    "default_text",
    "explicit_visual_request",
    "api_override",
    "uploaded_attachment",
]

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+", re.I)
_VISUAL_NOUNS = frozenset(
    {
        "architecture",
        "chart",
        "circuit",
        "curve",
        "curves",
        "diagram",
        "drawing",
        "figure",
        "figures",
        "graph",
        "image",
        "images",
        "layout",
        "page",
        "pages",
        "plot",
        "schematic",
        "slide",
        "slides",
        "table",
        "tables",
        "visual",
        "visuals",
        "waveform",
    }
)
_LOCATION_NOUNS = frozenset({"page", "pages", "slide", "slides"})
_VISUAL_ACTIONS = frozenset(
    {
        "analyze",
        "analyse",
        "compare",
        "examine",
        "inspect",
        "interpret",
        "look",
        "read",
        "retry",
        "show",
        "use",
        "view",
    }
)
_RETRY_TERMS = frozenset({"again", "previous", "reconsider", "retry", "revisit"})
_VISUAL_ACTION_STEMS = frozenset(
    {"analy", "compar", "examin", "inspect", "interpret", "look", "read", "show", "view"}
)
_VISUAL_NOUN_STEMS = frozenset(
    {
        "architect",
        "chart",
        "circuit",
        "curve",
        "diagram",
        "figur",
        "graph",
        "imag",
        "plot",
        "table",
        "visual",
        "waveform",
    }
)
_RETRY_STEMS = frozenset({"reconsider", "retr", "revisit"})
_LOCATION_ACTION_STEMS = frozenset({"examin", "inspect", "look", "retr", "view"})


def _tokens(value: str) -> set[str]:
    return {token.casefold() for token in _TOKEN_PATTERN.findall(value)}


def _contains_stem(tokens: set[str], stems: frozenset[str]) -> bool:
    return any(token.startswith(stem) for token in tokens for stem in stems)


def explicit_visual_request(value: str) -> bool:
    """Return whether the complete request explicitly asks to inspect visuals."""

    tokens = _tokens(value)
    has_visual_action = bool(tokens & _VISUAL_ACTIONS) or _contains_stem(
        tokens, _VISUAL_ACTION_STEMS
    )
    if {"visual", "evidence"} <= tokens:
        return True
    strong_visuals = _VISUAL_NOUNS - _LOCATION_NOUNS
    has_visual_object = bool(tokens & strong_visuals) or _contains_stem(
        tokens, _VISUAL_NOUN_STEMS
    )
    if has_visual_object and has_visual_action:
        return True
    if tokens & _LOCATION_NOUNS and (
        bool(tokens & {"examine", "inspect", "look", "retry", "view"})
        or _contains_stem(tokens, _LOCATION_ACTION_STEMS)
    ):
        return True
    return bool(
        tokens & _LOCATION_NOUNS
        and tokens & {"use", "read"}
        and tokens & {"evidence", "lecture", "retrieved", "visual"}
    )


def visual_retry_request(value: str) -> bool:
    """Identify an explicit visual retry without interpreting academic content."""

    tokens = _tokens(value)
    return explicit_visual_request(value) and bool(
        tokens & _RETRY_TERMS or _contains_stem(tokens, _RETRY_STEMS)
    )


def select_evidence_mode(
    question: str,
    *,
    override: str | None = None,
) -> tuple[EvidenceMode, EvidenceModeReason]:
    """Select the strict mode; the default remains text for every new turn."""

    if override is not None:
        cleaned = override.strip().casefold()
        if cleaned not in {"text", "hybrid"}:
            raise ValueError("invalid_evidence_mode")
        return cast(EvidenceMode, cleaned), "api_override"
    if explicit_visual_request(question):
        return "hybrid", "explicit_visual_request"
    return "text", "default_text"
