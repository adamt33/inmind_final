"""Deterministic response-language selection and validation.

The functions in this module inspect only user-visible text. Retrieved
evidence never influences the selected response language.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass
from typing import Literal

ResponseLanguage = Literal["en", "ar"]
ResponseLanguageOverride = Literal["auto", "en", "ar"]

_URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)\S+")
_CITATION_RE = re.compile(
    r"(?i)(?:\[\s*S\d+\s*\]|\(\s*S\d+\s*\)|\bS\d+\b)"
)
_UUID_RE = re.compile(
    r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[1-5][0-9a-f]{3}-"
    r"[89ab][0-9a-f]{3}-[0-9a-f]{12}\b"
)
_FILENAME_RE = re.compile(
    r"(?i)(?:[A-Za-z]:[\\/])?(?:[^\s/\\]+[\\/])*"
    r"[^\s/\\]+\.(?:pdf|docx?|pptx?|xlsx?|txt|json|png|jpe?g)\b"
)
_TECHNICAL_IDENTIFIER_RE = re.compile(
    r"\b(?:[A-Z]{2,}\d*|[A-Za-z]+[-_]\d+[A-Za-z0-9_-]*|"
    r"[A-Za-z]+\d+[A-Za-z0-9_-]*)\b"
)


@dataclass(frozen=True)
class LanguageSelection:
    """The deterministic language decision for one user question."""

    target_language: ResponseLanguage
    detected_question_language: str
    arabic_character_count: int
    latin_character_count: int
    measured_dominant_script: str
    explicit_override_applied: bool
    reason: str

    def as_dict(self) -> dict[str, str | int | bool]:
        return asdict(self)


@dataclass(frozen=True)
class LanguageValidation:
    """A script-dominance check for one generated answer."""

    target_language: ResponseLanguage
    arabic_character_count: int
    latin_character_count: int
    measured_dominant_script: str
    passed: bool
    reason: str

    def as_dict(self) -> dict[str, str | int | bool]:
        return asdict(self)


def _is_arabic_letter(character: str) -> bool:
    codepoint = ord(character)
    return character.isalpha() and (
        0x0600 <= codepoint <= 0x06FF
        or 0x0750 <= codepoint <= 0x077F
        or 0x08A0 <= codepoint <= 0x08FF
        or 0xFB50 <= codepoint <= 0xFDFF
        or 0xFE70 <= codepoint <= 0xFEFF
    )


def _is_latin_letter(character: str) -> bool:
    return character.isalpha() and "LATIN" in unicodedata.name(character, "")


def strip_ignored_language_content(text: str) -> str:
    """Remove content that should not influence script measurement."""

    cleaned = _URL_RE.sub(" ", text)
    cleaned = _CITATION_RE.sub(" ", cleaned)
    cleaned = _UUID_RE.sub(" ", cleaned)
    cleaned = _FILENAME_RE.sub(" ", cleaned)
    return _TECHNICAL_IDENTIFIER_RE.sub(" ", cleaned)


def script_character_counts(text: str) -> tuple[int, int]:
    """Return Arabic and Latin alphabetic-character counts."""

    cleaned = strip_ignored_language_content(text)
    return (
        sum(_is_arabic_letter(character) for character in cleaned),
        sum(_is_latin_letter(character) for character in cleaned),
    )


def _dominant_script(arabic_count: int, latin_count: int) -> str:
    if arabic_count > latin_count:
        return "arabic"
    if latin_count > arabic_count:
        return "latin"
    if arabic_count == 0:
        return "none"
    return "tie"


def determine_response_language(
    question: str,
    explicit_override: ResponseLanguageOverride | None = None,
) -> LanguageSelection:
    """Choose English or Arabic from the question, never from evidence."""

    override = explicit_override or "auto"
    if override not in {"auto", "en", "ar"}:
        raise ValueError("response language must be auto, en, or ar")

    arabic_count, latin_count = script_character_counts(question)
    dominant = _dominant_script(arabic_count, latin_count)
    if override in {"en", "ar"}:
        return LanguageSelection(
            target_language=override,
            detected_question_language=(
                "arabic" if dominant == "arabic" else "english"
                if dominant == "latin"
                else "mixed_or_unknown"
            ),
            arabic_character_count=arabic_count,
            latin_character_count=latin_count,
            measured_dominant_script=dominant,
            explicit_override_applied=True,
            reason="A valid explicit response-language override was applied.",
        )

    if arabic_count > latin_count:
        detected = (
            "arabic"
            if latin_count == 0
            else "mixed_arabic_dominant"
        )
        target: ResponseLanguage = "ar"
        reason = "Arabic-script letters dominate the user question."
    elif latin_count > arabic_count:
        detected = (
            "english"
            if arabic_count == 0
            else "mixed_english_dominant"
        )
        target = "en"
        reason = (
            "Latin-script letters dominate the user question; the current "
            "English-Arabic scope maps Latin dominance to English."
        )
    else:
        # Deterministic fallback: the first meaningful alphabetic script wins.
        first_script = next(
            (
                "ar" if _is_arabic_letter(character) else "en"
                for character in strip_ignored_language_content(question)
                if _is_arabic_letter(character)
                or _is_latin_letter(character)
            ),
            "en",
        )
        target = first_script
        detected = (
            "mixed_tie_arabic_fallback"
            if target == "ar" and arabic_count
            else "mixed_tie_english_fallback"
            if latin_count
            else "unknown_english_fallback"
        )
        reason = (
            "The script counts tied, so the first meaningful alphabetic "
            "script was used; questions without letters fall back to English."
        )

    return LanguageSelection(
        target_language=target,
        detected_question_language=detected,
        arabic_character_count=arabic_count,
        latin_character_count=latin_count,
        measured_dominant_script=dominant,
        explicit_override_applied=False,
        reason=reason,
    )


def answer_matches_target_language(
    answer: str,
    target_language: ResponseLanguage,
) -> LanguageValidation:
    """Require clear target-script dominance while tolerating brief terms."""

    if target_language not in {"en", "ar"}:
        raise ValueError("target language must be en or ar")
    arabic_count, latin_count = script_character_counts(answer)
    dominant = _dominant_script(arabic_count, latin_count)
    target_count = latin_count if target_language == "en" else arabic_count
    foreign_count = arabic_count if target_language == "en" else latin_count

    if target_count == 0:
        passed = False
        reason = "The answer contains no letters in the target script."
    elif foreign_count == 0:
        passed = True
        reason = "Only the target script remains after ignored content."
    else:
        passed = (
            target_count >= 1.5 * foreign_count
            and target_count - foreign_count >= 3
        )
        reason = (
            "The target script clearly dominates (at least 1.5x and by "
            "three letters)."
            if passed
            else (
                "The target script does not clearly dominate by the "
                "documented 1.5x and three-letter margin."
            )
        )

    return LanguageValidation(
        target_language=target_language,
        arabic_character_count=arabic_count,
        latin_character_count=latin_count,
        measured_dominant_script=dominant,
        passed=passed,
        reason=reason,
    )


def target_language_instruction(language: ResponseLanguage) -> str:
    """Return the high-priority generation instruction for a target language."""

    if language == "en":
        return (
            "TARGET RESPONSE LANGUAGE: English\n"
            "Answer entirely in English because the user's question is "
            "English or English-dominant. The evidence may be in Arabic; "
            "translate its meaning faithfully into English. Do not answer "
            "in Arabic merely because the evidence is Arabic. Preserve "
            "necessary technical terms, names, and citation identifiers. "
            "Do not add information absent from the evidence."
        )
    return (
        "TARGET RESPONSE LANGUAGE: Arabic\n"
        "Answer in Arabic because the user's question is Arabic or "
        "Arabic-dominant. Do not switch to English because evidence or "
        "technical terminology is English. Preserve necessary technical "
        "terms, names, and citation identifiers. Do not add information "
        "absent from the evidence."
    )


def abstention_answer(language: ResponseLanguage) -> str:
    """Preserve the existing refusal semantics in the selected language."""

    if language == "ar":
        return "لا أستطيع الإجابة عن هذا من مواد المقرر المتاحة."
    return "I cannot answer this from the provided course materials."
