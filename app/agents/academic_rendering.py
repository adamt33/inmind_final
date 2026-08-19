"""Shared presentation rules for grounded academic specialist output."""

from __future__ import annotations

from collections.abc import Iterable

LATEX_MARKDOWN_INSTRUCTION = (
    "MATH RENDERING: Write every mathematical expression as valid LaTeX. "
    "Use $...$ for inline mathematics and $$...$$ for display mathematics. "
    "The structured response is JSON: encode every LaTeX backslash as a JSON "
    "escaped backslash. For example, write \\\\frac, \\\\alpha, \\\\mathcal, "
    "and \\\\longleftrightarrow in the JSON so the decoded text retains "
    "\\frac, \\alpha, \\mathcal, and \\longleftrightarrow. Preserve exponents, "
    "subscripts, transforms, and derivatives. Do not escape mathematical "
    "operators inside LaTeX and never write \\* for multiplication. Keep "
    "ordinary prose outside the delimiters. "
    "Do not guess or convert unsupported formulas."
)

_EMPTY_LIMITATION_LABELS = frozenset(
    {
        "none",
        "no limitation",
        "no limitations",
        "no fallback was required",
        "no fallback required",
        "not applicable",
        "n/a",
    }
)


def meaningful_limitations(values: Iterable[str]) -> list[str]:
    """Return substantive limitations without inventing or rewriting content."""

    result: list[str] = []
    for value in values:
        cleaned = " ".join(str(value or "").split())
        normalized = cleaned.casefold().rstrip(".")
        if cleaned and normalized not in _EMPTY_LIMITATION_LABELS:
            result.append(cleaned)
    return result


def validate_latex_transport(values: Iterable[str]) -> None:
    """Reject transport-corrupted LaTeX without rewriting academic content."""

    forbidden_controls = {
        character
        for codepoint in (*range(0, 9), 11, 12, *range(14, 32))
        if (character := chr(codepoint))
    }
    for value in values:
        text = str(value or "")
        if any(character in text for character in forbidden_controls):
            raise ValueError("academic text contains a control character")
        if r"\*" in text:
            raise ValueError("LaTeX operators must not be escaped as plain text")
        in_math = False
        index = 0
        while index < len(text):
            character = text[index]
            if character == "$" and (index == 0 or text[index - 1] != "\\"):
                delimiter_length = 2 if text[index : index + 2] == "$$" else 1
                in_math = not in_math
                index += delimiter_length
                continue
            if in_math and character in {"\n", "\r", "\t"}:
                raise ValueError("LaTeX content was corrupted during JSON transport")
            index += 1
