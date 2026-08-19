import hashlib
import json
import re
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, field_validator

MULTI_QUERY_PROMPT_VERSION = "multi-query-decomposition-v1"


class SubqueryOutput(BaseModel):
    subqueries: list[str]

    @field_validator("subqueries")
    @classmethod
    def validate_subqueries(cls, values: list[str]) -> list[str]:
        cleaned = [re.sub(r"\s+", " ", value).strip() for value in values]
        if not 2 <= len(cleaned) <= 3:
            raise ValueError("subqueries must contain between two and three items")
        if any(not value for value in cleaned):
            raise ValueError("subqueries must not be blank")
        if len({value.casefold() for value in cleaned}) != len(cleaned):
            raise ValueError("subqueries must be distinct")
        return cleaned


DECOMPOSITION_PROMPT = """
Decompose the supplied course question into two or three focused, standalone
retrieval queries.

Requirements:
- Preserve exact acronyms, equations, symbols, entities, and technical terms.
- Make the queries cover different evidence needs in the original question.
- Do not answer the question.
- Do not introduce facts that are absent from the original question.
- Return no more than three subqueries.
- Return only structured output matching the supplied schema.

Original question:
{question}
""".strip()


def normalize_question(question: str) -> str:
    return re.sub(r"\s+", " ", question).strip().casefold()


def decomposition_cache_key(
    question: str,
    model: str,
    prompt_version: str = MULTI_QUERY_PROMPT_VERSION,
) -> str:
    source = json.dumps(
        {
            "normalized_question": normalize_question(question),
            "model": model,
            "prompt_version": prompt_version,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(source.encode("utf-8")).hexdigest()


def _safe_error(error: Exception, api_key: str) -> str:
    message = f"{type(error).__name__}: {error}"
    if api_key:
        message = message.replace(api_key, "[REDACTED]")
    return message


def _request_subqueries(
    question: str,
    model: str,
    api_key: str,
) -> SubqueryOutput:
    client = genai.Client(api_key=api_key)
    response = client.models.generate_content(
        model=model,
        contents=DECOMPOSITION_PROMPT.format(question=question),
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=SubqueryOutput,
        ),
    )
    if isinstance(response.parsed, SubqueryOutput):
        return response.parsed
    return SubqueryOutput.model_validate(response.parsed)


def _write_cache_atomically(
    cache_path: Path,
    record: dict[str, Any],
) -> None:
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            suffix=".tmp",
            prefix="coursepilot-multi-query-",
            dir=cache_path.parent,
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            json.dump(record, temporary, ensure_ascii=False, indent=2)
        temporary_path.replace(cache_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def get_subquery_record(
    *,
    question: str,
    model: str,
    api_key: str,
    cache_dir: Path,
    prompt_version: str = MULTI_QUERY_PROMPT_VERSION,
    request_fn: Callable[[str, str, str], SubqueryOutput] | None = None,
) -> tuple[dict[str, Any], bool]:
    key = decomposition_cache_key(question, model, prompt_version)
    cache_path = cache_dir / f"{key}.json"
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8")), True

    normalized = normalize_question(question)
    if not api_key.strip():
        record = {
            "cache_key": key,
            "normalized_question": normalized,
            "model": model,
            "prompt_version": prompt_version,
            "status": "failed",
            "subqueries": [],
            "error": "Gemini API key is not configured",
        }
        _write_cache_atomically(cache_path, record)
        return record, False

    try:
        requester = request_fn or _request_subqueries
        output = requester(question, model, api_key)
        record = {
            "cache_key": key,
            "normalized_question": normalized,
            "model": model,
            "prompt_version": prompt_version,
            "status": "succeeded",
            "subqueries": output.subqueries,
            "error": None,
        }
    except Exception as error:
        record = {
            "cache_key": key,
            "normalized_question": normalized,
            "model": model,
            "prompt_version": prompt_version,
            "status": "failed",
            "subqueries": [],
            "error": _safe_error(error, api_key),
        }
    _write_cache_atomically(cache_path, record)
    return record, False
