"""Privacy-first, fail-open manual observability for CoursePilot.

Only allowlisted operational metadata crosses this boundary.  Inputs and outputs
are deliberately never accepted by the public interface.
"""

from __future__ import annotations

import logging
from contextlib import ExitStack, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import perf_counter
from typing import Any, Iterator, Literal, Mapping, Protocol
from urllib.parse import urlsplit

from app.core.config import Settings

LOGGER = logging.getLogger(__name__)

ObservationType = Literal[
    "span", "agent", "tool", "generation", "retriever", "guardrail"
]

SAFE_METADATA_FIELDS = frozenset(
    {
        "app_version",
        "environment",
        "api_route",
        "request_mode",
        "active_course",
        "validated_intent",
        "selected_route",
        "specialist",
        "completion_mode",
        "evidence_mode",
        "retrieval_mode",
        "requested_top_k",
        "retrieval_unit_count",
        "candidate_count",
        "course_filtering_passed",
        "attachment_kind",
        "validated_page_count",
        "visual_unit_count",
        "citation_count",
        "provider_name",
        "model_name",
        "prompt_token_count",
        "completion_token_count",
        "total_token_count",
        "retry_count",
        "repair_count",
        "tool_name",
        "tool_status",
        "operation_category",
        "failure_category",
        "outcome_category",
        "latency_ms",
        "side_effect_type",
        "side_effect_count",
        "approval_state",
        "clarification_required",
        "feature_flags",
        "question_count",
        "question_type_categories",
        "course_skill_id",
        "course_skill_version",
        "course_skill_selection_status",
        "discipline_family",
        "supported_exercise_types",
        "total_marks",
        "pdf_available",
        "request_sent",
        "candidate_count",
        "uploaded_visual_count",
        "reassessment_attempted",
        "reassessment_reason",
        "additional_generation_count",
        "reassessment_outcome",
        "reassessment_latency_ms",
    }
)


def _safe_scalar(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float, str))


def sanitize_metadata(metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    """Return the deterministic metadata allowlist with bounded values."""

    safe: dict[str, Any] = {}
    for key, value in dict(metadata or {}).items():
        if key not in SAFE_METADATA_FIELDS:
            continue
        if _safe_scalar(value):
            safe[key] = value[:160] if isinstance(value, str) else value
        elif isinstance(value, (list, tuple)) and len(value) <= 20:
            if all(_safe_scalar(item) for item in value):
                safe[key] = [
                    item[:80] if isinstance(item, str) else item for item in value
                ]
        elif isinstance(value, Mapping) and key == "feature_flags":
            safe[key] = {
                str(flag)[:64]: enabled
                for flag, enabled in value.items()
                if isinstance(flag, str) and isinstance(enabled, bool)
            }
    return safe


def sanitized_failure_category(error: BaseException) -> str:
    """Expose only a stable exception class category, never its message."""

    name = type(error).__name__
    return name[:80] if name and name[0].isalpha() else "observability_failure"


def _is_manual_langfuse_span(span: Any) -> bool:
    """Export only observations created by this adapter, never auto-instrumentation."""

    scope = getattr(span, "instrumentation_scope", None)
    return getattr(scope, "name", None) == "langfuse-sdk"


class ObservationHandle(Protocol):
    def update(self, metadata: Mapping[str, Any] | None = None) -> None: ...

    def record_error(self, error: BaseException) -> None: ...


class Observability(Protocol):
    enabled: bool

    @contextmanager
    def root(
        self,
        name: str,
        *,
        session_id: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[ObservationHandle]: ...

    @contextmanager
    def observation(
        self,
        name: str,
        *,
        as_type: ObservationType = "span",
        metadata: Mapping[str, Any] | None = None,
        model: str | None = None,
    ) -> Iterator[ObservationHandle]: ...

    def flush_shutdown(self) -> None: ...


class _NoOpHandle:
    def update(self, metadata: Mapping[str, Any] | None = None) -> None:
        return None

    def record_error(self, error: BaseException) -> None:
        return None


_NOOP_HANDLE = _NoOpHandle()


class NoOpObservability:
    enabled = False

    @contextmanager
    def root(
        self,
        name: str,
        *,
        session_id: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[ObservationHandle]:
        token = _CURRENT_OBSERVABILITY.set(self)
        try:
            yield _NOOP_HANDLE
        finally:
            _CURRENT_OBSERVABILITY.reset(token)

    @contextmanager
    def observation(
        self,
        name: str,
        *,
        as_type: ObservationType = "span",
        metadata: Mapping[str, Any] | None = None,
        model: str | None = None,
    ) -> Iterator[ObservationHandle]:
        yield _NOOP_HANDLE

    def flush_shutdown(self) -> None:
        return None


class _LangfuseHandle:
    def __init__(self, observation: Any) -> None:
        self._observation = observation

    def update(self, metadata: Mapping[str, Any] | None = None) -> None:
        try:
            safe = sanitize_metadata(metadata)
            if safe:
                self._observation.update(metadata=safe)
        except Exception as error:
            LOGGER.warning(
                "CoursePilot observability update failed safely (%s).",
                sanitized_failure_category(error),
            )

    def record_error(self, error: BaseException) -> None:
        self.update(
            {
                "outcome_category": "failed",
                "failure_category": sanitized_failure_category(error),
            }
        )


class LangfuseObservability:
    """Small adapter around the Langfuse v4 manual observation API."""

    enabled = True

    def __init__(self, client: Any, *, environment: str) -> None:
        self._client = client
        self._environment = environment

    @contextmanager
    def root(
        self,
        name: str,
        *,
        session_id: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[ObservationHandle]:
        token = _CURRENT_OBSERVABILITY.set(self)
        started = perf_counter()
        stack = ExitStack()
        try:
            from langfuse import propagate_attributes

            stack.enter_context(
                propagate_attributes(
                    session_id=session_id,
                    trace_name=name,
                    environment=self._environment,
                )
            )
            raw = stack.enter_context(
                self._client.start_as_current_observation(
                    name=name,
                    as_type="span",
                    metadata=sanitize_metadata(metadata),
                    input=None,
                    output=None,
                )
            )
        except Exception as error:
            try:
                stack.close()
            except Exception:
                pass
            LOGGER.warning(
                "CoursePilot observability trace failed safely (%s).",
                sanitized_failure_category(error),
            )
            try:
                yield _NOOP_HANDLE
            finally:
                _CURRENT_OBSERVABILITY.reset(token)
            return
        handle = _LangfuseHandle(raw)
        try:
            yield handle
        except BaseException as error:
            handle.record_error(error)
            raise
        finally:
            handle.update(
                {"latency_ms": round((perf_counter() - started) * 1000, 3)}
            )
            try:
                stack.close()
            except Exception as error:
                LOGGER.warning(
                    "CoursePilot observability trace close failed safely (%s).",
                    sanitized_failure_category(error),
                )
            _CURRENT_OBSERVABILITY.reset(token)

    @contextmanager
    def observation(
        self,
        name: str,
        *,
        as_type: ObservationType = "span",
        metadata: Mapping[str, Any] | None = None,
        model: str | None = None,
    ) -> Iterator[ObservationHandle]:
        started = perf_counter()
        try:
            raw_context = self._client.start_as_current_observation(
                name=name,
                as_type=as_type,
                metadata=sanitize_metadata(metadata),
                model=model if as_type == "generation" else None,
                input=None,
                output=None,
            )
            raw = raw_context.__enter__()
        except Exception as error:
            LOGGER.warning(
                "CoursePilot observability child failed safely (%s).",
                sanitized_failure_category(error),
            )
            yield _NOOP_HANDLE
            return
        handle = _LangfuseHandle(raw)
        body_error: BaseException | None = None
        try:
            yield handle
        except BaseException as error:
            body_error = error
            handle.record_error(error)
            raise
        finally:
            handle.update(
                {"latency_ms": round((perf_counter() - started) * 1000, 3)}
            )
            try:
                raw_context.__exit__(
                    type(body_error) if body_error is not None else None,
                    body_error,
                    body_error.__traceback__ if body_error is not None else None,
                )
            except Exception as error:
                LOGGER.warning(
                    "CoursePilot observability child close failed safely (%s).",
                    sanitized_failure_category(error),
                )

    def flush_shutdown(self) -> None:
        for operation in (self._client.flush, self._client.shutdown):
            try:
                operation()
            except Exception as error:
                LOGGER.warning(
                    "CoursePilot observability shutdown failed safely (%s).",
                    sanitized_failure_category(error),
                )


@dataclass
class RecordedObservation:
    name: str
    as_type: str
    session_id: str | None
    metadata: dict[str, Any]
    parent: "RecordedObservation | None" = field(default=None, repr=False)
    children: list["RecordedObservation"] = field(default_factory=list)
    ended: bool = False


class _RecordingHandle:
    def __init__(self, item: RecordedObservation) -> None:
        self.item = item

    def update(self, metadata: Mapping[str, Any] | None = None) -> None:
        self.item.metadata.update(sanitize_metadata(metadata))

    def record_error(self, error: BaseException) -> None:
        self.update(
            {
                "outcome_category": "failed",
                "failure_category": sanitized_failure_category(error),
            }
        )


class RecordingObservability:
    """Deterministic in-memory implementation used only by tests."""

    enabled = True

    def __init__(self, *, fail_on_start: bool = False) -> None:
        self.records: list[RecordedObservation] = []
        self.fail_on_start = fail_on_start
        self.flush_calls = 0
        self.shutdown_calls = 0
        self._current: ContextVar[RecordedObservation | None] = ContextVar(
            "coursepilot_recording_observation", default=None
        )

    @contextmanager
    def root(
        self,
        name: str,
        *,
        session_id: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> Iterator[ObservationHandle]:
        if self.fail_on_start:
            token = _CURRENT_OBSERVABILITY.set(NoOpObservability())
            try:
                yield _NOOP_HANDLE
            finally:
                _CURRENT_OBSERVABILITY.reset(token)
            return
        item = RecordedObservation(
            name=name,
            as_type="span",
            session_id=session_id,
            metadata=sanitize_metadata(metadata),
        )
        self.records.append(item)
        current_token = self._current.set(item)
        service_token = _CURRENT_OBSERVABILITY.set(self)
        try:
            yield _RecordingHandle(item)
        finally:
            item.ended = True
            self._current.reset(current_token)
            _CURRENT_OBSERVABILITY.reset(service_token)

    @contextmanager
    def observation(
        self,
        name: str,
        *,
        as_type: ObservationType = "span",
        metadata: Mapping[str, Any] | None = None,
        model: str | None = None,
    ) -> Iterator[ObservationHandle]:
        parent = self._current.get()
        item = RecordedObservation(
            name=name,
            as_type=as_type,
            session_id=parent.session_id if parent else None,
            metadata=sanitize_metadata(metadata),
            parent=parent,
        )
        if parent is None:
            self.records.append(item)
        else:
            parent.children.append(item)
        token = self._current.set(item)
        try:
            yield _RecordingHandle(item)
        finally:
            item.ended = True
            self._current.reset(token)

    def flush_shutdown(self) -> None:
        self.flush_calls += 1
        self.shutdown_calls += 1


_NOOP_OBSERVABILITY = NoOpObservability()
_CURRENT_OBSERVABILITY: ContextVar[Observability] = ContextVar(
    "coursepilot_observability", default=_NOOP_OBSERVABILITY
)


def current_observability() -> Observability:
    return _CURRENT_OBSERVABILITY.get()


@contextmanager
def observe_current(
    name: str,
    *,
    as_type: ObservationType = "span",
    metadata: Mapping[str, Any] | None = None,
    model: str | None = None,
) -> Iterator[ObservationHandle]:
    """Create a child only when a request trace is currently active."""

    with current_observability().observation(
        name, as_type=as_type, metadata=metadata, model=model
    ) as handle:
        yield handle


def generation_usage_metadata(response: Any) -> dict[str, int]:
    """Read provider token usage when present without estimating it."""

    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        usage = getattr(response, "usage", None)
    if usage is None:
        return {}
    aliases = {
        "prompt_token_count": ("prompt_token_count", "prompt_tokens", "input_tokens"),
        "completion_token_count": (
            "candidates_token_count",
            "completion_tokens",
            "output_tokens",
        ),
        "total_token_count": ("total_token_count", "total_tokens"),
    }
    result: dict[str, int] = {}
    for target, names in aliases.items():
        for name in names:
            value = getattr(usage, name, None)
            if value is None and isinstance(usage, Mapping):
                value = usage.get(name)
            if isinstance(value, int) and value >= 0:
                result[target] = value
                break
    return result


def create_observability(settings: Settings) -> Observability:
    """Create Langfuse only for a complete, explicitly enabled configuration."""

    if not settings.langfuse_enabled:
        return NoOpObservability()
    public_key = settings.get_langfuse_public_key()
    secret_key = settings.get_langfuse_secret_key()
    if not public_key or not secret_key:
        LOGGER.warning("CoursePilot observability disabled safely (missing_credentials).")
        return NoOpObservability()
    parsed_url = urlsplit(settings.langfuse_base_url)
    if (
        parsed_url.scheme not in {"http", "https"}
        or not parsed_url.hostname
        or parsed_url.username is not None
        or parsed_url.password is not None
        or parsed_url.query
        or parsed_url.fragment
    ):
        LOGGER.warning("CoursePilot observability disabled safely (invalid_base_url).")
        return NoOpObservability()
    try:
        from langfuse import Langfuse

        client = Langfuse(
            public_key=public_key,
            secret_key=secret_key,
            base_url=settings.langfuse_base_url,
            environment=settings.langfuse_environment,
            release=settings.app_version,
            sample_rate=settings.langfuse_sample_rate,
            tracing_enabled=True,
            should_export_span=_is_manual_langfuse_span,
        )
        return LangfuseObservability(
            client, environment=settings.langfuse_environment
        )
    except Exception as error:
        LOGGER.warning(
            "CoursePilot observability disabled safely (%s).",
            sanitized_failure_category(error),
        )
        return NoOpObservability()
