"""Lazy local inference for the fine-tuned CoursePilot intent classifier."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.intent_classifier_contract import (
    CONTEXT_FIELDS,
    INTENT_LABELS,
    CoursePilotIntent,
    serialize_classifier_input,
)


class IntentClassification(BaseModel):
    """Safe classifier result without logits, embeddings, or raw context."""

    model_config = ConfigDict(extra="forbid")

    predicted_intent: CoursePilotIntent
    confidence: float = Field(ge=0.0, le=1.0)
    model_version: str = Field(min_length=1, max_length=120)
    low_confidence: bool
    clarification_recommended: bool
    inference_latency_ms: float = Field(ge=0.0, le=60_000.0)


class IntentClassifierInput(BaseModel):
    """Only the public message and four safe boolean context flags."""

    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1, max_length=1_000)
    has_course_context: bool = False
    has_tutor_context: bool = False
    has_pending_booking: bool = False
    has_prior_academic_context: bool = False

    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str) -> str:
        cleaned = " ".join(value.split())
        if not cleaned:
            raise ValueError("message must not be blank")
        return cleaned

    def model_text(self) -> str:
        context = {field: bool(getattr(self, field)) for field in CONTEXT_FIELDS}
        return serialize_classifier_input(self.message, context)


class LocalIntentClassifier:
    """CPU-only, thread-safe lazy loader for one frozen local checkpoint."""

    def __init__(self, model_path: str | Path, *, threshold: float = 0.65) -> None:
        if not 0.0 < threshold < 1.0:
            raise ValueError("confidence threshold must be between zero and one")
        self.model_path = Path(model_path).resolve()
        self.threshold = threshold
        self._lock = threading.Lock()
        self._tokenizer: Any | None = None
        self._model: Any | None = None
        self._torch: Any | None = None
        self._metadata: dict[str, Any] | None = None

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            metadata_path = self.model_path / "training_metadata.json"
            if not metadata_path.is_file():
                raise RuntimeError("CoursePilot intent classifier is unavailable")
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            expected_map = {
                str(index): label for index, label in enumerate(INTENT_LABELS)
            }
            if metadata.get("label_map") != expected_map:
                raise RuntimeError("CoursePilot intent classifier label map is invalid")
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
            )

            tokenizer = AutoTokenizer.from_pretrained(
                self.model_path, local_files_only=True
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                self.model_path, local_files_only=True
            )
            model.eval()
            self._metadata = metadata
            self._tokenizer = tokenizer
            self._model = model
            self._torch = torch

    def classify(self, request: IntentClassifierInput) -> IntentClassification:
        self._load()
        assert self._metadata is not None
        assert self._tokenizer is not None
        assert self._model is not None
        assert self._torch is not None
        started = time.perf_counter()
        encoded = self._tokenizer(
            request.model_text(),
            return_tensors="pt",
            truncation=True,
            max_length=int(self._metadata.get("max_length", 96)),
        )
        with self._lock, self._torch.inference_mode():
            logits = self._model(**encoded).logits
            probabilities = self._torch.softmax(logits, dim=-1)[0]
            predicted_id = int(probabilities.argmax().item())
            confidence = float(probabilities[predicted_id].item())
        predicted_intent = INTENT_LABELS[predicted_id]
        low_confidence = confidence < self.threshold
        return IntentClassification(
            predicted_intent=predicted_intent,
            confidence=round(confidence, 6),
            model_version=str(self._metadata["model_version"]),
            low_confidence=low_confidence,
            clarification_recommended=(
                low_confidence
                or predicted_intent == "clarification_or_unsupported"
            ),
            inference_latency_ms=round(
                (time.perf_counter() - started) * 1_000, 3
            ),
        )

    def safe_description(self, metrics_path: str | Path) -> dict[str, Any]:
        """Return documented public metadata without exposing model paths."""

        self._load()
        assert self._metadata is not None
        metrics_file = Path(metrics_path)
        metrics = (
            json.loads(metrics_file.read_text(encoding="utf-8"))
            if metrics_file.is_file()
            else None
        )
        test_metrics = (
            ((metrics or {}).get("conditions") or {})
            .get("fine_tuned_transformer", {})
            .get("test")
        )
        return {
            "model_family": self._metadata.get("base_model"),
            "model_version": self._metadata.get("model_version"),
            "intent_labels": list(INTENT_LABELS),
            "training_size": self._metadata.get("split_sizes", {}).get("train"),
            "validation_size": self._metadata.get("split_sizes", {}).get("validation"),
            "test_size": self._metadata.get("split_sizes", {}).get("test"),
            "final_test_metrics": test_metrics,
            "confidence_threshold": self.threshold,
            "intended_use": "Read-only advisory CoursePilot capability classification.",
            "known_limitations": [
                "Predictions do not authorize routes or side effects.",
                "Ambiguous or low-confidence requests require existing validation.",
                "The model was trained on bounded English CoursePilot requests.",
            ],
        }


_CLASSIFIER: LocalIntentClassifier | None = None


def get_intent_classifier() -> LocalIntentClassifier:
    """Create the configured local classifier without loading it at import time."""

    global _CLASSIFIER
    if _CLASSIFIER is None:
        from app.core.config import get_settings

        settings = get_settings()
        _CLASSIFIER = LocalIntentClassifier(
            settings.intent_classifier_model_path,
            threshold=settings.intent_classifier_confidence_threshold,
        )
    return _CLASSIFIER
