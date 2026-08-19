"""One-shot final evaluation of CoursePilot intent baselines and transformer."""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from evaluation.intent_classifier_dataset import (
    INTENT_LABELS,
    SEED,
    atomic_json,
    sha256_file,
    validate_dataset,
)


def classification_metrics(labels: list[str], predictions: list[str]) -> dict[str, Any]:
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=list(INTENT_LABELS),
        zero_division=0,
    )
    macro = precision_recall_fscore_support(
        labels, predictions, average="macro", zero_division=0
    )
    weighted = precision_recall_fscore_support(
        labels, predictions, average="weighted", zero_division=0
    )
    matrix = confusion_matrix(labels, predictions, labels=list(INTENT_LABELS))
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "weighted_f1": float(weighted[2]),
        "per_class": {
            label: {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index, label in enumerate(INTENT_LABELS)
        },
        "confusion_matrix": {
            "labels": list(INTENT_LABELS),
            "values": matrix.tolist(),
        },
        "class_distribution": dict(sorted(Counter(labels).items())),
    }


def _latency(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean_ms": statistics.fmean(ordered),
        "median_ms": statistics.median(ordered),
        "p95_ms": float(np.percentile(ordered, 95)),
    }


def transformer_predictor(model_dir: Path) -> tuple[Callable[[str], str], list[float], int]:
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir, local_files_only=True
    )
    model.eval()
    latencies: list[float] = []
    with torch.inference_mode():
        tokenizer("warmup", return_tensors="pt", max_length=96, truncation=True)
        model(**tokenizer("warmup", return_tensors="pt", max_length=96, truncation=True))

    def predict(text: str) -> str:
        started = time.perf_counter()
        encoded = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=96,
        )
        with torch.inference_mode():
            predicted = int(model(**encoded).logits.argmax(dim=-1).item())
        latencies.append((time.perf_counter() - started) * 1_000)
        return INTENT_LABELS[predicted]

    return predict, latencies, sum(parameter.numel() for parameter in model.parameters())


def evaluate(*, dataset_path: Path, model_dir: Path, output_path: Path) -> dict[str, Any]:
    if output_path.exists():
        raise ValueError("final intent evaluation already exists and will not be overwritten")
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    validate_dataset(payload, root=ROOT)
    metadata = json.loads((model_dir / "training_metadata.json").read_text(encoding="utf-8"))
    dataset_sha = sha256_file(dataset_path)
    if metadata.get("dataset_sha256") != dataset_sha:
        raise ValueError("trained model dataset hash mismatch")
    rows = payload["examples"]
    train_rows = [row for row in rows if row["split"] == "train"]
    test_rows = [row for row in rows if row["split"] == "test"]
    robustness_rows = payload["robustness_subset"]
    test_labels = [row["label"] for row in test_rows]
    robustness_labels = [row["label"] for row in robustness_rows]
    majority_label = sorted(
        Counter(row["label"] for row in train_rows).items(),
        key=lambda item: (-item[1], INTENT_LABELS.index(item[0])),
    )[0][0]
    majority_test = [majority_label] * len(test_rows)
    majority_robustness = [majority_label] * len(robustness_rows)
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
    )
    x_train = vectorizer.fit_transform([row["model_input"] for row in train_rows])
    logistic = LogisticRegression(max_iter=1_000, random_state=SEED)
    logistic.fit(x_train, [row["label"] for row in train_rows])
    tfidf_test = logistic.predict(
        vectorizer.transform([row["model_input"] for row in test_rows])
    ).tolist()
    tfidf_robustness = logistic.predict(
        vectorizer.transform([row["model_input"] for row in robustness_rows])
    ).tolist()
    predict, latencies, parameter_count = transformer_predictor(model_dir)
    transformer_test = [predict(row["model_input"]) for row in test_rows]
    test_latency_count = len(latencies)
    transformer_robustness = [predict(row["model_input"]) for row in robustness_rows]
    model_size = sum(
        path.stat().st_size for path in model_dir.rglob("*") if path.is_file()
    )
    result = {
        "schema_version": "1.0",
        "evaluation_version": "coursepilot-intent-eval-v1",
        "dataset_sha256": dataset_sha,
        "evaluation_plan_sha256": sha256_file(
            ROOT / "evaluation/results/intent_classifier_evaluation_plan.json"
        ),
        "model_version": metadata["model_version"],
        "base_model": metadata["base_model"],
        "test_rows": len(test_rows),
        "robustness_rows": len(robustness_rows),
        "conditions": {
            "majority": {
                "test": classification_metrics(test_labels, majority_test),
                "robustness": classification_metrics(
                    robustness_labels, majority_robustness
                ),
            },
            "tfidf_logistic_regression": {
                "test": classification_metrics(test_labels, tfidf_test),
                "robustness": classification_metrics(
                    robustness_labels, tfidf_robustness
                ),
            },
            "fine_tuned_transformer": {
                "test": classification_metrics(test_labels, transformer_test),
                "robustness": classification_metrics(
                    robustness_labels, transformer_robustness
                ),
                "test_cpu_inference_latency": _latency(
                    latencies[:test_latency_count]
                ),
                "robustness_cpu_inference_latency": _latency(
                    latencies[test_latency_count:]
                ),
            },
        },
        "parameter_count": parameter_count,
        "saved_model_size_bytes": model_size,
        "test_predictions": [
            {
                "example_id": row["example_id"],
                "expected": row["label"],
                "majority": majority_test[index],
                "tfidf": tfidf_test[index],
                "transformer": transformer_test[index],
            }
            for index, row in enumerate(test_rows)
        ],
        "robustness_predictions": [
            {
                "example_id": row["example_id"],
                "expected": row["label"],
                "majority": majority_robustness[index],
                "tfidf": tfidf_robustness[index],
                "transformer": transformer_robustness[index],
            }
            for index, row in enumerate(robustness_rows)
        ],
    }
    atomic_json(output_path, result)
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(
        dataset_path=args.dataset,
        model_dir=args.model_dir,
        output_path=args.output,
    )
    print(json.dumps(result["conditions"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
