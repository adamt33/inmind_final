"""CPU fine-tuning for the frozen CoursePilot intent dataset."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BertConfig,
    BertForSequenceClassification,
)

from evaluation.intent_classifier_dataset import (
    INTENT_LABELS,
    SEED,
    atomic_json,
    sha256_file,
    validate_dataset,
)

BASE_MODEL = "prajjwal1/bert-tiny"
TOKENIZER_MODEL = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 96
MAX_EPOCHS = 20
PATIENCE = 5
BATCH_SIZE = 16
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 0.01


class EncodedIntentDataset(Dataset[dict[str, torch.Tensor]]):
    def __init__(self, rows: list[dict[str, Any]], tokenizer: Any) -> None:
        encoded = tokenizer(
            [row["model_input"] for row in rows],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
            return_tensors="pt",
        )
        self.encoded = encoded
        label_to_id = {label: index for index, label in enumerate(INTENT_LABELS)}
        self.labels = torch.tensor(
            [label_to_id[row["label"]] for row in rows], dtype=torch.long
        )

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        return {
            **{key: value[index] for key, value in self.encoded.items()},
            "labels": self.labels[index],
        }


def set_reproducible_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(min(14, max(1, os.cpu_count() or 1)))


@torch.inference_mode()
def validation_macro_f1(model: Any, loader: DataLoader[Any]) -> float:
    model.eval()
    predictions: list[int] = []
    labels: list[int] = []
    for batch in loader:
        expected = batch.pop("labels")
        logits = model(**batch).logits
        predictions.extend(logits.argmax(dim=-1).tolist())
        labels.extend(expected.tolist())
    return float(
        f1_score(
            labels,
            predictions,
            labels=list(range(len(INTENT_LABELS))),
            average="macro",
            zero_division=0,
        )
    )


def train(
    *,
    dataset_path: Path,
    output_dir: Path,
    base_model: str = BASE_MODEL,
    resume: bool = False,
) -> dict[str, Any]:
    root = ROOT
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    validation = validate_dataset(payload, root=root)
    rows = payload["examples"]
    train_rows = [row for row in rows if row["split"] == "train"]
    validation_rows = [row for row in rows if row["split"] == "validation"]
    set_reproducible_seed()
    output_dir.mkdir(parents=True, exist_ok=True)
    progress_path = output_dir / "training_progress.json"
    if progress_path.exists() and not resume:
        raise ValueError("existing training progress requires --resume")
    progress = (
        json.loads(progress_path.read_text(encoding="utf-8"))
        if resume and progress_path.exists()
        else {}
    )
    start_epoch = int(progress.get("epochs_completed", 0))
    if start_epoch and not resume:
        raise ValueError("existing training progress requires --resume")
    tokenizer_source = output_dir if start_epoch else TOKENIZER_MODEL
    model_source = output_dir if start_epoch else base_model
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source)
    id2label = {index: label for index, label in enumerate(INTENT_LABELS)}
    label2id = {label: index for index, label in enumerate(INTENT_LABELS)}
    if start_epoch:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_source,
        )
    elif base_model == "prajjwal1/bert-tiny":
        config = BertConfig.from_pretrained(base_model)
        config.num_labels = len(INTENT_LABELS)
        config.id2label = id2label
        config.label2id = label2id
        model = BertForSequenceClassification.from_pretrained(
            base_model,
            config=config,
        )
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_source,
            num_labels=len(INTENT_LABELS),
            id2label=id2label,
            label2id=label2id,
        )
    train_generator = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(
        EncodedIntentDataset(train_rows, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=train_generator,
    )
    validation_loader = DataLoader(
        EncodedIntentDataset(validation_rows, tokenizer),
        batch_size=BATCH_SIZE,
        shuffle=False,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    best_f1 = float(progress.get("best_validation_macro_f1", -math.inf))
    no_improvement = int(progress.get("epochs_without_improvement", 0))
    history = list(progress.get("history") or [])
    started = time.perf_counter()
    for epoch in range(start_epoch + 1, MAX_EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            output = model(**batch)
            output.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(output.loss.detach())
        score = validation_macro_f1(model, validation_loader)
        improved = score > best_f1 + 1e-9
        if improved:
            best_f1 = score
            no_improvement = 0
            model.save_pretrained(output_dir, safe_serialization=True)
            tokenizer.save_pretrained(output_dir)
        else:
            no_improvement += 1
        history.append(
            {
                "epoch": epoch,
                "mean_training_loss": total_loss / max(len(train_loader), 1),
                "validation_macro_f1": score,
                "best_checkpoint": improved,
            }
        )
        atomic_json(
            progress_path,
            {
                "epochs_completed": epoch,
                "best_validation_macro_f1": best_f1,
                "epochs_without_improvement": no_improvement,
                "history": history,
            },
        )
        print(
            f"epoch={epoch} validation_macro_f1={score:.4f} "
            f"best={best_f1:.4f}"
        )
        if no_improvement >= PATIENCE:
            break
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    metadata = {
        "schema_version": "1.0",
        "model_version": "coursepilot-intent-bert-tiny-v1",
        "base_model": base_model,
        "tokenizer_model": TOKENIZER_MODEL,
        "dataset_sha256": sha256_file(dataset_path),
        "label_map": {str(index): label for index, label in enumerate(INTENT_LABELS)},
        "seed": SEED,
        "device": "cpu",
        "max_length": MAX_LENGTH,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "maximum_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "selection_metric": "validation_macro_f1",
        "best_validation_macro_f1": best_f1,
        "epochs_completed": len(history),
        "parameter_count": parameter_count,
        "training_seconds_this_run": time.perf_counter() - started,
        "split_sizes": validation["splits"],
        "test_evaluated_during_training": False,
    }
    atomic_json(output_dir / "training_metadata.json", metadata)
    return metadata


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evaluation/datasets/coursepilot_intent_classifier_v1.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/models/coursepilot_intent_classifier_v1"),
    )
    parser.add_argument("--base-model", default=BASE_MODEL)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    metadata = train(
        dataset_path=args.dataset,
        output_dir=args.output_dir,
        base_model=args.base_model,
        resume=args.resume,
    )
    print(metadata)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
