#!/usr/bin/env python3
"""Train an optional local sentence classifier from labelled CSV files.

Expected files: data/train.csv, data/validation.csv, data/test.csv
Each CSV must have columns: text,label where label is exactly 'human' or 'ai'.
Use document/source-grouped splits to avoid sentences from one source leaking across splits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_frame(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if not {"text", "label"}.issubset(frame.columns):
        raise ValueError(f"{path} must contain 'text' and 'label' columns.")
    frame = frame[["text", "label"]].dropna()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    frame = frame[(frame["text"].str.len() > 0) & frame["label"].isin(["human", "ai"])]
    if frame.empty or set(frame["label"].unique()) != {"human", "ai"}:
        raise ValueError(f"{path} must contain non-empty examples of both 'human' and 'ai'.")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description="Train HumanWrite AI's local sentence classifier.")
    parser.add_argument("--data-dir", default="data", help="Folder containing train.csv, validation.csv and test.csv")
    parser.add_argument("--model", default="distilroberta-base", help="Hugging Face base model name or local path")
    parser.add_argument("--output-dir", default="models/humanwrite-detector", help="Where to save the trained model")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()

    try:
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            Trainer,
            TrainingArguments,
        )
        from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    except ImportError as exc:
        raise SystemExit("ML packages are missing. Run: pip install -r requirements-ml.txt") from exc

    data_dir = Path(args.data_dir)
    train_df = load_frame(data_dir / "train.csv")
    val_df = load_frame(data_dir / "validation.csv")
    test_df = load_frame(data_dir / "test.csv")
    label_map = {"human": 0, "ai": 1}
    for frame in (train_df, val_df, test_df):
        frame["labels"] = frame["label"].map(label_map).astype(int)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model,
        num_labels=2,
        id2label={0: "human", 1: "ai"},
        label2id={"human": 0, "ai": 1},
    )

    def to_dataset(frame: pd.DataFrame):
        dataset = Dataset.from_pandas(frame[["text", "labels"]], preserve_index=False)
        return dataset.map(
            lambda batch: tokenizer(batch["text"], truncation=True, max_length=args.max_length),
            batched=True,
        )

    train_ds = to_dataset(train_df)
    val_ds = to_dataset(val_df)
    test_ds = to_dataset(test_df)

    def metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        precision, recall, f1, _ = precision_recall_fscore_support(
            labels, predictions, labels=[1], average="binary", zero_division=0
        )
        tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
        fpr = float(fp / (fp + tn)) if (fp + tn) else 0.0
        return {
            "precision_ai": float(precision),
            "recall_ai": float(recall),
            "f1_ai": float(f1),
            "false_positive_rate": fpr,
        }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1_ai",
        greater_is_better=True,
        logging_steps=25,
        report_to="none",
        seed=42,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        tokenizer=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=metrics,
    )
    trainer.train()
    test_metrics = trainer.evaluate(test_ds, metric_key_prefix="test")
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    report = {
        "base_model": args.model,
        "labels": label_map,
        "train_rows": len(train_df),
        "validation_rows": len(val_df),
        "test_rows": len(test_df),
        "test_metrics": {key: float(value) for key, value in test_metrics.items()},
        "warning": "Research estimate only. Calibrate the decision threshold on a separate representative validation set before real use.",
    }
    (output_dir / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nModel saved to: {output_dir.resolve()}")
    print("Set DETECTOR_MODEL_PATH to this folder in your .env file, then restart HumanWrite AI.")


if __name__ == "__main__":
    main()
