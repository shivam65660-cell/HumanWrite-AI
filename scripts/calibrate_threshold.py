#!/usr/bin/env python3
"""Choose a classifier threshold on a validation CSV with a target false-positive rate.

This is a research utility, not a guarantee of a particular FPR on future documents.
The validation set must be representative and separate from the final test set.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default="models/humanwrite-detector")
    parser.add_argument("--validation-csv", default="data/validation.csv")
    parser.add_argument("--target-fpr", type=float, default=0.01)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=384)
    args = parser.parse_args()

    if not 0 <= args.target_fpr < 1:
        raise SystemExit("--target-fpr must be between 0 and 1 (exclusive of 1).")

    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise SystemExit("ML packages are missing. Run: pip install -r requirements-ml.txt") from exc

    frame = pd.read_csv(args.validation_csv)
    if not {"text", "label"}.issubset(frame.columns):
        raise SystemExit("Validation CSV must contain text,label columns.")
    frame = frame.dropna(subset=["text", "label"])
    frame["label"] = frame["label"].astype(str).str.strip().str.lower()
    frame["text"] = frame["text"].astype(str)
    frame = frame[frame["label"].isin(["human", "ai"]) & (frame["text"].str.strip() != "")]
    if frame.empty or set(frame["label"].unique()) != {"human", "ai"}:
        raise SystemExit("Validation data must include non-empty human and ai examples.")

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir, local_files_only=True)
    id2label = {str(v).lower(): int(k) for k, v in model.config.id2label.items()}
    ai_id = id2label.get("ai", 1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()

    scores: list[float] = []
    with torch.inference_mode():
        texts = frame["text"].tolist()
        for start in range(0, len(texts), args.batch_size):
            encoded = tokenizer(
                texts[start : start + args.batch_size],
                padding=True,
                truncation=True,
                max_length=args.max_length,
                return_tensors="pt",
            ).to(device)
            probs = torch.softmax(model(**encoded).logits, dim=-1)[:, ai_id]
            scores.extend(float(value) for value in probs.cpu().tolist())

    labels = np.array([1 if value == "ai" else 0 for value in frame["label"].tolist()])
    scores_array = np.array(scores)
    candidates = sorted(set([0.0, 1.0, *scores]))
    eligible = []
    for threshold in candidates:
        predicted = scores_array >= threshold
        human_mask = labels == 0
        ai_mask = labels == 1
        fpr = float(predicted[human_mask].mean()) if human_mask.any() else 1.0
        recall = float(predicted[ai_mask].mean()) if ai_mask.any() else 0.0
        if fpr <= args.target_fpr:
            eligible.append((recall, threshold, fpr))

    if not eligible:
        raise SystemExit("Could not find a threshold meeting the requested FPR on this validation set.")

    # Maximize recall while meeting the validation-set FPR constraint.
    recall, threshold, fpr = max(eligible, key=lambda row: (row[0], row[1]))
    result = {
        "threshold": float(threshold),
        "validation_false_positive_rate": fpr,
        "validation_recall_ai": recall,
        "target_false_positive_rate": args.target_fpr,
        "validation_rows": int(len(frame)),
        "warning": "This is validation-set calibration, not a guarantee on unseen data. Report the untouched test-set FPR and recall separately.",
    }
    output = Path(args.model_dir) / "threshold.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))
    print(f"\nSaved to {output.resolve()}. Copy the threshold value into DETECTOR_THRESHOLD in .env.")


if __name__ == "__main__":
    main()
