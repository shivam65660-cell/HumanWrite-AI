from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any


class DetectorUnavailable(RuntimeError):
    pass


@lru_cache(maxsize=2)
def _load_model(model_path: str):
    try:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        import torch
    except ImportError as exc:
        raise DetectorUnavailable(
            "The optional ML dependencies are not installed. Install requirements-ml.txt to enable the classifier."
        ) from exc

    path = Path(model_path)
    if not path.exists():
        raise DetectorUnavailable(f"No trained model was found at: {model_path}")

    tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(str(path), local_files_only=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()
    return tokenizer, model, torch, device


def predict_ai_probabilities(
    sentences: list[str], model_path: str, ai_label: str = "ai", threshold: float = 0.50
) -> list[dict[str, Any]]:
    """Return model probabilities. Requires a user-trained local classifier checkpoint."""
    if not model_path:
        raise DetectorUnavailable("No trained classifier is configured yet.")

    tokenizer, model, torch, device = _load_model(model_path)
    id2label = getattr(model.config, "id2label", {}) or {}
    label_to_id = {str(label).strip().lower(): int(idx) for idx, label in id2label.items()}
    ai_id = label_to_id.get(ai_label.lower())
    if ai_id is None:
        # The provided training script stores class 1 as AI.
        ai_id = 1 if model.config.num_labels == 2 else None
    if ai_id is None or ai_id >= model.config.num_labels:
        raise DetectorUnavailable("The model checkpoint does not define a usable AI class label.")

    outputs: list[dict[str, Any]] = []
    batch_size = 8
    with torch.inference_mode():
        for start in range(0, len(sentences), batch_size):
            batch = sentences[start : start + batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=384,
                return_tensors="pt",
            )
            encoded = encoded.to(device)
            logits = model(**encoded).logits
            probabilities = torch.softmax(logits, dim=-1)[:, ai_id].tolist()
            for probability in probabilities:
                score = float(probability)
                outputs.append(
                    {
                        "ai_probability": round(score, 4),
                        "classifier_decision": "AI-class signal" if score >= threshold else "Human-class signal",
                        "threshold": threshold,
                    }
                )
    return outputs
