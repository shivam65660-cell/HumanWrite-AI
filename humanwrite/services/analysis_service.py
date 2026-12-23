from __future__ import annotations

import re
from collections import Counter
from statistics import mean, pstdev
from typing import Any

from .detector_service import DetectorUnavailable, predict_ai_probabilities

# These are review prompts from the supplied personal-humanizer skill and common
# academic-writing patterns. They are not proof of AI authorship.
STYLE_PATTERNS: dict[str, str] = {
    "it is important to note": "The sentence may contain a filler opening.",
    "in today's rapidly evolving": "The opening is broad and may not add specific information.",
    "plays a crucial role": "This phrase can sound generic; name the actual function.",
    "serves as a testament": "This wording may overstate the point.",
    "in conclusion": "Check whether this transition is needed.",
    "overall": "Check whether this summary repeats earlier points.",
    "delve into": "Consider using a more direct verb.",
    "multifaceted": "Consider naming the specific aspects instead.",
    "pivotal role": "Consider explaining the exact contribution.",
    "it is worth noting": "The phrase may be removable without changing the meaning.",
    "not only": "Check for a repeated contrast construction.",
    "furthermore": "Check whether the transition expresses a real logical link.",
    "moreover": "Check whether the transition expresses a real logical link.",
}

SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")
WORD_RE = re.compile(r"\b[\w'-]+\b", re.UNICODE)


def split_sentences(text: str) -> list[str]:
    normalized = re.sub(r"\s+", " ", text).strip()
    if not normalized:
        return []
    parts = [part.strip() for part in SENTENCE_SPLIT_RE.split(normalized) if part.strip()]
    return parts or [normalized]


def _sentence_signals(sentence: str) -> list[str]:
    lowered = sentence.lower()
    signals = [message for phrase, message in STYLE_PATTERNS.items() if phrase in lowered]
    words = WORD_RE.findall(sentence)
    if len(words) > 35:
        signals.append("Long sentence: consider whether it contains more than one main idea.")
    if len(words) < 5:
        signals.append("Very short sentence: check whether the context is clear.")
    return signals


def _config_value(config: Any, key: str, default: Any = None) -> Any:
    """Read settings from either Flask's dict-like app.config or an object."""
    getter = getattr(config, "get", None)
    if callable(getter):
        return getter(key, default)
    return getattr(config, key, default)


def analyze_text(text: str, config: Any) -> dict[str, Any]:
    # Flask's app.config is dict-like; tests and standalone callers may pass an object.
    detector_model_path = _config_value(config, "DETECTOR_MODEL_PATH", "") or ""
    detector_ai_label = _config_value(config, "DETECTOR_AI_LABEL", "ai")
    detector_threshold = float(_config_value(config, "DETECTOR_THRESHOLD", 0.50))
    min_document_words = int(_config_value(config, "MIN_DOCUMENT_WORDS", 300))

    sentences = split_sentences(text)
    words = WORD_RE.findall(text)
    sentence_words = [len(WORD_RE.findall(sentence)) for sentence in sentences]

    sentence_results: list[dict[str, Any]] = []
    flagged_count = 0
    for index, sentence in enumerate(sentences, start=1):
        signals = _sentence_signals(sentence)
        if signals:
            flagged_count += 1
        sentence_results.append(
            {
                "index": index,
                "text": sentence,
                "word_count": len(WORD_RE.findall(sentence)),
                "writing_signals": signals,
                "writing_signal_count": len(signals),
                "ai_probability": None,
                "classifier_decision": None,
            }
        )

    model_status = "not_configured"
    model_message = "No trained local classifier is configured. The writing signals below are not an AI probability."
    if detector_model_path and len(words) < min_document_words:
        model_status = "insufficient_length"
        model_message = (
            f"The local classifier was not run because this document has fewer than "
            f"{min_document_words} words. Sentence-level writing-quality review is still available."
        )
    elif detector_model_path:
        try:
            predictions = predict_ai_probabilities(
                sentences,
                detector_model_path,
                detector_ai_label,
                detector_threshold,
            )
            for row, prediction in zip(sentence_results, predictions):
                row.update(prediction)
            model_status = "ready"
            model_message = "Predictions are produced by your configured local model and must be interpreted as estimates."
        except DetectorUnavailable as exc:
            model_status = "unavailable"
            model_message = str(exc)
        except Exception as exc:  # keep document analysis available if optional ML inference fails
            model_status = "error"
            model_message = f"Classifier error: {exc}"

    avg_len = round(mean(sentence_words), 1) if sentence_words else 0
    length_variation = round(pstdev(sentence_words), 1) if len(sentence_words) > 1 else 0
    predicted_ai_share = None
    if model_status == "ready" and sentence_results:
        above = sum(1 for row in sentence_results if row["ai_probability"] >= detector_threshold)
        predicted_ai_share = round(100 * above / len(sentence_results), 1)

    word_count = len(words)
    return {
        "word_count": word_count,
        "sentence_count": len(sentences),
        "average_sentence_words": avg_len,
        "sentence_length_stddev": length_variation,
        "sentences_with_writing_signals": flagged_count,
        "writing_signal_share": round(100 * flagged_count / len(sentences), 1) if sentences else 0,
        "predicted_ai_sentence_share": predicted_ai_share,
        "document_level_note": (
            f"The document has fewer than {min_document_words} words. Treat document-level interpretation as especially tentative."
            if word_count < min_document_words
            else "Document length meets the configured minimum for an exploratory document-level summary."
        ),
        "classifier_status": model_status,
        "classifier_message": model_message,
        "threshold": detector_threshold,
        "sentences": sentence_results,
        "limitations": [
            "A classifier score is not proof of who wrote a sentence.",
            "Writing signals identify passages worth reviewing; human writers can use the same patterns.",
            "Do not use this report as the sole basis for an academic-integrity decision.",
        ],
    }
