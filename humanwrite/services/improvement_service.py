from __future__ import annotations

import re
from typing import Any

import requests

# Conservative edits adapted from the supplied personal-humanizer skill.
# Only widely recognized filler constructions are changed in fallback mode.
REPLACEMENTS = [
    (re.compile(r"\bit is important to note that\s*", re.I), ""),
    (re.compile(r"\bit is worth noting that\s*", re.I), ""),
    (re.compile(r"\bplays a crucial role in\b", re.I), "helps with"),
    (re.compile(r"\bserves as\b", re.I), "is"),
    (re.compile(r"\bin today's rapidly evolving world\b", re.I), "today"),
    (re.compile(r"\bdelve into\b", re.I), "examine"),
    (re.compile(r"\bfurthermore,?\s*", re.I), ""),
    (re.compile(r"\bmoreover,?\s*", re.I), ""),
    (re.compile(r"\bin conclusion,?\s*", re.I), ""),
]

SYSTEM_PROMPT = """You are an editing assistant. Revise the supplied text for clear, natural, precise English.
Preserve the author's meaning, claims, names, numbers, dates, technical terms, quotations, and citations.
Do not invent evidence, sources, personal experiences, or facts. Keep roughly the same length and tone.
Remove filler and vague wording where appropriate, vary sentence structure naturally, and prefer direct verbs.
Do not optimize for or promise a result on any AI detector. Return only the revised text. If a claim is unclear,
retain it rather than guessing. Do not alter text inside direct quotations or citations."""


def _local_rules(text: str) -> tuple[str, list[str]]:
    revised = text
    changes: list[str] = []
    for pattern, replacement in REPLACEMENTS:
        revised, count = pattern.subn(replacement, revised)
        if count:
            changes.append(f"Applied a conservative edit to {count} instance(s) of '{pattern.pattern}'.")
    revised = re.sub(r"[ \t]{2,}", " ", revised)
    revised = re.sub(r"\s+([,.;:!?])", r"\1", revised)
    revised = re.sub(r"([.!?])([A-Z])", r"\1 \2", revised)
    revised = re.sub(r"\n{3,}", "\n\n", revised).strip()
    if not changes:
        changes.append("No safe phrase-level edits were identified. Review the text manually or connect a local Ollama model for context-aware editing.")
    return revised, changes


def improve_text(text: str, config: Any, style: str = "academic") -> dict[str, Any]:
    if not text or not text.strip():
        raise ValueError("Enter text to improve.")

    # Attempt local Ollama only; there is no external API fallback. Probe first so
    # a missing local Ollama service falls back quickly instead of waiting 90 seconds.
    try:
        tags_response = requests.get(
            f"{config.OLLAMA_BASE_URL}/api/tags",
            timeout=min(2, config.OLLAMA_TIMEOUT_SECONDS),
        )
        tags_response.raise_for_status()
        available = tags_response.json().get("models", [])
        model_names = {item.get("name", "") for item in available if isinstance(item, dict)}
        if config.OLLAMA_MODEL not in model_names and f"{config.OLLAMA_MODEL}:latest" not in model_names:
            raise requests.RequestException("Configured Ollama model is not installed locally.")

        response = requests.post(
            f"{config.OLLAMA_BASE_URL}/api/chat",
            json={
                "model": config.OLLAMA_MODEL,
                "stream": False,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT + f"\nTarget tone: {style}."},
                    {"role": "user", "content": text},
                ],
                "options": {"temperature": 0.25},
            },
            timeout=config.OLLAMA_TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        revised = response.json().get("message", {}).get("content", "").strip()
        if revised:
            return {
                "revised_text": revised,
                "engine": "ollama_local",
                "message": f"Revised with your local Ollama model ({config.OLLAMA_MODEL}). Review all claims and citations before using it.",
                "changes": ["Context-aware local model revision. Check the comparison before accepting the draft."],
            }
    except requests.RequestException:
        pass
    except (ValueError, TypeError, KeyError):
        pass

    revised, changes = _local_rules(text)
    return {
        "revised_text": revised,
        "engine": "local_rules",
        "message": "Ollama was not reachable or did not return a revision. Conservative phrase-level edits were used instead.",
        "changes": changes,
    }
