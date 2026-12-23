import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def as_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


class Config:
    SECRET_KEY = os.getenv("FLASK_SECRET_KEY", "local-dev-key-change-me")
    MAX_CONTENT_LENGTH = int(os.getenv("MAX_CONTENT_LENGTH_MB", "12")) * 1024 * 1024
    OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").rstrip("/")
    OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
    OLLAMA_TIMEOUT_SECONDS = int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "90"))
    DETECTOR_MODEL_PATH = os.getenv("DETECTOR_MODEL_PATH", "").strip()
    DETECTOR_AI_LABEL = os.getenv("DETECTOR_AI_LABEL", "ai").strip().lower()
    DETECTOR_THRESHOLD = float(os.getenv("DETECTOR_THRESHOLD", "0.50"))
    MIN_DOCUMENT_WORDS = int(os.getenv("MIN_DOCUMENT_WORDS", "300"))
    SAVE_HISTORY = as_bool(os.getenv("SAVE_HISTORY"), False)
    DATABASE_PATH = os.getenv("DATABASE_PATH", "instance/humanwrite.sqlite3")
    JSON_SORT_KEYS = False
