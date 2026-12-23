from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document
import fitz

ALLOWED_EXTENSIONS = {"txt", "docx", "pdf"}


class DocumentError(ValueError):
    pass


def extract_text(filename: str, content: bytes) -> str:
    """Extract text from a supported document without saving the upload to disk."""
    suffix = Path(filename or "").suffix.lower().lstrip(".")
    if suffix not in ALLOWED_EXTENSIONS:
        raise DocumentError("Supported file types are TXT, DOCX and PDF.")
    if not content:
        raise DocumentError("The uploaded file is empty.")

    try:
        if suffix == "txt":
            text = content.decode("utf-8-sig")
        elif suffix == "docx":
            doc = Document(BytesIO(content))
            chunks = [p.text for p in doc.paragraphs if p.text.strip()]
            for table in doc.tables:
                for row in table.rows:
                    chunks.append(" | ".join(cell.text.strip() for cell in row.cells))
            text = "\n".join(chunks)
        else:
            with fitz.open(stream=content, filetype="pdf") as pdf:
                text = "\n".join(page.get_text("text") for page in pdf)
    except Exception as exc:
        raise DocumentError(f"Could not read this document: {exc}") from exc

    text = text.replace("\x00", "").strip()
    if not text:
        raise DocumentError("No selectable text was found. Scanned PDFs need OCR, which this MVP does not run.")
    return text
