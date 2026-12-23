from __future__ import annotations

from io import BytesIO
from docx import Document
from docx.shared import Pt


def build_export(text: str, file_format: str) -> tuple[BytesIO, str, str]:
    if file_format == "txt":
        stream = BytesIO(text.encode("utf-8"))
        return stream, "text/plain; charset=utf-8", "humanwrite-revised.txt"
    if file_format != "docx":
        raise ValueError("Export format must be TXT or DOCX.")

    document = Document()
    style = document.styles["Normal"]
    style.font.name = "Aptos"
    style.font.size = Pt(11)
    for paragraph in text.splitlines():
        document.add_paragraph(paragraph)
    stream = BytesIO()
    document.save(stream)
    stream.seek(0)
    return stream, "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "humanwrite-revised.docx"
