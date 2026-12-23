from __future__ import annotations

from flask import Flask, jsonify, render_template, request, send_file
from pathlib import Path
import sqlite3
from datetime import datetime, timezone

from .config import Config
from .services.document_service import extract_text, DocumentError
from .services.analysis_service import analyze_text
from .services.improvement_service import improve_text
from .services.export_service import build_export


def _init_db(app: Flask) -> None:
    db_path = Path(app.config["DATABASE_PATH"])
    if not db_path.is_absolute():
        db_path = app.root_path.parent / db_path
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                word_count INTEGER NOT NULL,
                sentence_count INTEGER NOT NULL,
                classifier_status TEXT NOT NULL
            )"""
        )
    app.config["_DATABASE_ABSOLUTE_PATH"] = str(db_path)


def create_app(config_object=Config):
    
    BASE_DIR = Path(__file__).resolve().parent.parent

    app = Flask(
        __name__,
        template_folder=str(BASE_DIR / "templates"),
        static_folder=str(BASE_DIR / "static")
    )

    app.config.from_object(config_object)
    app.config.from_object(config_object)
    if app.config["SAVE_HISTORY"]:
        _init_db(app)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({
            "status": "ok",
            "classifier_configured": bool(app.config["DETECTOR_MODEL_PATH"]),
            "ollama_model": app.config["OLLAMA_MODEL"],
            "history_enabled": app.config["SAVE_HISTORY"],
        })

    @app.post("/api/analyze")
    def analyze():
        if request.is_json:
            payload = request.get_json(silent=True) or {}
            text = str(payload.get("text", ""))
        else:
            text = request.form.get("text", "") if request.form else ""
        uploaded = request.files.get("file") if request.files else None
        if uploaded and uploaded.filename:
            try:
                text = extract_text(uploaded.filename, uploaded.read())
            except DocumentError as exc:
                return jsonify({"error": str(exc)}), 400
        if not text or not text.strip():
            return jsonify({"error": "Paste text or upload a TXT, DOCX or text-based PDF file."}), 400
        if len(text) > 500_000:
            return jsonify({"error": "The extracted text is too large. Limit the document to 500,000 characters."}), 413

        result = analyze_text(text, app.config)
        if app.config["SAVE_HISTORY"]:
            with sqlite3.connect(app.config["_DATABASE_ABSOLUTE_PATH"]) as conn:
                conn.execute(
                    "INSERT INTO analyses (created_at, word_count, sentence_count, classifier_status) VALUES (?, ?, ?, ?)",
                    (datetime.now(timezone.utc).isoformat(), result["word_count"], result["sentence_count"], result["classifier_status"]),
                )
        return jsonify({"analysis": result, "source_text": text})

    @app.post("/api/improve")
    def improve():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", ""))
        style = str(payload.get("style", "academic"))[:40]
        try:
            result = improve_text(text, app.config, style)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return jsonify(result)

    @app.post("/api/export")
    def export():
        payload = request.get_json(silent=True) or {}
        text = str(payload.get("text", ""))
        file_format = str(payload.get("format", "docx")).lower()
        if not text.strip():
            return jsonify({"error": "There is no revised text to export."}), 400
        try:
            stream, mimetype, filename = build_export(text, file_format)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400
        return send_file(stream, mimetype=mimetype, as_attachment=True, download_name=filename)

    @app.errorhandler(413)
    def too_large(_error):
        return jsonify({"error": "Upload exceeds the configured file-size limit."}), 413

    return app
