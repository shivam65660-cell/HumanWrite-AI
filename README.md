# HumanWrite AI

A local-first English writing analysis and improvement application built with Flask.

## What is included in this MVP

- Paste text or upload TXT, DOCX, or text-based PDF files.
- Sentence segmentation and sentence-level writing-pattern review.
- Clear separation between writing-style indicators and AI-authorship predictions.
- Optional local Transformer classifier interface. It stays inactive until you train and configure your own model.
- Optional local rewriting through Ollama. No external LLM API is called. If Ollama is unavailable, the app makes only conservative phrase-level edits.
- Original/revised comparison and TXT/DOCX export.
- SQLite metadata history can be enabled, but is off by default. The document body is not stored in the database.

## Important limitations

This is not Turnitin and does not reproduce Turnitin's private model, training data, threshold calibration, or platform. The uploaded Turnitin whitepaper describes a Transformer-based sentence classifier, representative human/AI datasets, and evaluation using recall and false-positive rate. This project follows those broad research ideas as an independent prototype. It uses 300 words as an exploratory document-level review guideline by default, but this is not a claim of Turnitin equivalence.

Without a trained classifier, HumanWrite AI does **not** produce an AI percentage. The style-signal indicator is a writing-review aid, not an AI detector. A model score is not proof of authorship and should never be the sole basis for an academic-integrity decision.

The improvement engine is designed to preserve meaning, names, dates, claims and citations. It does not promise to reduce or evade an AI detector score. Always compare the revised draft with the original and verify facts and references.

## 1. Requirements

- Windows 10/11
- Python 3.10–3.12 (64-bit recommended; use this range for the optional ML stack)
- Internet connection only for installing packages or downloading an optional local model. Runtime can be local.

## 2. Install and run on Windows

Open PowerShell in this project folder:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
Copy-Item .env.example .env
python run.py
```

Open this address in your browser:

```text
http://127.0.0.1:5000
```

If PowerShell blocks activation, run this once in the current terminal, then activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

The server binds to `127.0.0.1` by default. Do not expose the debug server to a public network.

## 3. Enable context-aware local rewriting (optional)

Install Ollama for Windows, then pull a model that fits your RAM/VRAM. Example:

```powershell
ollama pull llama3.2:3b
```

Keep Ollama running. In `.env`, set:

```text
OLLAMA_BASE_URL=http://127.0.0.1:11434
OLLAMA_MODEL=llama3.2:3b
```

Restart `python run.py`. The application calls only your local Ollama endpoint. If it is not reachable, the app falls back to limited phrase-level cleanup.

## 4. Enable the research classifier (optional, advanced)

Install ML dependencies:

```powershell
pip install -r requirements-ml.txt
```

Prepare `data/train.csv`, `data/validation.csv`, and `data/test.csv` using the schema in `data/README.md`. Labels must be `human` or `ai`.

Use a documented, representative and properly licensed dataset. Split by original document/source/author before sentence segmentation to avoid leakage. Include different topics, genres, English proficiency levels, AI model families and mixed human/AI workflows. Do not train and test on near-duplicate samples.

Train a baseline model:

```powershell
python scripts/train_detector.py --model distilroberta-base --epochs 3 --batch-size 8
```

Calibrate a threshold on the validation set (the default target is 1% validation false-positive rate):

```powershell
python scripts/calibrate_threshold.py --model-dir models/humanwrite-detector --validation-csv data/validation.csv --target-fpr 0.01
```

Inspect `models/humanwrite-detector/threshold.json`, then copy its `threshold` value into `.env`. This target applies only to the validation sample; independently report the untouched test-set FPR and recall.

After training and calibration, set `.env`:

```text
DETECTOR_MODEL_PATH=models/humanwrite-detector
DETECTOR_AI_LABEL=ai
DETECTOR_THRESHOLD=0.50
```

Replace `0.50` with the calibrated `threshold` value you inspected in `threshold.json`. If you have not calibrated it yet, `0.50` is only a placeholder for local experimentation, not a release-ready threshold. Restart the app. The model runs locally from the saved folder. Keep the final test set untouched during threshold tuning.

The training script reports AI precision, AI recall, F1 and false-positive rate. For rigorous research, also report confidence intervals, per-topic and per-proficiency-group error rates, calibration, and performance on unseen model families. A high recall result is not useful if it comes with an unacceptable false-positive rate.

## 5. Run tests

```powershell
python -m unittest discover -s tests -v
```

## 6. Project structure

```text
humanwrite_ai/
├── humanwrite/
│   ├── services/
│   │   ├── analysis_service.py
│   │   ├── detector_service.py
│   │   ├── document_service.py
│   │   ├── export_service.py
│   │   └── improvement_service.py
│   ├── config.py
│   └── __init__.py
├── scripts/
│   ├── calibrate_threshold.py
│   └── train_detector.py
├── data/
│   └── README.md
├── static/
│   ├── css/style.css
│   └── js/app.js
├── templates/index.html
├── tests/test_services.py
├── .env.example
├── requirements.txt
├── requirements-ml.txt
├── run.py
├── start_windows.bat
└── README.md
```

## 7. Security and privacy notes

- Local loopback binding is the default.
- Uploaded content is read in memory and is not saved as an upload file.
- Database history is disabled by default. If enabled, it stores only counts, timestamp and classifier status, not document content.
- Do not use real student submissions for model training without permission and a data-protection review.
- If you later expose this application to other users, add authentication, CSRF protection, rate limits, audit controls, secure secret management, and production WSGI hosting before deployment.

## Reference alignment

The supplied Turnitin whitepaper (October 2026) describes sentence-level Transformer classification, a minimum document length of 300 words, a document-level aggregation rule, diverse training data, and testing using recall and false-positive rate. HumanWrite AI takes inspiration from these published concepts, but uses its own code, datasets, model checkpoint, evaluation and thresholds. It cannot claim Turnitin-equivalent performance.

The supplied `personal-humanizer.skill` informs the editing priorities: preserve meaning and author voice, keep facts/names/dates intact, prefer direct wording, remove filler where appropriate, and avoid invented sources or claims.
