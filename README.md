# Cadence — Privacy-First Style Simulator & Reply Coach

An Apple Pro Obsidian 3-pane web studio powered by **Python FastAPI**, **PyTorch**, and **Scikit-learn**. Rehearse conversations and coach replies from your own chat history with automatic client/server PII redaction and reproducible 70/30 held-out benchmarks.

## Architecture
- **`server.py`** — FastAPI backend (`/` static UI, `/api/ingest/text`, `/api/ingest/screenshots`, `/api/models`, `/api/simulate`, `/api/benchmark`, `/api/wipe`).
- **`pii.py`** — Zero-retention PII redaction (`[EMAIL]`, `[PHONE]`, `[URL]`, `[HANDLE]`, `[ID_NUM]`, `[PERSON]`), safety intent guardrails, and parsers for WhatsApp/Hinglish transcripts, email threads, and Instagram `message_1.json`.
- **`style_ml.py`** — Scikit-learn hybrid word + character n-gram `TfidfVectorizer` Style-RAG retriever and `LogisticRegression` speaker classifier.
- **`pytorch_model.py`** — PyTorch `StyleEncoderNet` (`Linear -> LayerNorm -> GELU -> Dropout -> 32-D normalized embeddings`) trained contrastively with `CosineEmbeddingLoss` and `AdamW`.
- **`eval_benchmark.py`** — 70/30 held-out split benchmark comparing a generic prompt baseline against the Scikit-learn + PyTorch Style-RAG pipeline.
- **`static/`** — Single-viewport Apple Pro Obsidian 3-pane frontend (`index.html`, `styles.css`, `app.js`).

## Local Setup (Python 3.11+)
```bash
python -m venv .venv
.venv\Scripts\activate  # or: source .venv/bin/activate
pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8080
```
Open `http://127.0.0.1:8080` in your browser.
