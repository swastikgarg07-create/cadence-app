# Cadence

**Cadence** is a privacy-first conversation simulator and reply coach built with **Python (FastAPI)**, **PyTorch**, and **Scikit-learn**. It helps you practice tough conversations and refine your messages before you hit send—learning someone's communication rhythm from past chats without saving personal data or enabling public impersonation.

---

## How Cadence Helps People

Most AI chatbots give generic, overly formal advice when you ask *"How should I reply to this?"* Cadence adapts to the real person you're talking to:

- **Rehearse high-stakes conversations safely:** Practice salary negotiations, client pushback, interview follow-ups, or sensitive personal chats in a private sandbox before sending a real message.
- **Coach your draft to land better:** Switch from **Simulate** to **Coach** mode to see how your draft aligns with the other person's typical message length, phrasing, and tone (including code-mixed **Hinglish** and casual texting styles).
- **Keep private chats private:** Personal identifiers (emails, phone numbers, URLs, `@handles`, numeric IDs, and custom names) are automatically scrubbed into placeholders like `[PHONE]` and `[EMAIL]`. Raw uploads stay in ephemeral session memory and clear completely with one click on **Wipe**.
- **Works offline or with your own Gemini key:** Built-in **Scikit-learn** and **PyTorch** models power local style retrieval, scoring, and benchmarks out of the box—or pair with your session-only Gemini API key for full generative responses and screenshot transcription.

---

## Machine Learning Architecture

Cadence combines classical NLP retrieval, supervised speaker classification, and contrastive deep learning inside a lightweight FastAPI service:

| Module | Role |
| :--- | :--- |
| **[`pii.py`](pii.py)** | Regex & custom-name PII scrubber (`[EMAIL]`, `[PHONE]`, `[URL]`, `[HANDLE]`, `[ID_NUM]`, `[PERSON]`), safety intent filters, and parsers for Hinglish/Markdown transcripts, email threads, and Meta/Instagram `message_1.json` exports. |
| **[`style_ml.py`](style_ml.py)** | **Scikit-learn** hybrid word (1–2 gram) + character (3–5 gram) `TfidfVectorizer` Style-RAG retriever, 9-feature numeric cadence extractor, and `LogisticRegression` speaker-style probability scorer. |
| **[`pytorch_model.py`](pytorch_model.py)** | **PyTorch** `StyleEncoderNet` (`Linear → LayerNorm → GELU → Dropout → 32-D L2-normalized embedding`) trained contrastively per session using `CosineEmbeddingLoss` and `AdamW` across same-speaker vs. cross-speaker pairs. |
| **[`eval_benchmark.py`](eval_benchmark.py)** | Reproducible **70/30 held-out evaluation** comparing a generic prompt baseline against the Scikit-learn + PyTorch Style-RAG pipeline across style similarity, classifier confidence, and latency. |
| **[`server.py`](server.py)** | FastAPI server exposing `/api/ingest/text`, `/api/ingest/screenshots`, `/api/models`, `/api/simulate`, `/api/benchmark`, and `/api/wipe`, plus serving the 3-column dark workspace in `static/`. |

---

## Quick Start (Python 3.11+)

```bash
git clone https://github.com/swastikgarg07-create/cadence-app.git
cd cadence-app

python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
uvicorn server:app --host 127.0.0.1 --port 8080
```

Open **`http://127.0.0.1:8080`** in your browser.

---

## Using the Studio

1. **Load a conversation:** Pick a built-in synthetic preset (*Hinglish*, *Cofounder*, *Friend*, *ML Manager*), paste a chat/email transcript, upload an Instagram `message_1.json`, or drop 10–15 chat screenshots (with a session Gemini API key).
2. **Test a message or draft:** Use **Simulate** mode to see how that communication profile would likely respond, or **Coach** mode for feedback on your draft.
3. **Inspect ML metrics:** View average words/turn, lowercase ratio, PyTorch contrastive loss, Scikit-learn speaker accuracy, Top-K Style-RAG matches, and the live **70/30 Held-Out Benchmark** in the right-hand inspector.
4. **Wipe anytime:** Click **Wipe** in the top bar to purge all session turns, models, and keys from memory.

---

## Privacy & Safety Guardrails

- **Private practice only:** Outputs are labeled as AI simulations for rehearsal and coaching—never auto-sent to external apps.
- **Abuse filtering:** Prompts involving harassment, intimidation, or financial/credential deception are blocked at the API layer.
- **Zero persistence:** Conversations and optional API keys remain strictly in memory for the active session.
