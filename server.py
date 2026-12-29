"""FastAPI server for Cadence — PyTorch + Scikit-learn + Apple Pro Obsidian Studio."""

from __future__ import annotations

import base64
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx
import sklearn
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from eval_benchmark import run_heldout_benchmark
from pii import (
    ChatTurn,
    check_safety_intent,
    parse_instagram_json,
    parse_transcript_or_email,
    redact_pii,
)
from pytorch_model import PyTorchStyleReranker
from style_ml import SklearnStyleRAG, StyleDNA, analyze_style_dna

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

PRESETS: Dict[str, Dict[str, Any]] = {
    "hinglish": {
        "label": "Hinglish Best Friend",
        "target": "Rohan",
        "text": (
            "1. **Rohan:** Bhai kya scene hai weekend ka?\n"
            "2. **Kabir:** Kuch khaas nahi yaar, bas wahi boring office work. Tu bata?\n"
            "3. **Rohan:** Soch raha tha Manali nikal chalte hain Friday night.\n"
            "4. **Kabir:** Ek Zingbus hai 9:30 PM ki, 1150 per seat. Reviews bhi achhe hain.\n"
            "5. **Rohan:** Haan check kar, ISBT Kashmiri Gate se 9 PM ke aas paas wali dekhna.\n"
            "6. **Kabir:** Done, payment kar raha hoon. Call 98111-22334 if needed.\n"
            "7. **Rohan:** Heavy jackets rakh lena, thand hogi.\n"
            "8. **Kabir:** Haan bhai, thermal aur gloves bhi rakh lunga."
        ),
    },
    "founder": {
        "label": "Startup Cofounder",
        "target": "Alex",
        "text": (
            "You: Hey Alex, should we push beta launch to Friday?\n"
            "Alex: Nope — ship Wednesday. Onboarding polish can wait for v1.1.\n"
            "You: Even if analytics misses mobile filters?\n"
            "Alex: 100%. Nobody churns over a missing filter; they churn if we stall.\n"
            "You: Investor update tonight?\n"
            "Alex: Send tonight. 4 bullets max. Keep it punchy.\n"
            "You: Pricing for Acme?\n"
            "Alex: Quote $499/mo annual, ping alex@acmedemo.io or +1 415-555-0192 if needed."
        ),
    },
    "friend": {
        "label": "Casual Friend",
        "target": "Riya",
        "text": (
            "You: Are we still doing coffee at 5?\n"
            "Riya: bro traffic is literally a parking lot rn, give me 20 mins max\n"
            "You: No stress, grabbed a table inside.\n"
            "Riya: lifesaver!! order me an iced americano pls, zero sugar\n"
            "You: Did you finish system design prep?\n"
            "Riya: lowkey halfway through lol... caching makes sense now tho\n"
            "You: Quiz each other after coffee?\n"
            "Riya: yesss 100%, text me on 98100-44321 if they give our table away"
        ),
    },
    "recruiter": {
        "label": "ML Hiring Manager",
        "target": "Dr. Nair",
        "text": (
            "You: Thanks for reviewing my project!\n"
            "Dr. Nair: Walk me through how you measured style fidelity on a held-out split.\n"
            "You: Mostly manual testing so far.\n"
            "Dr. Nair: Separate a validation split, benchmark Baseline vs Style-RAG, and log latency.\n"
            "You: Should I train a local PyTorch model too?\n"
            "Dr. Nair: Yes — even a lightweight neural encoder shows you understand loss curves and tradeoffs.\n"
            "You: What about privacy?\n"
            "Dr. Nair: Scrub PII on ingestion and keep uploads ephemeral. Send updates to careers@labdemo.org."
        ),
    },
}


@dataclass
class SessionState:
    turns: List[ChatTurn] = field(default_factory=list)
    target_speaker: str = "Rohan"
    label: str = "Hinglish Best Friend"
    pii_redactions: int = 0
    rag: SklearnStyleRAG = field(default_factory=SklearnStyleRAG)
    torch_net: PyTorchStyleReranker = field(default_factory=PyTorchStyleReranker)
    torch_loss: float = 0.0
    clf_acc: float = 0.0


SESSIONS: Dict[str, SessionState] = {}


def get_session(session_id: str) -> SessionState:
    sid = session_id or "default"
    if sid not in SESSIONS:
        SESSIONS[sid] = SessionState()
    return SESSIONS[sid]


def serialize_dna(dna: StyleDNA) -> Dict[str, Any]:
    return {
        "turn_count": dna.turn_count,
        "avg_words": dna.avg_words,
        "lowercase_pct": dna.lowercase_pct,
        "exclaim_rate": dna.exclaim_rate,
        "question_rate": dna.question_rate,
        "tone_tags": dna.tone_tags,
        "top_tokens": dna.top_tokens,
    }


def apply_ingestion(
    sess: SessionState,
    raw_turns: List[ChatTurn],
    target_speaker: str,
    mask_names: List[str],
    label: str,
) -> Dict[str, Any]:
    total_red = 0
    scrubbed: List[ChatTurn] = []
    for t in raw_turns:
        cleaned, cnt = redact_pii(t.text, mask_names)
        total_red += cnt
        scrubbed.append(ChatTurn(speaker=t.speaker, text=cleaned))

    sess.turns = scrubbed
    sess.target_speaker = target_speaker.strip() or (
        next((t.speaker for t in scrubbed if t.speaker.lower() not in {"you", "me"}), "Contact")
    )
    sess.label = label
    sess.pii_redactions = total_red

    sk_stats = sess.rag.fit(scrubbed, sess.target_speaker)
    nn_stats = sess.torch_net.train_contrastive(scrubbed, epochs=35)
    sess.clf_acc = sk_stats.get("speaker_clf_acc", 0.0)
    sess.torch_loss = nn_stats.get("final_loss", 0.0)

    dna = analyze_style_dna(scrubbed, sess.target_speaker)
    return {
        "label": sess.label,
        "target_speaker": sess.target_speaker,
        "turn_count": len(scrubbed),
        "pii_redactions": sess.pii_redactions,
        "torch_loss": sess.torch_loss,
        "clf_acc": sess.clf_acc,
        "dna": serialize_dna(dna),
        "corpus": [{"speaker": t.speaker, "text": t.text} for t in scrubbed[-20:]],
    }


class TextIngestReq(BaseModel):
    session_id: str = "default"
    kind: str = "text"  # "text" | "instagram" | "preset"
    content: str = ""
    preset_id: str = ""
    target_speaker: str = ""
    mask_names: str = ""


class ModelsReq(BaseModel):
    api_key: str


class SimulateReq(BaseModel):
    session_id: str = "default"
    message: str
    mode: str = "simulator"  # "simulator" | "coach"
    consent: bool = True
    api_key: str = ""
    model: str = ""
    target_speaker: str = ""


class SessionReq(BaseModel):
    session_id: str = "default"


app = FastAPI(title="Cadence — PyTorch + Scikit-learn Studio")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_home() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/favicon.ico")
def favicon() -> Response:
    return Response(status_code=204)


@app.get("/api/health")
def health() -> Dict[str, str]:
    return {
        "status": "ok",
        "torch": torch.__version__,
        "sklearn": sklearn.__version__,
    }


@app.get("/api/presets")
def list_presets() -> Dict[str, Any]:
    return {
        k: {"label": v["label"], "target": v["target"]}
        for k, v in PRESETS.items()
    }


@app.post("/api/ingest/text")
def ingest_text(req: TextIngestReq) -> Dict[str, Any]:
    sess = get_session(req.session_id)
    masks = [m.strip() for m in req.mask_names.split(",") if m.strip()]

    if req.kind == "preset":
        preset = PRESETS.get(req.preset_id)
        if not preset:
            raise HTTPException(status_code=404, detail="Unknown preset")
        turns, detected = parse_transcript_or_email(preset["text"], req.target_speaker or preset["target"])
        return apply_ingestion(sess, turns, req.target_speaker or detected, masks, preset["label"])

    if req.kind == "instagram":
        try:
            turns, detected = parse_instagram_json(req.content, req.target_speaker)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid Instagram JSON: {exc}") from exc
        if not turns:
            raise HTTPException(status_code=400, detail="No text messages found in Instagram export")
        return apply_ingestion(sess, turns, req.target_speaker or detected, masks, "Instagram Export")

    turns, detected = parse_transcript_or_email(req.content, req.target_speaker)
    if not turns:
        raise HTTPException(status_code=400, detail="No conversation turns found in input text")
    return apply_ingestion(sess, turns, req.target_speaker or detected, masks, "Transcript / Email")


def _clean_json_text(raw: str) -> str:
    txt = (raw or "{}").strip()
    txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.I)
    txt = re.sub(r"\s*```$", "", txt)
    return txt


async def _list_models_remote(api_key: str) -> List[str]:
    async with httpx.AsyncClient(timeout=20.0) as client:
        res = await client.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            params={"key": api_key.strip()},
        )
    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code, detail=res.text[:200])
    models = []
    for m in res.json().get("models", []):
        methods = m.get("supportedGenerationMethods", [])
        mid = str(m.get("name", "")).replace("models/", "")
        if "generateContent" in methods and mid and not re.search(r"embedding|imagen|veo|tts|aqa|robotics", mid, re.I):
            models.append(mid)

    def rank(mid: str) -> int:
        s = 0
        if "gemini-3" in mid:
            s += 400
        elif "gemini-2.5" in mid:
            s += 300
        elif "gemini-2.0" in mid:
            s += 200
        if "flash" in mid:
            s += 30
        if "lite" in mid:
            s -= 10
        if "preview" in mid or "exp" in mid:
            s -= 5
        return s

    models.sort(key=rank, reverse=True)
    return models


@app.post("/api/models")
async def discover_models(req: ModelsReq) -> Dict[str, Any]:
    if len(req.api_key.strip()) < 15:
        raise HTTPException(status_code=400, detail="Enter a valid Gemini API key")
    models = await _list_models_remote(req.api_key)
    return {"models": models}


@app.post("/api/ingest/screenshots")
async def ingest_screenshots(
    session_id: str = Form("default"),
    api_key: str = Form(...),
    model: str = Form(""),
    target_speaker: str = Form(""),
    mask_names: str = Form(""),
    files: List[UploadFile] = File(...),
) -> Dict[str, Any]:
    if len(api_key.strip()) < 15:
        raise HTTPException(status_code=400, detail="Gemini API key required to transcribe screenshot images")
    if not files:
        raise HTTPException(status_code=400, detail="No screenshots uploaded")

    chosen_model = model.strip()
    if not chosen_model:
        avail = await _list_models_remote(api_key)
        chosen_model = avail[0] if avail else "gemini-2.5-flash"

    hint = f" (target hint: {target_speaker})" if target_speaker.strip() else ""
    parts: List[Dict[str, Any]] = [
        {
            "text": (
                "Transcribe EVERY chat bubble visible in these screenshots in chronological order. "
                "Support English, Hindi, and code-mixed Hinglish verbatim. Use 'You' for right-aligned "
                f"outgoing bubbles and the other participant's name or 'Contact' for incoming bubbles{hint}. "
                'Return strict JSON: {"target_speaker":"string","turns":[{"speaker":"string","text":"string"}]}.'
            )
        }
    ]
    for up in files[:15]:
        raw_bytes = await up.read()
        parts.append(
            {
                "inline_data": {
                    "mime_type": up.content_type or "image/png",
                    "data": base64.b64encode(raw_bytes).decode("ascii"),
                }
            }
        )

    async with httpx.AsyncClient(timeout=45.0) as client:
        res = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent",
            params={"key": api_key.strip()},
            json={
                "contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
            },
        )
        if res.status_code == 404:
            avail = await _list_models_remote(api_key)
            if avail and avail[0] != chosen_model:
                chosen_model = avail[0]
                res = await client.post(
                    f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent",
                    params={"key": api_key.strip()},
                    json={
                        "contents": [{"role": "user", "parts": parts}],
                        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
                    },
                )

    if res.status_code != 200:
        raise HTTPException(status_code=res.status_code, detail=res.text[:220])

    raw_text = (
        res.json()
        .get("candidates", [{}])[0]
        .get("content", {})
        .get("parts", [{}])[0]
        .get("text", "{}")
    )
    parsed = json.loads(_clean_json_text(raw_text))
    raw_list = parsed if isinstance(parsed, list) else (parsed.get("turns") or parsed.get("messages") or [])
    turns = [
        ChatTurn(
            speaker=str(item.get("speaker") or item.get("sender") or "Contact").strip(),
            text=str(item.get("text") or item.get("message") or "").strip(),
        )
        for item in raw_list
        if isinstance(item, dict) and str(item.get("text") or item.get("message") or "").strip()
    ]
    if not turns:
        raise HTTPException(status_code=422, detail=f"No dialogue turns detected ({raw_text[:120]})")

    detected = (
        parsed.get("target_speaker", "").strip()
        if isinstance(parsed, dict)
        else ""
    ) or target_speaker.strip() or next((t.speaker for t in turns if t.speaker.lower() not in {"you", "me"}), "Contact")

    sess = get_session(session_id)
    masks = [m.strip() for m in mask_names.split(",") if m.strip()]
    out = apply_ingestion(sess, turns, detected, masks, f"Screenshots ({len(files)})")
    out["model_used"] = chosen_model
    return out


@app.post("/api/simulate")
async def simulate(req: SimulateReq) -> Dict[str, Any]:
    if not req.consent:
        raise HTTPException(status_code=403, detail="Confirm Private Rehearsal Gate first.")
    allowed, reason = check_safety_intent(req.message)
    if not allowed:
        raise HTTPException(status_code=400, detail=reason)

    sess = get_session(req.session_id)
    if not sess.turns:
        raise HTTPException(status_code=400, detail="Load a conversation or preset first.")

    persona = req.target_speaker.strip() or sess.target_speaker
    matches = sess.rag.retrieve(req.message, top_k=3)
    dna = analyze_style_dna(sess.turns, persona)
    rag_payload = [{"speaker": t.speaker, "text": t.text, "score": s} for t, s in matches]

    reply_text = ""
    coach_note = ""
    engine_used = "PyTorch + Scikit-learn (Offline)"

    if len(req.api_key.strip()) >= 15:
        chosen_model = req.model.strip()
        if not chosen_model:
            avail = await _list_models_remote(req.api_key)
            chosen_model = avail[0] if avail else "gemini-2.5-flash"

        style_summary = f"Avg words/turn: {dna.avg_words}, Lowercase: {dna.lowercase_pct}%, Tone: {', '.join(dna.tone_tags)}"
        examples = "\n".join(f'- {t.speaker} (sim {s}): "{t.text}"' for t, s in matches)
        recent = "\n".join(f"{t.speaker}: {t.text}" for t in sess.turns[-60:])

        if req.mode == "coach":
            sys_prompt = (
                f"You are a Private Reply Coach. Rewrite or advise on the user's draft so it resonates with {persona} "
                f"({style_summary}). Match Hinglish/English if present. Never generate harassment or fraud. "
                'Return strict JSON: {"reply":"string","coach_note":"1 short sentence"}.'
            )
        else:
            sys_prompt = (
                f'You are a Private Conversation Simulator simulating "{persona}" for rehearsal only. '
                f"Keep strictly to {persona}'s cadence ({style_summary}) and keep message length close to {dna.avg_words} words. "
                f"Stay grounded in {persona} and the conversation below—if asked your name, answer as {persona}. "
                'Return strict JSON: {"reply":"string","coach_note":"1 short sentence"}.'
            )

        body = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {
                            "text": (
                                f"{sys_prompt}\n\nConversation context:\n{recent}\n\n"
                                f"Retrieved Style-RAG turns:\n{examples}\n\nUser message:\n{req.message}"
                            )
                        }
                    ],
                }
            ],
            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.65},
        }

        async with httpx.AsyncClient(timeout=30.0) as client:
            res = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent",
                params={"key": req.api_key.strip()},
                json=body,
            )
            if res.status_code == 404:
                avail = await _list_models_remote(req.api_key)
                if avail and avail[0] != chosen_model:
                    chosen_model = avail[0]
                    res = await client.post(
                        f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent",
                        params={"key": req.api_key.strip()},
                        json=body,
                    )

        if res.status_code != 200:
            raise HTTPException(status_code=res.status_code, detail=res.text[:220])

        raw_txt = (
            res.json()
            .get("candidates", [{}])[0]
            .get("content", {})
            .get("parts", [{}])[0]
            .get("text", "{}")
        )
        parsed = json.loads(_clean_json_text(raw_txt))
        reply_text = str(parsed.get("reply") or raw_txt)
        coach_note = str(parsed.get("coach_note") or f"Grounded with {chosen_model} + Style-RAG.")
        engine_used = f"Gemini ({chosen_model}) + PyTorch"
    else:
        lead = matches[0][0].text if matches else "Keep it direct."
        is_casual = dna.lowercase_pct >= 45
        if req.mode == "coach":
            reply_text = (
                f"Keep it close to {persona}'s ~{dna.avg_words}-word cadence—similar to \"{lead[:72]}\"."
            )
        elif re.search(r"\b(your name|who are you|who is this)\b", req.message, re.I):
            reply_text = f"it's {persona.lower()} bro" if is_casual else f"It's {persona}."
        else:
            reply_text = lead if len(lead.split()) <= 18 else f"{lead[:95]}..."
        coach_note = f"Offline Style-RAG match (avg {dna.avg_words} words, {', '.join(dna.tone_tags)})."

    nn_sim = sess.torch_net.neural_similarity(reply_text, sess.turns)
    clf_prob = sess.rag.score_speaker_probability(reply_text, persona)

    return {
        "persona": persona,
        "reply": reply_text,
        "coach_note": coach_note,
        "engine": engine_used,
        "torch_sim": nn_sim,
        "sklearn_prob": clf_prob,
        "rag_matches": rag_payload,
    }


@app.post("/api/benchmark")
def benchmark(req: SessionReq) -> Dict[str, Any]:
    sess = get_session(req.session_id)
    if not sess.turns:
        raise HTTPException(status_code=400, detail="Load a conversation first.")
    return run_heldout_benchmark(sess.turns, sess.target_speaker)


@app.post("/api/wipe")
def wipe(req: SessionReq) -> Dict[str, str]:
    SESSIONS.pop(req.session_id or "default", None)
    return {"status": "wiped"}
