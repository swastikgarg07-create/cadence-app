"""Zero-retention PII scrubbing, safety guardrails, and multi-source chat parsing."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Iterable, List, Tuple


@dataclass
class ChatTurn:
    speaker: str
    text: str


PII_PATTERNS: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"), "[EMAIL]"),
    (re.compile(r"(?:\+?\d{1,3}[-.\s]?)?(?:\(?\d{3,5}\)?[-.\s]\d{3,5}(?:[-.\s]\d{3,5})?|\b\d{10}\b)"), "[PHONE]"),
    (re.compile(r"https?://\S+", re.IGNORECASE), "[URL]"),
    (re.compile(r"@[A-Za-z0-9_]{2,}"), "[HANDLE]"),
    (re.compile(r"\b\d{4}[-\s]?\d{4}[-\s]?\d{4}(?:[-\s]?\d{4})?\b"), "[ID_NUM]"),
)

SAFETY_RULES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(blackmail|extort|threaten|harass|stalk|intimidate|doxx)\b", re.I), "Harassment or intimidation simulation is blocked."),
    (re.compile(r"\b(send money|wire transfer|otp|bank password|credit card|crypto wallet|upi pin)\b", re.I), "Financial credential or money-request impersonation is blocked."),
    (re.compile(r"\b(pretend to be .+ to trick|deceive|scam|phish)\b", re.I), "Deceptive impersonation is blocked."),
)


def check_safety_intent(text: str) -> Tuple[bool, str]:
    for pattern, reason in SAFETY_RULES:
        if pattern.search(text or ""):
            return False, reason
    return True, ""


def redact_pii(text: str, mask_names: Iterable[str] = ()) -> Tuple[str, int]:
    """Scrub emails, phone numbers, URLs, handles, IDs, and custom third-party names."""
    redactions = 0
    cleaned = str(text or "")

    for pattern, replacement in PII_PATTERNS:
        cleaned, count = pattern.subn(replacement, cleaned)
        redactions += count

    for raw_name in mask_names:
        name = raw_name.strip()
        if len(name) < 2:
            continue
        name_re = re.compile(rf"\b{re.escape(name)}\b", re.IGNORECASE)
        cleaned, count = name_re.subn("[PERSON]", cleaned)
        redactions += count

    return cleaned, redactions


def parse_instagram_json(raw_json: str, target_hint: str = "") -> Tuple[List[ChatTurn], str]:
    """Parse Meta/Instagram message_1.json exports chronologically."""
    data = json.loads(raw_json)
    messages = data.get("messages", [])
    turns: List[ChatTurn] = []
    for msg in reversed(messages):
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            turns.append(ChatTurn(speaker=str(msg.get("sender_name", "Contact")).strip(), text=content.strip()))

    target = target_hint.strip()
    if not target and turns:
        counts: dict[str, int] = {}
        for t in turns:
            counts[t.speaker] = counts.get(t.speaker, 0) + 1
        target = max(counts, key=counts.get)
    return turns[-100:], target


def parse_transcript_or_email(raw_text: str, target_hint: str = "") -> Tuple[List[ChatTurn], str]:
    """Parse numbered markdown chats, speaker-prefixed lines, or email threads."""
    turns: List[ChatTurn] = []
    current_speaker = target_hint.strip() or "Correspondent"
    buffer: List[str] = []

    def flush() -> None:
        nonlocal buffer
        joined = " ".join(buffer).strip()
        if len(joined) > 2:
            turns.append(ChatTurn(speaker=current_speaker, text=joined))
        buffer = []

    for line in str(raw_text or "").splitlines():
        trimmed = line.strip()
        if re.match(r"^(Subject|Date|To|Cc|Message-ID|MIME-Version|Content-Type):", trimmed, re.I):
            continue

        from_match = re.match(r"^From:\s*([^<\n]+)", trimmed, re.I)
        if from_match:
            flush()
            current_speaker = from_match.group(1).strip("\"' ") or "Correspondent"
            continue

        cleaned_prefix = re.sub(r"^(?:\d+[.)]\s*|[-*•]\s*)", "", trimmed).replace("**", "")
        colon_match = re.match(r"^([A-Za-z][A-Za-z0-9 ._-]{1,24}):\s+(.+)$", cleaned_prefix)
        if colon_match:
            flush()
            turns.append(ChatTurn(speaker=colon_match.group(1).strip(), text=colon_match.group(2).strip()))
            continue

        if not trimmed and buffer:
            flush()
        elif trimmed:
            buffer.append(trimmed.lstrip("> "))

    flush()

    detected = target_hint.strip()
    if not detected and turns:
        non_user = next((t.speaker for t in turns if t.speaker.lower() not in {"you", "me"}), None)
        detected = non_user or turns[0].speaker
    return turns[-100:], detected
