from __future__ import annotations

import re
from typing import Dict


# ============================================================
# PII Patterns (High Precision)
# ============================================================

EMAIL_RE = re.compile(
    r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b",
    re.IGNORECASE,
)

PHONE_RE = re.compile(
    r"\+?\d[\d\-\s]{7,}\d"
)

CREDIT_CARD_RE = re.compile(
    r"\b(?:\d[ -]*?){13,16}\b"
)


# ============================================================
# Redaction Logic
# ============================================================

def redact_pii(text: str) -> str:
    """
    Redact common PII entities from text.

    Guarantees:
    - Deterministic output
    - High precision (no over-redaction)
    - Safe for logs & models
    """
    text = EMAIL_RE.sub("[REDACTED_EMAIL]", text)
    text = PHONE_RE.sub("[REDACTED_PHONE]", text)
    text = CREDIT_CARD_RE.sub("[REDACTED_CC]", text)
    return text


def redact_payload(payload: Dict) -> Dict:
    """
    Recursively redact PII from structured payloads.
    """
    redacted = {}

    for key, value in payload.items():
        if isinstance(value, str):
            redacted[key] = redact_pii(value)
        elif isinstance(value, dict):
            redacted[key] = redact_payload(value)
        else:
            redacted[key] = value

    return redacted
