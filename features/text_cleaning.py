from __future__ import annotations

import re
import unicodedata
from typing import Dict, Optional

# ------------------------------------------------------------
# Precompiled regex patterns (performance-critical)
# ------------------------------------------------------------

_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"\+?\d[\d\-\s]{7,}\d")
_MULTI_SPACE_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]")


# ------------------------------------------------------------
# Core Cleaning Utilities
# ------------------------------------------------------------

def normalize_unicode(text: str) -> str:
    """
    Normalize unicode characters (NFKC) to reduce encoding variance.
    """
    return unicodedata.normalize("NFKC", text)


def strip_urls(text: str) -> str:
    """
    Remove URLs while preserving surrounding context.
    """
    return _URL_RE.sub(" ", text)


def redact_pii(text: str) -> str:
    """
    Redact common PII patterns.

    NOTE:
    - Email & phone redaction is intentional
    - Names are NOT redacted here (NER handles that separately)
    """
    text = _EMAIL_RE.sub("[EMAIL]", text)
    text = _PHONE_RE.sub("[PHONE]", text)
    return text


def normalize_whitespace(text: str) -> str:
    """
    Collapse repeated whitespace into single spaces.
    """
    return _MULTI_SPACE_RE.sub(" ", text).strip()


def remove_punctuation(text: str) -> str:
    """
    Remove punctuation while keeping alphanumerics and spaces.
    """
    return _PUNCT_RE.sub("", text)


# ------------------------------------------------------------
# High-Level Cleaning Pipeline
# ------------------------------------------------------------

def clean_text(
    text: str,
    *,
    lowercase: bool = True,
    remove_urls: bool = True,
    remove_punct: bool = False,
    redact_sensitive: bool = True,
    max_length: Optional[int] = None,
) -> str:
    """
    Production-grade text cleaning pipeline.

    Guarantees:
    - Deterministic output
    - No training–serving skew
    - Privacy-safe normalization
    - Config-driven behavior

    Args:
        text: Raw input text
        lowercase: Convert to lowercase
        remove_urls: Strip URLs
        remove_punct: Remove punctuation (off by default)
        redact_sensitive: Redact PII (email, phone)
        max_length: Optional hard character limit

    Returns:
        Cleaned text string
    """
    if not isinstance(text, str):
        raise TypeError("text must be a string")

    text = normalize_unicode(text)

    if remove_urls:
        text = strip_urls(text)

    if redact_sensitive:
        text = redact_pii(text)

    if lowercase:
        text = text.lower()

    if remove_punct:
        text = remove_punctuation(text)

    text = normalize_whitespace(text)

    if max_length is not None:
        text = text[:max_length]

    return text


# ------------------------------------------------------------
# Batch Interface (Inference / Training)
# ------------------------------------------------------------

def clean_text_batch(
    texts: list[str],
    config: Optional[Dict] = None,
) -> list[str]:
    """
    Clean a batch of texts using shared configuration.

    Args:
        texts: List of raw text inputs
        config: Optional dict aligned with configs/base.yaml

    Returns:
        List of cleaned text strings
    """
    config = config or {}

    return [
        clean_text(
            t,
            lowercase=config.get("lowercase", True),
            remove_urls=config.get("remove_urls", True),
            remove_punct=config.get("remove_punctuation", False),
            redact_sensitive=config.get("pii_redaction", True),
            max_length=config.get("max_length"),
        )
        for t in texts
    ]

