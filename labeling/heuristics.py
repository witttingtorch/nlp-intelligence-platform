from __future__ import annotations

from typing import Optional
import re


# ============================================================
# Label Constants
# ============================================================

INTENT_BILLING = "billing_issue"
INTENT_CANCELLATION = "cancellation_intent"
INTENT_BUG = "bug_report"
INTENT_FEATURE = "feature_request"
INTENT_GENERAL = "general_query"

SENTIMENT_POSITIVE = "positive"
SENTIMENT_NEGATIVE = "negative"

ABSTAIN = None


# ============================================================
# Precompiled Patterns (Performance + Consistency)
# ============================================================

_BILLING_RE = re.compile(
    r"\b(bill|billing|charge|charged|invoice|payment|refund)\b",
    re.IGNORECASE,
)

_CANCEL_RE = re.compile(
    r"\b(cancel|cancellation|unsubscribe|terminate|close\s+account)\b",
    re.IGNORECASE,
)

_BUG_RE = re.compile(
    r"\b(bug|error|crash|broken|not\s+working|fails?)\b",
    re.IGNORECASE,
)

_FEATURE_RE = re.compile(
    r"\b(feature\s+request|add\s+support|would\s+like|please\s+add)\b",
    re.IGNORECASE,
)

_POSITIVE_RE = re.compile(
    r"\b(thank(s)?|great|awesome|love|excellent|amazing)\b",
    re.IGNORECASE,
)

_NEGATIVE_RE = re.compile(
    r"\b(angry|frustrated|disappointed|terrible|worst|hate)\b",
    re.IGNORECASE,
)


# ============================================================
# Intent Labeling Functions
# ============================================================

def lf_billing_issue(text: str) -> Optional[str]:
    """
    High-precision billing issue detector.
    """
    if _BILLING_RE.search(text):
        return INTENT_BILLING
    return ABSTAIN


def lf_cancellation_intent(text: str) -> Optional[str]:
    """
    Detect explicit cancellation intent.
    """
    if _CANCEL_RE.search(text):
        return INTENT_CANCELLATION
    return ABSTAIN


def lf_bug_report(text: str) -> Optional[str]:
    """
    Detect bug or failure reports.
    """
    if _BUG_RE.search(text):
        return INTENT_BUG
    return ABSTAIN


def lf_feature_request(text: str) -> Optional[str]:
    """
    Detect explicit feature requests.
    """
    if _FEATURE_RE.search(text):
        return INTENT_FEATURE
    return ABSTAIN


# ============================================================
# Sentiment Labeling Functions
# ============================================================

def lf_positive_sentiment(text: str) -> Optional[str]:
    """
    High-precision positive sentiment detector.
    """
    if _POSITIVE_RE.search(text):
        return SENTIMENT_POSITIVE
    return ABSTAIN


def lf_negative_sentiment(text: str) -> Optional[str]:
    """
    High-precision negative sentiment detector.
    """
    if _NEGATIVE_RE.search(text):
        return SENTIMENT_NEGATIVE
    return ABSTAIN


# ============================================================
# Churn Risk Signals (Weak Labels)
# ============================================================

def lf_churn_risk_high(text: str) -> Optional[int]:
    """
    Weak churn risk indicator.
    Returns:
      1 = high churn risk
      None = abstain
    """
    if _CANCEL_RE.search(text) or _NEGATIVE_RE.search(text):
        return 1
    return ABSTAIN


def lf_churn_risk_low(text: str) -> Optional[int]:
    """
    Weak low churn indicator.
    """
    if _POSITIVE_RE.search(text):
        return 0
    return ABSTAIN


# ============================================================
# Rule Registry (for Snorkel / Label Models)
# ============================================================

INTENT_LFS = [
    lf_billing_issue,
    lf_cancellation_intent,
    lf_bug_report,
    lf_feature_request,
]

SENTIMENT_LFS = [
    lf_positive_sentiment,
    lf_negative_sentiment,
]

CHURN_LFS = [
    lf_churn_risk_high,
    lf_churn_risk_low,
]
