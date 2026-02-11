from __future__ import annotations

from typing import Dict


# ============================================================
# Alert Definitions
# ============================================================

class Alert:
    def __init__(
        self,
        name: str,
        severity: str,
        message: str,
        runbook: str,
    ):
        self.name = name
        self.severity = severity
        self.message = message
        self.runbook = runbook

    def as_dict(self) -> Dict[str, str]:
        return {
            "name": self.name,
            "severity": self.severity,
            "message": self.message,
            "runbook": self.runbook,
        }


# ============================================================
# Alert Generators
# ============================================================

def latency_alert(p95_latency_ms: float, sla_ms: float) -> Alert | None:
    if p95_latency_ms > sla_ms:
        return Alert(
            name="HighLatency",
            severity="critical",
            message=f"P95 latency {p95_latency_ms:.1f}ms exceeds SLA {sla_ms}ms",
            runbook="docs/runbooks.md#high-latency",
        )
    return None


def error_rate_alert(error_rate: float, threshold: float) -> Alert | None:
    if error_rate > threshold:
        return Alert(
            name="HighErrorRate",
            severity="critical",
            message=f"Error rate {error_rate:.2%} exceeds threshold",
            runbook="docs/runbooks.md#error-rate-spike",
        )
    return None


def drift_alert(drift_score: float, threshold: float) -> Alert | None:
    if drift_score > threshold:
        return Alert(
            name="ModelDriftDetected",
            severity="warning",
            message=f"Drift score {drift_score:.3f} exceeds threshold",
            runbook="docs/runbooks.md#prediction-drift",
        )
    return None


# ============================================================
# Alert Aggregation
# ============================================================

def collect_alerts(*alerts: Alert | None) -> list[Dict[str, str]]:
    """
    Filter and return active alerts.
    """
    return [
        alert.as_dict()
        for alert in alerts
        if alert is not None
    ]
