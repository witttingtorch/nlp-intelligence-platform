from __future__ import annotations

from datetime import datetime
from typing import Dict
import json
import hashlib


# ============================================================
# Audit Log Entry
# ============================================================

def _hash_payload(payload: Dict) -> str:
    """
    Hash payload for integrity verification.
    """
    encoded = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def create_audit_log(
    *,
    action: str,
    actor: str,
    entity_id: str,
    metadata: Dict,
) -> Dict:
    """
    Create an immutable audit log record.
    """
    timestamp = datetime.utcnow().isoformat()

    record = {
        "timestamp": timestamp,
        "action": action,
        "actor": actor,
        "entity_id": entity_id,
        "metadata": metadata,
    }

    record["hash"] = _hash_payload(record)

    return record


# ============================================================
# Example Usage
# ============================================================

def audit_gdpr_deletion(user_id: str, actor: str) -> Dict:
    return create_audit_log(
        action="GDPR_DELETE",
        actor=actor,
        entity_id=user_id,
        metadata={"status": "completed"},
    )
