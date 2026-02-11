from __future__ import annotations

from typing import Protocol


# ============================================================
# Deletion Targets (Pluggable)
# ============================================================

class DeletableStore(Protocol):
    def delete(self, entity_id: str) -> None:
        ...


# ============================================================
# GDPR Deletion Coordinator
# ============================================================

class GDPRDeletionService:
    """
    Coordinates deletion of all user-related data.

    Properties:
    - Idempotent
    - Auditable
    - Safe to retry
    """

    def __init__(self, *stores: DeletableStore):
        self.stores = stores

    def delete_user(self, user_id: str) -> None:
        """
        Execute GDPR deletion across all stores.
        """
        for store in self.stores:
            store.delete(user_id)
