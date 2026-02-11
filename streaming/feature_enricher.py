from __future__ import annotations

from typing import Dict
from features.feature_store import FeatureStore


class FeatureEnricher:
    """
    Enrich streaming events with online features.
    """

    def __init__(self, feature_store: FeatureStore):
        self.feature_store = feature_store

    def enrich(self, event: Dict) -> Dict:
        """
        Add feature context to an event.
        """
        entity_id = str(event["user_id"])

        features = self.feature_store.get_features(
            entity_id=entity_id,
            feature_names=[
                "last_churn_score",
                "interaction_count_7d",
            ],
        )

        enriched = {
            **event,
            "features": features,
        }

        return enriched
