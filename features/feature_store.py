from __future__ import annotations

from typing import Dict, Iterable, Optional
from datetime import datetime

import pandas as pd


# ============================================================
# Feature Store Interface
# ============================================================

class FeatureStore:
    """
    Abstract feature store interface.

    Guarantees:
    - Online / offline feature parity
    - Deterministic feature retrieval
    - Time-aware feature access
    """

    def get_features(
        self,
        entity_id: str,
        feature_names: Iterable[str],
        as_of: Optional[datetime] = None,
    ) -> Dict[str, float]:
        raise NotImplementedError

    def write_features(
        self,
        entity_id: str,
        features: Dict[str, float],
        timestamp: Optional[datetime] = None,
    ) -> None:
        raise NotImplementedError


# ============================================================
# In-Memory Feature Store (Local / Tests)
# ============================================================

class InMemoryFeatureStore(FeatureStore):
    """
    In-memory feature store for:
    - Local development
    - Unit tests
    - CI pipelines

    This mirrors production semantics but without external deps.
    """

    def __init__(self):
        self._store: Dict[str, Dict[str, float]] = {}

    def get_features(
        self,
        entity_id: str,
        feature_names: Iterable[str],
        as_of: Optional[datetime] = None,
    ) -> Dict[str, float]:
        entity_features = self._store.get(entity_id, {})
        return {
            name: float(entity_features.get(name, 0.0))
            for name in feature_names
        }

    def write_features(
        self,
        entity_id: str,
        features: Dict[str, float],
        timestamp: Optional[datetime] = None,
    ) -> None:
        self._store.setdefault(entity_id, {})
        self._store[entity_id].update(features)


# ============================================================
# Offline Feature Store (Training)
# ============================================================

class OfflineFeatureStore(FeatureStore):
    """
    Offline feature store backed by tabular data (e.g. Parquet).

    Used for:
    - Model training
    - Backfills
    - Offline evaluation
    """

    def __init__(self, dataframe: pd.DataFrame):
        """
        Expected columns:
          - entity_id
          - feature_name
          - feature_value
          - timestamp
        """
        self.df = dataframe.copy()

    def get_features(
        self,
        entity_id: str,
        feature_names: Iterable[str],
        as_of: Optional[datetime] = None,
    ) -> Dict[str, float]:
        df = self.df[self.df["entity_id"] == entity_id]

        if as_of is not None:
            df = df[df["timestamp"] <= as_of]

        df = (
            df.sort_values("timestamp")
              .groupby("feature_name")
              .tail(1)
        )

        feature_map = dict(
            zip(df["feature_name"], df["feature_value"])
        )

        return {
            name: float(feature_map.get(name, 0.0))
            for name in feature_names
        }

    def write_features(
        self,
        entity_id: str,
        features: Dict[str, float],
        timestamp: Optional[datetime] = None,
    ) -> None:
        timestamp = timestamp or datetime.utcnow()

        rows = [
            {
                "entity_id": entity_id,
                "feature_name": k,
                "feature_value": v,
                "timestamp": timestamp,
            }
            for k, v in features.items()
        ]

        self.df = pd.concat(
            [self.df, pd.DataFrame(rows)],
            ignore_index=True,
        )


# ============================================================
# Online Feature Store (Inference)
# ============================================================

class OnlineFeatureStore(FeatureStore):
    """
    Online feature store abstraction.

    In production, this would wrap:
      - Redis
      - DynamoDB
      - Feast online store
    """

    def __init__(self, client):
        self.client = client

    def _key(self, entity_id: str, feature_name: str) -> str:
        return f"{entity_id}:{feature_name}"

    def get_features(
        self,
        entity_id: str,
        feature_names: Iterable[str],
        as_of: Optional[datetime] = None,
    ) -> Dict[str, float]:
        features: Dict[str, float] = {}

        for name in feature_names:
            value = self.client.get(self._key(entity_id, name))
            features[name] = float(value) if value is not None else 0.0

        return features

    def write_features(
        self,
        entity_id: str,
        features: Dict[str, float],
        timestamp: Optional[datetime] = None,
    ) -> None:
        for name, value in features.items():
            self.client.set(self._key(entity_id, name), value)


# ============================================================
# Feature Parity Guard
# ============================================================

def validate_feature_parity(
    offline: FeatureStore,
    online: FeatureStore,
    entity_id: str,
    feature_names: Iterable[str],
    tolerance: float = 1e-6,
) -> None:
    """
    Ensure offline and online feature values match within tolerance.
    Raises AssertionError on mismatch.
    """
    offline_features = offline.get_features(entity_id, feature_names)
    online_features = online.get_features(entity_id, feature_names)

    for name in feature_names:
        if abs(
            offline_features.get(name, 0.0)
            - online_features.get(name, 0.0)
        ) > tolerance:
            raise AssertionError(
                f"Feature parity violation for '{name}'"
            )
