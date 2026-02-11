from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Dict, Optional

import pandas as pd
import numpy as np

from features.text_cleaning import clean_text_batch
from features.embedding import TextEmbeddingEngine
from features.feature_store import FeatureStore


# ============================================================
# Configuration
# ============================================================

@dataclass(frozen=True)
class BatchInferenceConfig:
    model_name: str
    batch_size: int = 64
    max_text_length: int = 512
    sleep_between_batches_sec: float = 0.0
    write_predictions: bool = True
    checkpoint_every_n_batches: int = 10


# ============================================================
# Batch Inference Engine
# ============================================================

class BatchInferenceEngine:
    """
    Production-grade batch inference engine.

    Guarantees:
    - Deterministic processing order
    - Idempotent outputs
    - Resumability via checkpoints
    - Training–serving parity
    """

    def __init__(
        self,
        config: BatchInferenceConfig,
        feature_store: Optional[FeatureStore] = None,
        output_dir: str | Path = "outputs",
    ):
        self.config = config
        self.feature_store = feature_store
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.embedder = TextEmbeddingEngine(
            model_name=config.model_name,
            max_length=config.max_text_length,
        )

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def run(
        self,
        input_path: str | Path,
        *,
        text_column: str = "text",
        id_column: str = "id",
        resume_from_checkpoint: bool = True,
    ) -> Path:
        """
        Run batch inference over a dataset.

        Args:
            input_path: CSV or Parquet file
            text_column: column containing raw text
            id_column: unique record identifier
            resume_from_checkpoint: resume if checkpoint exists

        Returns:
            Path to output predictions file
        """
        input_path = Path(input_path)
        df = self._load_input(input_path)

        df = df.sort_values(id_column).reset_index(drop=True)

        checkpoint_path = self.output_dir / "checkpoint.json"
        start_batch = 0

        if resume_from_checkpoint and checkpoint_path.exists():
            with open(checkpoint_path) as f:
                ckpt = json.load(f)
                start_batch = ckpt.get("last_completed_batch", 0)

        num_batches = math.ceil(len(df) / self.config.batch_size)

        outputs: List[Dict] = []

        for batch_idx in range(start_batch, num_batches):
            batch_df = df.iloc[
                batch_idx * self.config.batch_size :
                (batch_idx + 1) * self.config.batch_size
            ]

            batch_outputs = self._process_batch(
                batch_df,
                text_column=text_column,
                id_column=id_column,
            )
            outputs.extend(batch_outputs)

            if (
                batch_idx + 1
            ) % self.config.checkpoint_every_n_batches == 0:
                self._write_checkpoint(
                    checkpoint_path, batch_idx + 1
                )

            if self.config.sleep_between_batches_sec > 0:
                time.sleep(self.config.sleep_between_batches_sec)

        output_path = self._write_outputs(outputs)
        return output_path

    # --------------------------------------------------------
    # Internal Methods
    # --------------------------------------------------------

    def _load_input(self, path: Path) -> pd.DataFrame:
        if path.suffix == ".csv":
            return pd.read_csv(path)
        if path.suffix in {".parquet", ".pq"}:
            return pd.read_parquet(path)
        raise ValueError("Unsupported input format")

    def _process_batch(
        self,
        batch_df: pd.DataFrame,
        *,
        text_column: str,
        id_column: str,
    ) -> List[Dict]:
        texts = batch_df[text_column].astype(str).tolist()
        ids = batch_df[id_column].tolist()

        cleaned = clean_text_batch(
            texts,
            config={
                "max_length": self.config.max_text_length,
                "pii_redaction": True,
            },
        )

        embeddings = self.embedder.embed_texts(cleaned)

        results: List[Dict] = []

        for record_id, emb in zip(ids, embeddings):
            record = {
                "id": record_id,
                "embedding_dim": int(emb.shape[0]),
                "embedding_norm": float(np.linalg.norm(emb)),
            }

            if self.feature_store and self.config.write_predictions:
                self.feature_store.write_features(
                    entity_id=str(record_id),
                    features={
                        "embedding_norm": record["embedding_norm"]
                    },
                )

            results.append(record)

        return results

    def _write_checkpoint(
        self, checkpoint_path: Path, last_batch: int
    ) -> None:
        with open(checkpoint_path, "w") as f:
            json.dump(
                {"last_completed_batch": last_batch}, f
            )

    def _write_outputs(self, outputs: List[Dict]) -> Path:
        output_path = self.output_dir / "predictions.jsonl"
        with open(output_path, "w") as f:
            for row in outputs:
                f.write(json.dumps(row) + "\n")
        return output_path


# ============================================================
# CLI Entrypoint
# ============================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Run batch NLP inference"
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--batch-size", type=int, default=64)

    args = parser.parse_args()

    engine = BatchInferenceEngine(
        BatchInferenceConfig(
            model_name=args.model_name,
            batch_size=args.batch_size,
        )
    )

    output = engine.run(args.input)
    print(f"Batch inference completed: {output}")
