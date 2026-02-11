from __future__ import annotations

import hashlib
from typing import List, Dict, Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel


# ============================================================
# Embedding Engine
# ============================================================

class TextEmbeddingEngine:
    """
    Production-grade text embedding engine.

    Guarantees:
    - Deterministic outputs
    - Training / inference parity
    - Batch-safe execution
    - Device-aware execution
    """

    def __init__(
        self,
        model_name: str,
        max_length: int = 512,
        device: Optional[str] = None,
        normalize: bool = True,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.normalize = normalize

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)

        self.model.to(self.device)
        self.model.eval()

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    @torch.no_grad()
    def embed_texts(self, texts: List[str]) -> np.ndarray:
        """
        Embed a batch of texts into fixed-size vectors.

        Args:
            texts: List[str]

        Returns:
            np.ndarray of shape (batch_size, embedding_dim)
        """
        if not texts:
            return np.empty((0, self.embedding_dim))

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )

        encoded = {k: v.to(self.device) for k, v in encoded.items()}

        outputs = self.model(**encoded)

        # Mean pooling with attention mask
        embeddings = self._mean_pooling(
            outputs.last_hidden_state,
            encoded["attention_mask"],
        )

        if self.normalize:
            embeddings = torch.nn.functional.normalize(
                embeddings, p=2, dim=1
            )

        return embeddings.cpu().numpy()

    # --------------------------------------------------------
    # Properties
    # --------------------------------------------------------

    @property
    def embedding_dim(self) -> int:
        return int(self.model.config.hidden_size)

    # --------------------------------------------------------
    # Internal Helpers
    # --------------------------------------------------------

    @staticmethod
    def _mean_pooling(
        token_embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Mean pool token embeddings using attention mask.
        """
        input_mask_expanded = attention_mask.unsqueeze(-1).expand(
            token_embeddings.size()
        )

        sum_embeddings = torch.sum(
            token_embeddings * input_mask_expanded, dim=1
        )
        sum_mask = torch.clamp(
            input_mask_expanded.sum(dim=1), min=1e-9
        )

        return sum_embeddings / sum_mask


# ============================================================
# Caching Utilities
# ============================================================

def text_hash(text: str) -> str:
    """
    Generate a stable hash for caching embeddings.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embed_with_cache(
    texts: List[str],
    embedder: TextEmbeddingEngine,
    cache: Optional[Dict[str, np.ndarray]] = None,
) -> np.ndarray:
    """
    Embed texts with optional in-memory caching.

    Args:
        texts: List of raw text inputs
        embedder: TextEmbeddingEngine
        cache: Optional dict mapping text_hash -> embedding

    Returns:
        np.ndarray of embeddings
    """
    cache = cache or {}
    results: List[np.ndarray] = []

    missing_texts = []
    missing_indices = []

    for i, text in enumerate(texts):
        key = text_hash(text)
        if key in cache:
            results.append(cache[key])
        else:
            results.append(None)
            missing_texts.append(text)
            missing_indices.append(i)

    if missing_texts:
        new_embeddings = embedder.embed_texts(missing_texts)

        for idx, emb in zip(missing_indices, new_embeddings):
            key = text_hash(texts[idx])
            cache[key] = emb
            results[idx] = emb

    return np.vstack(results)
