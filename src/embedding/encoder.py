"""Sentence-Transformers encoder wrapper with batching and simple caching."""
from __future__ import annotations

from typing import List, Iterable
import numpy as np

from functools import lru_cache


def _to_numpy(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.float32)
    return arr


class Encoder:
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: str = "cpu"):
        # lazy load to keep imports fast in tests
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.device = device
        self.model = SentenceTransformer(model_name, device=device)

    def encode(self, texts: Iterable[str], batch_size: int = 32, normalize: bool = True) -> np.ndarray:
        """Encode list of texts to float32 embeddings.

        Returns array shape (n, dim)
        """
        texts = list(texts)
        embs = self.model.encode(texts, batch_size=batch_size, show_progress_bar=False, convert_to_numpy=True)
        embs = _to_numpy(embs)
        if normalize:
            norms = np.linalg.norm(embs, axis=1, keepdims=True)
            norms[norms == 0] = 1.0
            embs = embs / norms
        return embs


_global_encoder_cache = {}


def get_encoder(name: str = "all-MiniLM-L6-v2", device: str = "cpu") -> Encoder:
    key = f"{name}:{device}"
    if key not in _global_encoder_cache:
        _global_encoder_cache[key] = Encoder(model_name=name, device=device)
    return _global_encoder_cache[key]
