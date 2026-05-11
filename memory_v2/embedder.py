"""
Singleton embedding model — shared with memory_v2.
Identical to memory/embedder.py; kept separate so memory_v2 is self-contained.
"""
from __future__ import annotations

import numpy as np
from sentence_transformers import SentenceTransformer

_model: SentenceTransformer | None = None
MODEL_NAME = "all-MiniLM-L6-v2"


def _get_model() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed(text: str) -> np.ndarray:
    """Return an L2-normalised embedding vector for *text*."""
    model = _get_model()
    return model.encode(text, normalize_embeddings=True)


def embed_batch(texts: list[str]) -> list[np.ndarray]:
    """Embed multiple strings in one forward pass."""
    model = _get_model()
    vectors = model.encode(
        texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False
    )
    return list(vectors)
