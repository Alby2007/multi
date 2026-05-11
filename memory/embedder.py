"""
Singleton embedding model.
Loads all-MiniLM-L6-v2 once on first import; subsequent calls to embed()
reuse the same model instance with no reload overhead.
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
    """
    Return an L2-normalised embedding vector for *text*.
    The model is loaded on first call and cached for the process lifetime.
    """
    model = _get_model()
    return model.encode(text, normalize_embeddings=True)


def embed_batch(texts: list[str]) -> list[np.ndarray]:
    """
    Embed multiple strings in one forward pass — faster when pre-loading
    a batch of memories (e.g. on world restore from disk in a later phase).
    """
    model = _get_model()
    vectors = model.encode(texts, normalize_embeddings=True, batch_size=64, show_progress_bar=False)
    return list(vectors)
