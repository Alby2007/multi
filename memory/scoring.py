from __future__ import annotations
import math
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from agents.agent import MemoryEntry


def recency_score(memory_entry: "MemoryEntry", current_tick: int, decay: float = 0.995) -> float:
    """
    Exponential decay based on ticks elapsed since the memory was created.
    decay=0.995 → memory from 1000 ticks ago (~16 sim hours) scores ~0.007.
    Returns a value in (0, 1].
    """
    ticks_ago = max(0, current_tick - memory_entry.tick)
    return math.pow(decay, ticks_ago)


def importance_score(memory_entry: "MemoryEntry") -> float:
    """
    Normalise the 1-10 importance field to [0.1, 1.0].
    """
    return memory_entry.importance / 10.0


def relevance_score(memory_entry: "MemoryEntry", query_embedding: np.ndarray) -> float:
    """
    Cosine similarity between the query and the cached memory embedding.
    Both vectors are assumed to be L2-normalised (sentence-transformers
    produces unit vectors when normalize_embeddings=True), so dot product
    equals cosine similarity directly.
    Returns a value in [-1, 1]; in practice [0, 1] for meaningful text.
    """
    if memory_entry.embedding is None:
        return 0.0
    return float(np.dot(query_embedding, memory_entry.embedding))
