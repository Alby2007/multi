from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from memory_v2.embedder import embed
from memory_v2.decay import get_effective_strength
from memory_v2.entry import MemoryType

if TYPE_CHECKING:
    from memory_v2.entry import MemoryEntryV2


def retrieve(
    agent,
    query: str,
    current_tick: int,
    top_k: int = 15,
    memory_types: list = None,
    min_confidence: float = 0.0,
    max_candidates: int = 500,
) -> list:
    """
    Returns top_k MemoryEntryV2 objects ranked by:
        effective_strength * 0.4 + relevance * confidence * 0.6
    Updates access_count and last_accessed_tick on returned memories.
    """
    stream = agent.memory_stream

    if len(stream) > max_candidates:
        stream = stream[-max_candidates:]

    if memory_types:
        stream = [m for m in stream if m.memory_type in memory_types]
    if min_confidence > 0.0:
        stream = [m for m in stream if m.confidence >= min_confidence]

    stream = [m for m in stream if not m.is_source]

    if not stream:
        return []

    query_embedding = embed(query)
    scored = []

    for mem in stream:
        strength  = get_effective_strength(mem, current_tick)
        relevance = float(np.dot(query_embedding, mem.embedding))
        combined  = (strength * 0.4) + (relevance * mem.confidence * 0.6)
        scored.append((combined, mem))

    scored.sort(key=lambda x: x[0], reverse=True)
    results = [mem for _, mem in scored[:top_k]]

    for mem in results:
        mem.access_count += 1
        mem.last_accessed_tick = current_tick

    return results


def retrieve_with_scores(
    agent,
    query: str,
    current_tick: int,
    top_k: int = 15,
) -> list[tuple[float, "MemoryEntryV2"]]:
    """Debug variant — returns (score, memory) tuples."""
    stream = [m for m in agent.memory_stream[-500:] if not m.is_source]

    if not stream:
        return []

    query_embedding = embed(query)
    scored = []

    for mem in stream:
        strength  = get_effective_strength(mem, current_tick)
        relevance = float(np.dot(query_embedding, mem.embedding))
        combined  = (strength * 0.4) + (relevance * mem.confidence * 0.6)
        scored.append((combined, mem))

    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]


def retrieve_by_type(
    agent,
    query: str,
    current_tick: int,
    memory_type: MemoryType,
    top_k: int = 10,
) -> list:
    """Convenience wrapper for type-filtered retrieval."""
    return retrieve(agent, query, current_tick, top_k=top_k, memory_types=[memory_type])
