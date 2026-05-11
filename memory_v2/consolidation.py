from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from memory_v2.entry import MemoryType

if TYPE_CHECKING:
    pass

CONSOLIDATION_INTERVAL = 120
MIN_CLUSTER_SIZE       = 3
SIMILARITY_THRESHOLD   = 0.65


def should_consolidate(agent, current_tick: int) -> bool:
    last = getattr(agent, "_last_consolidation_tick", -CONSOLIDATION_INTERVAL)
    return (current_tick - last) >= CONSOLIDATION_INTERVAL


def consolidate(agent, current_tick: int) -> list[dict]:
    """
    Returns list of new memory dicts to be added via add_observation().
    Marks consolidated source memories as is_source=True.
    """
    from llm.client import complete

    candidates = [
        m for m in agent.memory_stream
        if m.memory_type == MemoryType.EPISODIC
        and (current_tick - m.tick) > 60
        and not m.is_source
        and not m.is_consolidated
    ]

    if len(candidates) < MIN_CLUSTER_SIZE:
        agent._last_consolidation_tick = current_tick
        return []

    clusters = _cluster(candidates)
    new_memories = []

    for cluster in clusters:
        if len(cluster) < MIN_CLUSTER_SIZE:
            continue

        texts = "\n".join(f"- {m.content}" for m in cluster)
        summary = complete(
            "Summarise these related observations into one concise general fact. "
            "One sentence only. No hedging. Respond in English only.",
            f"Observations:\n{texts}",
            max_tokens=80,
            model="llama-3.1-8b-instant",
        )

        for m in cluster:
            m.is_source = True

        avg_confidence = sum(m.confidence for m in cluster) / len(cluster)
        new_memories.append({
            "content":           f"[Consolidated] {summary.strip()}",
            "memory_type":       MemoryType.SEMANTIC,
            "importance":        6,
            "confidence":        min(0.9, avg_confidence + 0.1),
            "consolidated_from": [m.tick for m in cluster],
            "is_consolidated":   True,
        })

    agent._last_consolidation_tick = current_tick
    return new_memories


def _cluster(memories: list) -> list[list]:
    """Greedy cosine similarity clustering."""
    clusters = []
    assigned: set[int] = set()

    for i, mem in enumerate(memories):
        if i in assigned:
            continue
        cluster = [mem]
        assigned.add(i)

        for j, other in enumerate(memories):
            if j <= i or j in assigned:
                continue
            sim = float(np.dot(mem.embedding, other.embedding))
            if sim >= SIMILARITY_THRESHOLD:
                cluster.append(other)
                assigned.add(j)

        clusters.append(cluster)

    return clusters
