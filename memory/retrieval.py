from __future__ import annotations
from typing import TYPE_CHECKING, List

import numpy as np

from memory.embedder import embed
from memory.scoring import recency_score, importance_score, relevance_score

if TYPE_CHECKING:
    from agents.agent import Agent, MemoryEntry

CONFLICT_SIM_THRESHOLD = 0.3  # cosine similarity below this = potential contradiction


def _normalise(values: list) -> list:
    """Min-max normalise a list of floats to [0, 1]. Returns original if all equal."""
    lo, hi = min(values), max(values)
    if hi == lo:
        return [1.0] * len(values)
    return [(v - lo) / (hi - lo) for v in values]


def retrieve(
    agent: "Agent",
    query: str,
    current_tick: int,
    top_k: int = 15,
    alpha: float = 1.0,
    beta: float = 0.7,
    gamma: float = 1.3,
    decay: float = 0.995,
    max_candidates: int = 500,
) -> List["MemoryEntry"]:
    """
    Return the top_k memories from *agent*'s stream most relevant to *query*.

    Combined score = alpha*recency_norm + beta*importance_norm + gamma*relevance_norm

    Each component is min-max normalised across the stream before combining so
    no single dimension dominates. Paper defaults: alpha=beta=gamma=1.0.
    Memories older than max_candidates are skipped — recency is near-zero anyway.
    """
    if not agent.memory_stream:
        return []

    query_embedding = embed(query)
    mems = agent.memory_stream
    if len(mems) > max_candidates:
        # Always keep high-importance memories; fill remainder with most-recent
        important = [m for m in mems if m.importance >= 6]
        recent_low = [m for m in mems if m.importance < 6][-(max_candidates - len(important)):]
        mems = important + recent_low

    rec_raw = [recency_score(m, current_tick, decay=decay) for m in mems]
    imp_raw = [importance_score(m) for m in mems]
    rel_raw = [relevance_score(m, query_embedding) for m in mems]

    rec_n = _normalise(rec_raw)
    imp_n = _normalise(imp_raw)
    rel_n = _normalise(rel_raw)

    scored = []
    for idx, mem in enumerate(mems):
        combined = alpha * rec_n[idx] + beta * imp_n[idx] + gamma * rel_n[idx]
        scored.append((combined, mem))

    scored.sort(key=lambda x: x[0], reverse=True)
    return [mem for _, mem in scored[:top_k]]


def retrieve_with_scores(
    agent: "Agent",
    query: str,
    current_tick: int,
    top_k: int = 15,
    alpha: float = 1.0,
    beta: float = 0.7,
    gamma: float = 1.3,
    decay: float = 0.995,
) -> List[tuple[float, float, float, float, "MemoryEntry"]]:
    """
    Same as retrieve() but returns full score breakdown for debugging:
    [(combined, recency_norm, importance_norm, relevance_norm, memory), ...]
    """
    if not agent.memory_stream:
        return []

    query_embedding = embed(query)
    mems = agent.memory_stream

    rec_raw = [recency_score(m, current_tick, decay=decay) for m in mems]
    imp_raw = [importance_score(m) for m in mems]
    rel_raw = [relevance_score(m, query_embedding) for m in mems]

    rec_n = _normalise(rec_raw)
    imp_n = _normalise(imp_raw)
    rel_n = _normalise(rel_raw)

    rows = []
    for idx, mem in enumerate(mems):
        combined = alpha * rec_n[idx] + beta * imp_n[idx] + gamma * rel_n[idx]
        rows.append((combined, rec_n[idx], imp_n[idx], rel_n[idx], mem))

    rows.sort(key=lambda x: x[0], reverse=True)
    return rows[:top_k]


def retrieve_with_conflict_check(
    agent: "Agent",
    query: str,
    current_tick: int,
    top_k: int = 15,
) -> "tuple[list, list[tuple]]":
    """
    Retrieve top_k memories for *query*, then scan pairwise for semantic conflicts.

    Two memories conflict when their cosine similarity is below CONFLICT_SIM_THRESHOLD
    (low similarity = different/opposing content on the same retrieved topic).

    Side-effect: sets mem.conflict_with on both members of each conflicting pair
    (stores the index of the other memory in agent.memory_stream).

    Returns:
        (results, conflicts)
        results  — list of memory entries
        conflicts — list of (mem_a, mem_b, cosine_sim) tuples
    """
    from memory_v2.retrieval import retrieve as _v2_retrieve
    results = _v2_retrieve(agent, query, current_tick, top_k=top_k)

    stream = agent.memory_stream
    index_map = {id(m): i for i, m in enumerate(stream)}

    conflicts = []
    for i, mem_a in enumerate(results):
        if mem_a.embedding is None or mem_a.importance < 5:
            continue
        for mem_b in results[i + 1:]:
            if mem_b.embedding is None or mem_b.importance < 5:
                continue
            sim = float(np.dot(mem_a.embedding, mem_b.embedding))
            if sim < CONFLICT_SIM_THRESHOLD:
                conflicts.append((mem_a, mem_b, sim))
                idx_a = index_map.get(id(mem_a))
                idx_b = index_map.get(id(mem_b))
                if idx_a is not None and idx_b not in mem_a.conflict_with:
                    mem_a.conflict_with.append(idx_b)
                if idx_b is not None and idx_a not in mem_b.conflict_with:
                    mem_b.conflict_with.append(idx_a)

    return results, conflicts
