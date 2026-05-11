from __future__ import annotations

import json
from enum import Enum
from typing import TYPE_CHECKING

import numpy as np

from memory_v2.embedder import embed
from memory_v2.entry import MemoryType

if TYPE_CHECKING:
    from memory_v2.entry import MemoryEntryV2


class JuryVerdict(Enum):
    ACCEPT     = "accept"
    QUARANTINE = "quarantine"
    REJECT     = "reject"


# ---------------------------------------------------------------------------
# Judge 1 — Novelty (embedding-based, no LLM)
# ---------------------------------------------------------------------------

def judge_novelty(content: str, agent) -> float:
    """
    Returns 0.0-1.0. High = novel. Low = repeat.
    Compares embedding against 50 most recent memories.
    """
    if not agent.memory_stream:
        return 1.0

    new_emb = embed(content)
    recent = [m for m in agent.memory_stream[-50:] if m.embedding is not None]

    if not recent:
        return 1.0

    similarities = [float(np.dot(new_emb, m.embedding)) for m in recent]
    max_sim = max(similarities)
    return 1.0 - max_sim


# ---------------------------------------------------------------------------
# Judge 2 — Relevance (LLM call, fast model)
# ---------------------------------------------------------------------------

def judge_relevance(content: str, agent, clock) -> float:
    """Returns 0.0-1.0 relevance score via fast LLM."""
    from llm.client import complete

    recent_texts = "\n".join(f"- {m.content}" for m in agent.memory_stream[-10:])

    prompt = (
        f"Agent: {agent.name}, {agent.occupation}\n"
        f"Personality: {agent.personality[:100]}\n"
        f"Recent memories:\n{recent_texts}\n\n"
        f'New observation: "{content}"\n\n'
        "Score 0.0-1.0: how relevant is this to this agent's life?\n"
        "Output only a float. Nothing else."
    )

    try:
        result = complete(
            "Output only a float between 0.0 and 1.0. Nothing else.",
            prompt,
            max_tokens=8,
            model="llama-3.1-8b-instant",
        )
        return min(1.0, max(0.0, float(result.strip())))
    except (ValueError, Exception):
        return 0.5


# ---------------------------------------------------------------------------
# Judge 3 — Accuracy (LLM call, beliefs only)
# ---------------------------------------------------------------------------

def judge_accuracy(content: str, agent) -> float:
    """
    Returns 0.0-1.0. Checks whether content contradicts
    existing high-confidence beliefs (confidence > 0.7).
    Only called for BELIEF and SEMANTIC memory types.
    """
    from llm.client import complete

    high_conf_beliefs = [
        m for m in agent.memory_stream
        if m.memory_type in (MemoryType.BELIEF, MemoryType.SEMANTIC)
        and m.confidence > 0.7
        and not m.is_source
    ]

    if not high_conf_beliefs:
        return 1.0

    new_emb = embed(content)
    related = [
        m for m in high_conf_beliefs
        if float(np.dot(new_emb, m.embedding)) > 0.4
    ]

    if not related:
        return 1.0

    belief_text = "\n".join(
        f'- "{m.content}" (confidence={m.confidence:.2f})'
        for m in related[:3]
    )

    prompt = (
        f"Established beliefs:\n{belief_text}\n\n"
        f'New claim: "{content}"\n\n'
        "Does the new claim contradict any established belief?\n"
        'Output JSON only: {"contradicts": true_or_false, "severity": 0.0_to_1.0}'
    )

    try:
        raw = complete(
            "Output JSON only. No explanation.",
            prompt,
            max_tokens=40,
            model="llama-3.1-8b-instant",
        )
        clean = raw.strip().removeprefix("```json").removesuffix("```").strip()
        data = json.loads(clean)
        if data.get("contradicts", False):
            severity = float(data.get("severity", 0.5))
            return max(0.0, 1.0 - severity)
        return 1.0
    except Exception:
        return 0.8


# ---------------------------------------------------------------------------
# Main jury runner
# ---------------------------------------------------------------------------

def run_jury(
    content: str,
    memory_type: MemoryType,
    agent,
    clock,
) -> tuple[JuryVerdict, dict]:
    """
    Routes to light or full jury based on memory type.
    Returns (verdict, scores_dict).
    """
    if memory_type in (MemoryType.EPISODIC, MemoryType.PROCEDURAL):
        novelty = judge_novelty(content, agent)
        scores = {"novelty": novelty}
        if novelty < 0.08:
            return JuryVerdict.REJECT, scores
        return JuryVerdict.ACCEPT, scores

    novelty   = judge_novelty(content, agent)
    relevance = judge_relevance(content, agent, clock)
    accuracy  = judge_accuracy(content, agent)

    scores = {
        "novelty":   novelty,
        "relevance": relevance,
        "accuracy":  accuracy,
    }

    combined = (0.35 * novelty) + (0.30 * relevance) + (0.35 * accuracy)

    if combined >= 0.55:
        return JuryVerdict.ACCEPT, scores
    elif combined >= 0.30:
        return JuryVerdict.QUARANTINE, scores
    else:
        return JuryVerdict.REJECT, scores
