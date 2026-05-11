"""
Reflection engine.
When an agent's importance accumulator crosses the threshold, this module
generates higher-order insights from recent memories and writes them back
to the memory stream at importance=8.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List

from llm.client import complete
from memory.retrieval import retrieve_with_conflict_check
from memory_v2.entry import MemoryType

if TYPE_CHECKING:
    from agents.agent import Agent
    from world.clock import SimClock


QUESTION_SYSTEM = (
    "You identify the most important questions raised by a person's recent experiences. "
    "Output ONLY the questions, one per line, no numbering, no explanation. Respond in English only."
)

INSIGHT_SYSTEM = (
    "You draw concise conclusions from evidence about a person. "
    "Output EXACTLY one sentence. No preamble, no explanation. Respond in English only."
)

REFLECT_CONFLICT_SYSTEM = """You are synthesising a person's memories.
Some memories contain contradictory information about the same topic.
Explicitly identify any contradictions you find.
Output insights that acknowledge uncertainty where evidence conflicts.
Use phrases like 'it is unclear whether', 'conflicting information suggests'.
Output EXACTLY one sentence. Respond in English only."""


def reflect(agent: "Agent", clock: "SimClock") -> List[str]:
    """
    Run a reflection cycle for *agent*:
      1. Take the 100 most recent memories.
      2. Ask LLM: what are the 3 most important questions about this agent's situation?
      3. For each question, retrieve the top 15 relevant memories and synthesise one insight.
      4. Store each insight as importance=8 memory.

    Returns the list of insight strings.
    """
    print(f"[REFLECT] {agent.name}: triggering reflection...")

    # 1. Gather recent context (by recency, no scoring)
    recent = sorted(agent.memory_stream, key=lambda m: m.tick, reverse=True)[:100]
    memory_text = "\n".join(f"- {m.content}" for m in recent)

    if not memory_text.strip():
        return []

    # 2. Generate questions
    question_prompt = (
        f"{agent.name}'s recent experiences:\n"
        f"{memory_text}\n\n"
        f"What are the 3 most important questions we can answer about "
        f"{agent.name}'s current situation based on these observations? "
        f"One question per line."
    )
    questions_raw = complete(QUESTION_SYSTEM, question_prompt, max_tokens=200, temperature=0.6,
                             model="llama-3.3-70b-versatile")
    questions = [q.strip("•-– ").strip() for q in questions_raw.splitlines() if q.strip()][:3]

    if not questions:
        print(f"[REFLECT] {agent.name}: no questions generated, skipping.")
        return []

    # 3. Per-question: retrieve evidence → synthesise insight
    insights: List[str] = []
    current_tick = clock.tick_count

    for question in questions:
        relevant, conflicts = retrieve_with_conflict_check(agent, question, current_tick, top_k=15)
        evidence = "\n".join(f"- {m.content}" for m in relevant)

        if conflicts:
            print(f"[CONFLICT DETECTED] {agent.name}: {len(conflicts)} conflict(s) on question: {question!r}")
            for mem_a, mem_b, sim in conflicts:
                print(f"  sim={sim:.3f} | A: {mem_a.content[:80]}")
                print(f"           | B: {mem_b.content[:80]}")
            system_prompt = REFLECT_CONFLICT_SYSTEM
        else:
            system_prompt = INSIGHT_SYSTEM

        insight_prompt = (
            f"Question: {question}\n\n"
            f"Evidence from {agent.name}'s memories:\n"
            f"{evidence}\n\n"
            f"In one sentence, what can we conclude about {agent.name} "
            f"based on this evidence?"
        )
        insight = complete(system_prompt, insight_prompt, max_tokens=120, temperature=0.5,
                          model="llama-3.3-70b-versatile")
        insight = insight.strip().strip('"')

        if insight:
            insights.append(insight)
            agent.add_observation(
                f"[{clock.time_str()}] Reflection: {insight}",
                importance=8,
                memory_type=MemoryType.BELIEF,
                confidence=0.7,
                timestamp=clock.iso_str(),
            )
            print(f"[REFLECT] {agent.name}: {insight}")
            from simulation.state import log_reflection
            log_reflection(agent.name, insight, clock.time_str())

    return insights
