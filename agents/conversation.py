"""
Conversation engine — Phase 4.

When two agents are co-located and the conversation gate passes, this module:
  1. Retrieves what each agent knows about the other.
  2. Generates a 4-6 turn dialogue via LLM.
  3. Summarises the exchange from each agent's perspective.
  4. Stores both summaries as importance=8 memories.
  5. Records the pair+tick in a cooldown registry to prevent repeat calls.
"""
from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING, List, Dict

from llm.client import complete
from memory_v2.retrieval import retrieve
from memory_v2.entry import MemoryType

if TYPE_CHECKING:
    from agents.agent import Agent
    from world.clock import SimClock
    from world.map import WorldMap


# ---------------------------------------------------------------------------
# Cooldown registry  (module-level so it persists across ticks)
# ---------------------------------------------------------------------------

CONVERSATION_COOLDOWN_TICKS: int = 60  # 1 sim-hour at 1-minute ticks

# ---------------------------------------------------------------------------
# Dialogue file logger
# ---------------------------------------------------------------------------

_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "logs")


def log_dialogue_to_file(
    agent_a: "Agent",
    agent_b: "Agent",
    dialogue: List[Dict[str, str]],
    clock: "SimClock",
) -> None:
    os.makedirs(_LOG_DIR, exist_ok=True)
    day = clock.day_name
    log_file = os.path.join(_LOG_DIR, f"conversations_{day}.jsonl")
    entry = {
        "tick":     clock.tick_count,
        "time":     clock.time_str(),
        "agents":   [agent_a.name, agent_b.name],
        "location": f"{agent_a.current_area}/{agent_a.current_subarea}",
        "dialogue": dialogue,
    }
    with open(log_file, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry) + "\n")

# frozenset({name_a, name_b}) -> tick of last conversation
_last_conversation: Dict[frozenset, int] = {}


# ---------------------------------------------------------------------------
# Gate
# ---------------------------------------------------------------------------

def should_converse(agent_a: "Agent", agent_b: "Agent", clock: "SimClock") -> bool:
    """
    Return True if this pair should have a conversation this tick.
    Checks: cooldown, neither agent is sleeping, both have a valid action.
    """
    pair = frozenset([agent_a.name, agent_b.name])
    last = _last_conversation.get(pair, -(CONVERSATION_COOLDOWN_TICKS + 1))
    if clock.tick_count - last < CONVERSATION_COOLDOWN_TICKS:
        return False
    if "sleep" in agent_a.current_action.lower() or "sleep" in agent_b.current_action.lower():
        return False
    if "bed" in agent_a.current_action.lower() or "bed" in agent_b.current_action.lower():
        return False
    return True


def mark_conversed(agent_a: "Agent", agent_b: "Agent", clock: "SimClock") -> None:
    pair = frozenset([agent_a.name, agent_b.name])
    _last_conversation[pair] = clock.tick_count


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------

DIALOGUE_SYSTEM = """You are simulating a realistic conversation between two people.
Output ONLY a valid JSON array of dialogue turns. No explanation, no markdown, no code fences.
Each turn: {"speaker": "Name", "text": "what they say"}
Generate 4-6 turns. Keep it natural and grounded in their relationship.

CRITICAL RULES:
- Agents can ONLY reference information that appears in their provided memories.
- If an agent has no memory of a topic, they must respond with genuine ignorance.
- Never fabricate prior knowledge, prior conversations, or social context not in the memories.
- "I haven't heard anything about that" is a valid and correct response.
- Do not confabulate social plausibility. Ground every claim in the memory context provided.

CRITICAL: Never invent specific facts, people, businesses, or events that are not explicitly
present in the agent memories provided. Vague references are permitted. Specific invented
entities are not.
Respond in English only."""

SUMMARY_SYSTEM = (
    "Summarise a conversation in one sentence from a specific person's perspective. "
    "Focus on what was learned or what matters to that person. "
    "Output only the summary sentence. Respond in English only."
)


# ---------------------------------------------------------------------------
# Dialogue generator
# ---------------------------------------------------------------------------

def generate_conversation(
    agent_a: "Agent",
    agent_b: "Agent",
    clock: "SimClock",
    world: "WorldMap",
) -> List[Dict[str, str]]:
    """
    Generate a 4-6 turn dialogue between agent_a and agent_b.
    Each agent's relevant memories about the other are included as context.
    Returns a list of {speaker, text} dicts, or [] on parse failure.
    """
    current_tick = clock.tick_count

    memories_a = retrieve(agent_a, agent_b.name, current_tick, top_k=8)
    memories_b = retrieve(agent_b, agent_a.name, current_tick, top_k=8)

    context_a = "\n".join(f"- {m.content}" for m in memories_a) or "No prior memories."
    context_b = "\n".join(f"- {m.content}" for m in memories_b) or "No prior memories."

    location = f"{agent_a.current_area}/{agent_a.current_subarea}"

    prompt = (
        f"Location: {location}\n"
        f"Time: {clock.time_str()}\n\n"
        f"{agent_a.name} (age {agent_a.age}, {agent_a.occupation}):\n"
        f"Personality: {agent_a.personality}\n"
        f"What they know about {agent_b.name}:\n{context_a}\n\n"
        f"{agent_b.name} (age {agent_b.age}, {agent_b.occupation}):\n"
        f"Personality: {agent_b.personality}\n"
        f"What they know about {agent_a.name}:\n{context_b}\n\n"
        f"Current actions:\n"
        f"- {agent_a.name} is {agent_a.current_action}\n"
        f"- {agent_b.name} is {agent_b.current_action}\n\n"
        f"Generate a natural conversation between them given the above context."
    )

    raw = complete(DIALOGUE_SYSTEM, prompt, max_tokens=600, temperature=0.8,
                  model=os.environ.get("GROQ_MODEL", "llama-3.3-70b-versatile"))
    return _parse_dialogue(raw)


def _parse_dialogue(raw: str) -> List[Dict[str, str]]:
    """Extract a JSON array of {speaker, text} dicts from raw LLM output."""
    required = {"speaker", "text"}
    raw = raw.strip()

    # Strip markdown fences
    raw = re.sub(r"^```[a-z]*\n?", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\n?```$", "", raw)
    raw = raw.strip()

    # Attempt 1: full JSON array
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list):
                valid = [d for d in data if isinstance(d, dict) and required.issubset(d.keys())]
                if valid:
                    return valid
        except (json.JSONDecodeError, ValueError):
            pass

    # Attempt 2: newline-delimited JSON objects
    items = []
    for line in raw.splitlines():
        line = line.strip().rstrip(",")
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
            if isinstance(obj, dict) and required.issubset(obj.keys()):
                items.append(obj)
        except (json.JSONDecodeError, ValueError):
            continue
    if items:
        return items

    return []


# ---------------------------------------------------------------------------
# Store summaries
# ---------------------------------------------------------------------------

def store_conversation(
    agent_a: "Agent",
    agent_b: "Agent",
    dialogue: List[Dict[str, str]],
    clock: "SimClock",
) -> None:
    """
    Summarise the dialogue from each agent's perspective and store as i=8 memories.
    Also pretty-prints the exchange to stdout.
    """
    if not dialogue:
        return

    exchange_text = "\n".join(
        f'{t["speaker"]}: {t["text"]}'
        for t in dialogue
        if "speaker" in t and "text" in t
    )

    # Print the live exchange
    print(f"\n[CONVO] {clock.time_str()} — {agent_a.name} & {agent_b.name}"
          f" @ {agent_a.current_area}/{agent_a.current_subarea}")
    for turn in dialogue:
        if "speaker" in turn and "text" in turn:
            print(f"  {turn['speaker']}: {turn['text']}")
    print()

    # Push to dashboard shared state
    from simulation.state import log_conversation
    log_conversation(
        agents=[agent_a.name, agent_b.name],
        dialogue=dialogue,
        time_str=clock.time_str(),
    )

    # Summarise from each side and store
    for agent, other in [(agent_a, agent_b), (agent_b, agent_a)]:
        summary_prompt = (
            f"{agent.name}'s personality: {agent.personality}\n\n"
            f"Conversation that just happened:\n{exchange_text}\n\n"
            f"Summarise this conversation from {agent.name}'s perspective in one sentence. "
            f"What did {agent.name} learn or what matters to them from this exchange?"
        )
        summary = complete(SUMMARY_SYSTEM, summary_prompt, max_tokens=120, temperature=0.5)
        summary = summary.strip().strip('"')

        if summary:
            agent.add_observation(
                f"[{clock.time_str()}] Conversation with {other.name}: {summary}",
                importance=8,
                memory_type=MemoryType.BELIEF,
                confidence=0.65,
                timestamp=clock.iso_str(),
            )

    log_dialogue_to_file(agent_a, agent_b, dialogue, clock)
