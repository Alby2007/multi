"""
Daily plan generation for agents.
Called once per agent at the start of each simulated day.
Returns a sorted list of {time, action, area, subarea} dicts.
"""
from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, List, Dict

from llm.client import complete
from memory_v2.retrieval import retrieve
from memory_v2.entry import MemoryType

if TYPE_CHECKING:
    from agents.agent import Agent
    from world.map import WorldMap
    from world.clock import SimClock


PLAN_SYSTEM = (
    "You are simulating a person's daily schedule. "
    "Output ONLY a valid JSON array with no markdown, no explanation, no code fences. "
    'Each element must be: {"time": "HH:MM", "action": "short description", '
    '"area": "location_key", "subarea": "subarea_key"} '
    "Use 24-hour time. Generate 8-12 items covering a full waking day from ~07:00 to 22:00. "
    "IMPORTANT: Schedule the agent around their OWN occupation and home. "
    "Do NOT schedule them at a relationship's workplace unless their occupation explicitly requires it. "
    'Example of correct format: [{"time": "07:00", "action": "wake up", '
    '"area": "the_lin_house", "subarea": "bedroom"}, ...]'
)


def generate_daily_plan(
    agent: "Agent",
    world: "WorldMap",
    clock: "SimClock",
) -> List[Dict[str, str]]:
    """
    Ask the LLM to produce a daily schedule for *agent*.
    Falls back to _default_plan() on any parse failure.
    """
    current_tick = clock.tick_count

    recent_mems = retrieve(agent, "today plans schedule morning routine", current_tick, top_k=10)
    memory_text = "\n".join(f"- {m.content}" for m in recent_mems) or "No memories yet."

    locations = world.get_all_locations_str()

    prompt = (
        f"Name: {agent.name}\n"
        f"Age: {agent.age}\n"
        f"Occupation: {agent.occupation}\n"
        f"Personality: {agent.personality}\n\n"
        f"Relationships:\n"
        + "\n".join(f"- {name}: {desc}" for name, desc in agent.relationships.items())
        + f"\n\nRecent memories:\n{memory_text}\n\n"
        f"Available locations (use these exact keys):\n{locations}\n\n"
        f"Today is {clock.time_str()}. Generate this person's daily schedule as a JSON array."
    )

    raw = complete(PLAN_SYSTEM, prompt, max_tokens=700, temperature=0.8,
                   model="llama-3.1-8b-instant")
    plan = _parse_plan(raw)

    if plan is None:
        print(f"[PLAN] {agent.name}: LLM parse failed, using default plan.")
        plan = _default_plan(agent)
    else:
        # Validate all locations exist; drop steps with unknown locations
        valid = []
        for step in plan:
            area = step.get("area") or ""
            subarea = step.get("subarea") or ""
            if not area or not subarea:
                print(f"[PLAN] {agent.name}: dropping step with missing location — {step.get('action', '?')!r}")
                continue
            if world.location_exists(area, subarea):
                valid.append(step)
            else:
                print(
                    f"[PLAN] {agent.name}: dropping unknown location "
                    f"{area!r}/{subarea!r} for {step.get('action', '?')!r}"
                )
        plan = valid if valid else _default_plan(agent)

    # Sort by time so execution order is deterministic
    plan.sort(key=lambda s: s.get("time", "00:00"))

    # Log the plan summary as a high-importance memory
    summary = ", ".join(f"{s['time']} {s['action']}" for s in plan[:4])
    agent.add_observation(
        f"[{clock.time_str()}] Today's plan: {summary}...",
        importance=7,
        memory_type=MemoryType.PROCEDURAL,
        skip_jury=True,
        timestamp=clock.iso_str(),
    )

    print(f"[PLAN] {agent.name}: {len(plan)} steps — {summary}...")
    return plan


def _parse_plan(raw: str) -> List[Dict] | None:
    """Extract a JSON array from raw LLM output. Returns None on failure."""
    required = {"time", "action", "area", "subarea"}

    # Strip markdown fences
    raw = raw.strip()
    raw = re.sub(r"^```[a-z]*\n?", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\n?```$", "", raw)
    raw = raw.strip()

    # Attempt 1: extract a [...] array block
    match = re.search(r"\[.*\]", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, list) and all(isinstance(d, dict) for d in data):
                if all(required.issubset(d.keys()) for d in data):
                    return data
        except (json.JSONDecodeError, ValueError):
            pass

    # Attempt 2: model returned a single {...} object — wrap it
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict) and required.issubset(data.keys()):
                return [data]
        except (json.JSONDecodeError, ValueError):
            pass

    # Attempt 3: newline-delimited JSON objects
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

    return None


def _default_plan(agent: "Agent") -> List[Dict[str, str]]:
    """
    Minimal fallback plan — keeps agent at home.
    Used when LLM output can't be parsed.
    """
    home_area = agent.current_area
    home_subarea = agent.current_subarea

    kitchen_subarea = "kitchen"

    return [
        {"time": "07:00", "action": "wake up and get ready",
         "area": home_area, "subarea": home_subarea},
        {"time": "08:00", "action": "have breakfast",
         "area": home_area, "subarea": kitchen_subarea},
        {"time": "12:00", "action": "have lunch",
         "area": home_area, "subarea": kitchen_subarea},
        {"time": "18:00", "action": "relax at home",
         "area": home_area, "subarea": home_subarea},
        {"time": "22:00", "action": "go to sleep",
         "area": home_area, "subarea": home_subarea},
    ]
