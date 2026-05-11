from __future__ import annotations
from typing import TYPE_CHECKING, List

from memory_v2.entry import MemoryType

if TYPE_CHECKING:
    from agents.agent import Agent
    from world.map import WorldMap
    from world.clock import SimClock


def perceive(
    agent: "Agent",
    world: "WorldMap",
    all_agents: List["Agent"],
    clock: "SimClock",
) -> tuple[List[str], bool]:
    """
    Build a set of observations for *agent* based on:
      1. Objects present at the agent's current location and their states.
      2. Other agents co-located with this agent and what they are doing.
      3. (Phase 4) Conversation gate — triggers dialogue when two agents meet.

    Returns:
        (observations, needs_reflection) — needs_reflection is True when any
        add_observation() call crosses the importance accumulator threshold.
    """
    from agents.conversation import (
        should_converse, generate_conversation,
        store_conversation, mark_conversed,
    )

    observations: List[str] = []
    needs_reflection = False
    ts = clock.iso_str()
    time_label = clock.time_str()

    area = agent.current_area
    subarea = agent.current_subarea

    # ------------------------------------------------------------------
    # 1. Environmental objects (deduplicated)
    # ------------------------------------------------------------------
    current_tick = clock.tick_count
    objects = world.get_location_objects(area, subarea)
    for obj, state in objects.items():
        last = agent.last_object_observation.get(obj)
        if (
            last is None
            or last["state"] != state
            or (current_tick - last["tick"]) > 60
        ):
            obs = f"{obj} is {state}"
            observations.append(obs)
            triggered = agent.add_observation(
                f"[{time_label}] {obs}",
                importance=2,
                memory_type=MemoryType.EPISODIC,
                skip_jury=True,
                timestamp=ts,
            )
            needs_reflection = needs_reflection or triggered
            agent.last_object_observation[obj] = {
                "tick": current_tick,
                "state": state,
            }

    # ------------------------------------------------------------------
    # 2. Other agents at the same location + conversation gate
    # ------------------------------------------------------------------
    for other in all_agents:
        if other.name == agent.name:
            continue
        if other.current_area == area and other.current_subarea == subarea:
            obs = f"{other.name} is here, currently {other.current_action}"
            observations.append(obs)
            triggered = agent.add_observation(
                f"[{time_label}] {obs}",
                importance=4,
                memory_type=MemoryType.EPISODIC,
                skip_jury=True,
                timestamp=ts,
            )
            needs_reflection = needs_reflection or triggered

            # Alphabetical guard — only the lexicographically first agent
            # triggers the conversation so it's generated exactly once per pair per tick.
            if agent.name < other.name:
                if should_converse(agent, other, clock):
                    dialogue = generate_conversation(agent, other, clock, world)
                    if dialogue:
                        store_conversation(agent, other, dialogue, clock)
                        mark_conversed(agent, other, clock)

    return observations, needs_reflection
