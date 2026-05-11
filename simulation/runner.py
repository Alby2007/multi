from __future__ import annotations
from typing import TYPE_CHECKING, List

from agents.perception import perceive
from simulation.state import sim_state, state_lock

if TYPE_CHECKING:
    from agents.agent import Agent
    from world.map import WorldMap
    from world.clock import SimClock

# Lazy imports for LLM-dependent modules — avoids loading at import time
# so Phase 1/2 tests still work if Ollama isn't running.
def _get_planner():
    from agents.planner import generate_daily_plan
    return generate_daily_plan

def _get_reflector():
    from agents.reflector import reflect
    return reflect


class SimulationRunner:
    """
    Drives the main simulation loop.

    Each call to tick():
      1. Advances the clock by `tick_minutes`.
      2. Executes pending plan steps for each agent.
      3. Runs perception for every agent (writes observations to memory).
      4. Fires reflection when importance accumulator threshold is crossed.

    Set enable_llm=False to run without Ollama (Phase 1/2 mode).
    """

    def __init__(
        self,
        world: "WorldMap",
        agents: List["Agent"],
        clock: "SimClock",
        tick_minutes: int = 1,
        enable_llm: bool = True,
        on_tick_callback=None,
        on_new_day_callback=None,
    ) -> None:
        self.world = world
        self.agents = agents
        self.clock = clock
        self.tick_minutes = tick_minutes
        self.enable_llm = enable_llm
        self.on_tick_callback = on_tick_callback
        self.on_new_day_callback = on_new_day_callback

        # Inject clock into every agent so add_observation() can stamp tick numbers
        for agent in self.agents:
            agent._clock = clock

        # Register all agent starting positions in the world
        for agent in self.agents:
            self.world.register_agent(agent.name, agent.current_area, agent.current_subarea)

    # ------------------------------------------------------------------
    # Single tick
    # ------------------------------------------------------------------

    def tick(self) -> None:
        new_day = self.clock.tick(minutes=self.tick_minutes)

        if self.on_tick_callback:
            self.on_tick_callback(self.clock.tick_count)

        if new_day:
            self._on_new_day()

        current_time = self.clock.time_str_short()

        for agent in self.agents:
            # Execute plan step if one is due
            if self.enable_llm:
                self._execute_plan_step(agent, current_time)

            # Perceive surroundings → writes to memory stream
            _observations, needs_reflection = perceive(
                agent, self.world, self.agents, self.clock
            )

            # Trigger reflection if importance threshold crossed
            if needs_reflection and self.enable_llm:
                _get_reflector()(agent, self.clock)

        # Update shared dashboard state
        with state_lock:
            sim_state.tick = self.clock.tick_count
            sim_state.time_str = self.clock.time_str()
            for agent in self.agents:
                sim_state.agents[agent.name] = {
                    "location": f"{agent.current_area}/{agent.current_subarea}",
                    "action": agent.current_action,
                    "memory_count": len(agent.memory_stream),
                }

    # ------------------------------------------------------------------
    # Multi-tick run
    # ------------------------------------------------------------------

    def run(self, ticks: int = 60, verbose: bool = True,
             on_tick_callback=None) -> None:
        """Run the simulation for `ticks` timesteps."""
        if on_tick_callback is not None:
            self.on_tick_callback = on_tick_callback
        for _ in range(ticks):
            self.tick()
            if verbose:
                self.print_state()

    # ------------------------------------------------------------------
    # World mutation helper (for interactive / test use)
    # ------------------------------------------------------------------

    def set_object_state(self, area: str, subarea: str, obj: str, state: str) -> bool:
        """
        Mutate a world object state mid-simulation.
        Agents will observe the new state on the next tick.
        Returns True on success.
        """
        return self.world.set_object_state(area, subarea, obj, state)

    def move_agent(self, agent_name: str, area: str, subarea: str) -> None:
        """
        Teleport an agent to a new location mid-simulation.
        Updates both the agent object and the world registry.
        """
        agent = self._get_agent(agent_name)
        if agent is None:
            raise ValueError(f"Unknown agent: {agent_name!r}")
        agent.move_to(area, subarea, clock_str=self.clock.iso_str())
        self.world.register_agent(agent.name, area, subarea)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _on_new_day(self) -> None:
        """Fires when the simulation crosses midnight. Generates daily plans for all agents."""
        print(f"\n[NEW DAY] {self.clock.time_str()} — regenerating plans for all agents")
        for agent in self.agents:
            agent.add_observation(
                f"[{self.clock.time_str()}] A new day begins.",
                importance=3,
                timestamp=self.clock.iso_str(),
            )
        if self.enable_llm:
            generate_daily_plan = _get_planner()
            for agent in self.agents:
                agent.current_plan = generate_daily_plan(agent, self.world, self.clock)
        if self.on_new_day_callback:
            self.on_new_day_callback(self)

    def _execute_plan_step(self, agent: "Agent", current_time: str) -> None:
        """Pop and execute the next plan step if its scheduled time has arrived."""
        if not agent.current_plan:
            return
        next_step = agent.current_plan[0]
        if current_time >= next_step.get("time", "99:99"):
            target_area = next_step["area"]
            target_subarea = next_step["subarea"]
            # Move if location changed
            if agent.current_area != target_area or agent.current_subarea != target_subarea:
                agent.move_to(target_area, target_subarea, clock_str=self.clock.iso_str())
                self.world.register_agent(agent.name, target_area, target_subarea)
            # Update action
            action = next_step["action"]
            agent.current_action = action
            agent.add_observation(
                f"[{self.clock.time_str()}] {agent.name} is now {action}",
                importance=3,
                timestamp=self.clock.iso_str(),
            )
            agent.current_plan.pop(0)

    def _get_agent(self, name: str) -> "Agent | None":
        for a in self.agents:
            if a.name == name:
                return a
        return None

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def print_state(self) -> None:
        print(f"\n=== {self.clock.time_str()} ===")
        for agent in self.agents:
            print(f"  {agent.status_line()}")

    def print_memories(self, agent_name: str, n: int = 10) -> None:
        """Print the N most recent memories for a named agent."""
        agent = self._get_agent(agent_name)
        if agent is None:
            print(f"Agent {agent_name!r} not found.")
            return
        print(f"\n--- Last {n} memories: {agent_name} ---")
        for mem in agent.get_recent_memories(n):
            print(f"  {mem}")

    def inspect_retrieval(self, agent_name: str, query: str, top_k: int = 10) -> None:
        """
        Retrieve and print the top_k memories for *query* with full score breakdown.
        Primary debugging tool for Phase 3+ — shows exactly what an agent
        'remembers' about a given topic and how each score contributes.
        """
        from memory.retrieval import retrieve_with_scores
        agent = self._get_agent(agent_name)
        if agent is None:
            print(f"Agent {agent_name!r} not found.")
            return
        current_tick = self.clock.tick_count
        rows = retrieve_with_scores(agent, query, current_tick, top_k=top_k)
        print(f"\n=== Retrieval: '{query}' for {agent_name} (tick={current_tick}) ===")
        print(f"  {'#':<3} {'score':>6}  {'rec':>5}  {'imp':>5}  {'rel':>5}  content")
        print(f"  {'-'*3}  {'-'*6}  {'-'*5}  {'-'*5}  {'-'*5}  {'-'*40}")
        for rank, (combined, rec, imp, rel, mem) in enumerate(rows, 1):
            content_preview = mem.content[:80].replace("\n", " ")
            print(
                f"  {rank:<3} {combined:>6.3f}  {rec:>5.3f}  {imp:>5.3f}  {rel:>5.3f}"
                f"  {content_preview}"
            )
