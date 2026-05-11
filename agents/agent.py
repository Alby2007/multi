from __future__ import annotations
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from world.clock import SimClock


class MemoryEntry:
    """A single entry in an agent's memory stream."""

    def __init__(
        self,
        content: str,
        importance: int,
        timestamp: str,
        tick: int = 0,
        embedding: Optional[np.ndarray] = None,
    ) -> None:
        self.content = content
        self.importance = max(1, min(10, importance))  # clamp 1-10
        self.timestamp = timestamp
        self.tick = tick                  # simulation tick at write time
        self.embedding = embedding        # pre-computed unit vector (may be None)
        self.conflict_with: list = []     # stream indices of contradicting memories

    def __repr__(self) -> str:
        return f"[{self.timestamp}] (i={self.importance}) {self.content}"


class Agent:
    """
    Core agent state. No LLM calls in Phase 1 — pure data + bookkeeping.
    Phase 2 will add retrieval scoring; Phase 3 will add planning.
    """

    def __init__(self, name: str, seed_data: Dict[str, Any]) -> None:
        self.name: str = name
        self.age: int = seed_data["age"]
        self.occupation: str = seed_data["occupation"]
        self.personality: str = seed_data["personality"]
        self.relationships: Dict[str, str] = seed_data.get("relationships", {})

        # Location
        self.current_area: str = seed_data["home_area"]
        self.current_subarea: str = seed_data["home_subarea"]

        # Behavioural state
        self.current_action: str = seed_data.get("start_action", "idle")

        # Schedule: list of {time: str, action: str, area: str, subarea: str}
        self.current_plan: List[Dict[str, str]] = []

        # Memory stream — flat append-only log
        self.memory_stream: List[MemoryEntry] = []

        # Clock reference — injected by runner after construction so
        # add_observation() can stamp tick numbers automatically.
        self._clock: Optional["SimClock"] = None

        # Reflection trigger — accumulates importance mass; fires when >= threshold
        self.importance_accumulator: int = 0
        self.reflection_threshold: int = 1500

        # Perception dedup — tracks last tick + state seen for each object
        self.last_object_observation: dict = {}

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def add_observation(
        self,
        observation: str,
        importance: int = 5,
        timestamp: str = "",
    ) -> bool:
        """
        Append a raw observation to the memory stream.
        Embedding is computed and cached at write time so retrieval is fast.
        importance: 1-10 (default 5 for ordinary perceptions).
        timestamp: should be clock.iso_str(); left blank if caller doesn't supply one.

        Returns True when the importance accumulator crosses the reflection
        threshold (signal to runner to fire reflect()). Resets accumulator on trigger.
        """
        from memory.embedder import embed
        current_tick = self._clock.tick_count if self._clock is not None else 0
        embedding = embed(observation)
        entry = MemoryEntry(
            content=observation,
            importance=importance,
            timestamp=timestamp,
            tick=current_tick,
            embedding=embedding,
        )
        self.memory_stream.append(entry)
        self.importance_accumulator += importance
        if self.importance_accumulator >= self.reflection_threshold:
            self.importance_accumulator = 0
            return True
        return False

    def get_recent_memories(self, n: int = 20) -> List[MemoryEntry]:
        """Return the N most recent memory entries."""
        return self.memory_stream[-n:]

    def get_memories_by_importance(self, min_importance: int = 7) -> List[MemoryEntry]:
        """Return all memories at or above an importance threshold."""
        return [m for m in self.memory_stream if m.importance >= min_importance]

    def memory_count(self) -> int:
        return len(self.memory_stream)

    def retrieve(self, query: str, top_k: int = 15) -> List[MemoryEntry]:
        """Return the top_k most relevant memories for *query* using the
        combined recency + importance + relevance scoring function."""
        from memory.retrieval import retrieve as _retrieve
        current_tick = self._clock.tick_count if self._clock is not None else 0
        return _retrieve(self, query, current_tick, top_k)

    # ------------------------------------------------------------------
    # Movement
    # ------------------------------------------------------------------

    def move_to(self, area: str, subarea: str, clock_str: str = "") -> None:
        """
        Update location and log the move as an observation.
        Callers should also call world.register_agent() after this.
        """
        old_area, old_subarea = self.current_area, self.current_subarea
        self.current_area = area
        self.current_subarea = subarea
        self.add_observation(
            f"{self.name} moved from {old_area}/{old_subarea} to {area}/{subarea}",
            importance=3,
            timestamp=clock_str,
        )

    # ------------------------------------------------------------------
    # Action
    # ------------------------------------------------------------------

    def set_action(self, action: str, clock_str: str = "") -> None:
        """Update current action and log it."""
        self.current_action = action
        self.add_observation(
            f"{self.name} is now {action}",
            importance=2,
            timestamp=clock_str,
        )

    # ------------------------------------------------------------------
    # Plan
    # ------------------------------------------------------------------

    def set_plan(self, plan: List[Dict[str, str]]) -> None:
        """Replace current schedule. Each entry: {time, action, area, subarea}."""
        self.current_plan = plan

    def get_next_plan_step(self, current_time_str: str) -> Optional[Dict[str, str]]:
        """
        Return the next plan step whose time <= current_time_str (HH:MM),
        or None if no step is due.
        """
        for step in self.current_plan:
            if step.get("time", "99:99") <= current_time_str:
                return step
        return None

    # ------------------------------------------------------------------
    # Debug
    # ------------------------------------------------------------------

    def status_line(self) -> str:
        return (
            f"{self.name} @ {self.current_area}/{self.current_subarea}"
            f" — {self.current_action}"
            f" | memories: {self.memory_count()}"
        )

    def __repr__(self) -> str:
        return f"Agent({self.name!r}, {self.current_area}/{self.current_subarea})"
