from __future__ import annotations
from typing import Any, Dict, List, Optional, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from world.clock import SimClock

from memory_v2.entry import MemoryEntryV2, MemoryType, infer_memory_type
from memory_v2.jury import run_jury, JuryVerdict
from memory_v2.consolidation import consolidate, should_consolidate
from memory_v2.embedder import embed


class MemoryEntry:
    """Legacy shim — kept so any direct imports of MemoryEntry still resolve."""

    def __init__(
        self,
        content: str,
        importance: int,
        timestamp: str,
        tick: int = 0,
        embedding: Optional[np.ndarray] = None,
    ) -> None:
        self.content = content
        self.importance = max(1, min(10, importance))
        self.timestamp = timestamp
        self.tick = tick
        self.embedding = embedding
        self.conflict_with: list = []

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

        # Memory stream — MemoryEntryV2 objects
        self.memory_stream: List[MemoryEntryV2] = []

        # Clock reference — injected by runner after construction so
        # add_observation() can stamp tick numbers automatically.
        self._clock: Optional["SimClock"] = None

        # Reflection trigger — accumulates importance mass; fires when >= threshold
        self.importance_accumulator: int = 0
        self.reflection_threshold: int = 1500

        # Perception dedup — tracks last tick + state seen for each object
        self.last_object_observation: dict = {}

        # memory_v2 extras
        self._last_consolidation_tick: int = 0
        self.jury_stats: Dict[str, int] = {"accept": 0, "quarantine": 0, "reject": 0}

    # ------------------------------------------------------------------
    # Memory
    # ------------------------------------------------------------------

    def add_observation(
        self,
        content: str = "",
        importance: int = 5,
        timestamp: str = "",
        memory_type: MemoryType = None,
        confidence: float = None,
        skip_jury: bool = False,
        # legacy kwarg alias
        observation: str = "",
        # consolidation passthrough kwargs
        consolidated_from: list = None,
        is_consolidated: bool = False,
    ) -> bool:
        """
        Write a memory. Returns True when reflection threshold crossed.
        Accepts both 'content' and legacy 'observation' kwarg for backward compat.
        """
        if not content and observation:
            content = observation

        if memory_type is None:
            memory_type = infer_memory_type(content, importance)

        if confidence is None:
            confidence = importance / 10.0

        current_tick = self._clock.tick_count if self._clock is not None else 0
        ts = timestamp or (self._clock.iso_str() if self._clock is not None else "")

        jury_verdict = "accept"
        jury_scores: dict = {}

        if not skip_jury:
            verdict, scores = run_jury(content, memory_type, self, self._clock)
            jury_verdict = verdict.value
            jury_scores  = scores
            self.jury_stats[verdict.value] += 1

            if verdict == JuryVerdict.REJECT:
                print(f"[JURY REJECT] {self.name}: {content[:60]}")
                return False

            if verdict == JuryVerdict.QUARANTINE:
                print(f"[JURY QUARANTINE] {self.name}: {content[:60]}")
                confidence *= 0.5

        embedding = embed(content)

        entry = MemoryEntryV2(
            content=content,
            memory_type=memory_type,
            timestamp=ts,
            tick=current_tick,
            importance=max(1, min(10, importance)),
            confidence=confidence,
            embedding=embedding,
            jury_verdict=jury_verdict,
            jury_scores=jury_scores,
            is_consolidated=is_consolidated,
            consolidated_from=consolidated_from or [],
        )

        self.memory_stream.append(entry)
        self.importance_accumulator += importance

        if should_consolidate(self, current_tick):
            new_mems = consolidate(self, current_tick)
            for nm in new_mems:
                is_cons  = nm.pop("is_consolidated", True)
                cons_from = nm.pop("consolidated_from", [])
                self.add_observation(
                    **nm,
                    skip_jury=True,
                    is_consolidated=is_cons,
                    consolidated_from=cons_from,
                )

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

    def retrieve(self, query: str, top_k: int = 15,
                 memory_types: list = None) -> list:
        """Return the top_k most relevant memories using memory_v2 scoring."""
        from memory_v2.retrieval import retrieve as _retrieve
        current_tick = self._clock.tick_count if self._clock is not None else 0
        return _retrieve(self, query, current_tick,
                         top_k=top_k, memory_types=memory_types)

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
