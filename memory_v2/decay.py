from __future__ import annotations

import math
from typing import TYPE_CHECKING

from memory_v2.entry import MemoryType

if TYPE_CHECKING:
    from memory_v2.entry import MemoryEntryV2


STABILITY: dict[MemoryType, float] = {
    MemoryType.EPISODIC:   300.0,
    MemoryType.SEMANTIC:   800.0,
    MemoryType.BELIEF:     600.0,
    MemoryType.PROCEDURAL: 2000.0,
}


def ebbinghaus_retention(ticks_since_encode: int, stability: float) -> float:
    """
    R = e^(-t/S)
    Returns 0.0-1.0. At t=0, R=1.0. At t=S, R≈0.37.
    """
    return math.exp(-ticks_since_encode / max(stability, 1.0))


def get_effective_strength(memory: "MemoryEntryV2", current_tick: int) -> float:
    """
    Combines Ebbinghaus retention with retrieval practice boost.
    Each access adds 5% stability up to a cap of +50%.
    """
    base_stability = STABILITY[memory.memory_type]
    access_boost = min(1.5, 1.0 + (memory.access_count * 0.05))
    effective_stability = base_stability * access_boost

    retention = ebbinghaus_retention(
        current_tick - memory.tick,
        effective_stability,
    )
    return retention


def update_confidence(memory: "MemoryEntryV2", delta: float, current_tick: int) -> None:
    """
    delta > 0: corroborating evidence strengthens belief.
    delta < 0: contradicting evidence weakens belief.
    Clamps to [0.0, 1.0].
    """
    memory.confidence = min(1.0, max(0.0, memory.confidence + delta))
    memory.last_accessed_tick = current_tick
