from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum

import numpy as np


class MemoryType(Enum):
    EPISODIC   = "episodic"
    SEMANTIC   = "semantic"
    BELIEF     = "belief"
    PROCEDURAL = "procedural"


@dataclass
class MemoryEntryV2:
    content:             str
    memory_type:         MemoryType
    timestamp:           str
    tick:                int
    importance:          int
    confidence:          float
    embedding:           np.ndarray

    jury_verdict:        str  = "accept"
    jury_scores:         dict = field(default_factory=dict)

    is_consolidated:     bool = False
    consolidated_from:   list = field(default_factory=list)
    is_source:           bool = False

    access_count:        int  = 0
    last_accessed_tick:  int  = 0
    conflict_with:       list = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"[{self.timestamp}] ({self.memory_type.value}, i={self.importance}, "
            f"conf={self.confidence:.2f}) {self.content}"
        )


def infer_memory_type(content: str, importance: int) -> MemoryType:
    """
    Auto-classify memory type from content keywords when not explicitly set.
    """
    content_lower = content.lower()

    if any(w in content_lower for w in
           ["believe", "think", "heard", "rumour", "might", "unclear",
            "reflection:", "it is unclear", "conflicting"]):
        return MemoryType.BELIEF

    if any(w in content_lower for w in
           ["always", "usually", "every morning", "routine", "habit",
            "consistently", "plan:"]):
        return MemoryType.PROCEDURAL

    if any(w in content_lower for w in
           ["is located", "opens at", "works at", "is a", "fact:",
            "consolidated"]):
        return MemoryType.SEMANTIC

    return MemoryType.EPISODIC
