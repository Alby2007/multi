"""
simulation/state.py — Thread-safe shared state between sim runner and Flask dashboard.

The SimState singleton is written by the runner on every tick and read by
the Flask server to serve live JSON to the browser.
"""
import threading
from collections import deque
from dataclasses import dataclass, field


@dataclass
class SimState:
    tick: int = 0
    time_str: str = "Monday 07:00"

    # {agent_name: {location, action, memory_count}}
    agents: dict = field(default_factory=dict)

    # Most recent conversations (newest first)
    recent_conversations: deque = field(
        default_factory=lambda: deque(maxlen=20)
    )
    # each entry: {"time": str, "agents": [str, ...], "dialogue": [{speaker, text}, ...]}

    # Most recent reflection insights (newest first)
    recent_reflections: deque = field(
        default_factory=lambda: deque(maxlen=30)
    )
    # each entry: {"time": str, "agent": str, "insight": str}

    # Raw activity feed (newest first)
    event_log: deque = field(
        default_factory=lambda: deque(maxlen=100)
    )


# Global singleton — imported by runner, conversation, reflector, and server
sim_state = SimState()
state_lock = threading.Lock()


# ---------------------------------------------------------------------------
# Convenience helpers called from simulation code
# ---------------------------------------------------------------------------

def log_conversation(agents: list, dialogue: list, time_str: str) -> None:
    """Record a completed conversation in the shared state."""
    with state_lock:
        sim_state.recent_conversations.appendleft({
            "time": time_str,
            "agents": agents,
            "dialogue": dialogue,
        })
        sim_state.event_log.appendleft(
            f"{time_str} — {' & '.join(agents)} started a conversation"
        )


def log_reflection(agent_name: str, insight: str, time_str: str) -> None:
    """Record a reflection insight in the shared state."""
    with state_lock:
        sim_state.recent_reflections.appendleft({
            "time": time_str,
            "agent": agent_name,
            "insight": insight,
        })
        sim_state.event_log.appendleft(
            f"{time_str} — {agent_name} reflected: {insight[:60]}..."
        )
