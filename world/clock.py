from __future__ import annotations
from datetime import datetime, timedelta


class SimClock:
    """
    Simulated clock. Each tick() advances time by a configurable number of
    simulated minutes. Real-wall time is not coupled to simulation time.
    """

    DAY_NAMES = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

    def __init__(self, start: str = "2024-01-08 07:00") -> None:
        self._current: datetime = datetime.strptime(start, "%Y-%m-%d %H:%M")
        self._previous: datetime = self._current
        self._tick_count: int = 0

    # ------------------------------------------------------------------
    # Core tick
    # ------------------------------------------------------------------

    def tick(self, minutes: int = 1) -> bool:
        """Advance simulated time by N minutes. Returns True if midnight was crossed."""
        self._previous = self._current
        self._current += timedelta(minutes=minutes)
        self._tick_count += 1
        return self._previous.date() != self._current.date()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_time(self) -> datetime:
        """Return the current simulated datetime."""
        return self._current

    def is_new_day(self) -> bool:
        """True if the most recent tick() crossed midnight."""
        return self._previous.date() != self._current.date()

    @property
    def day_name(self) -> str:
        """Current day name: 'Monday', 'Tuesday', etc."""
        return self.DAY_NAMES[self._current.weekday()]

    def time_str(self) -> str:
        """Human-readable string: 'Monday 08:30'."""
        day_name = self.DAY_NAMES[self._current.weekday()]
        return f"{day_name} {self._current.strftime('%H:%M')}"

    def time_str_short(self) -> str:
        """Just the time component: '08:30'. Used for plan step comparisons."""
        return self._current.strftime("%H:%M")

    def date_str(self) -> str:
        """ISO date: '2024-01-08'."""
        return self._current.strftime("%Y-%m-%d")

    def iso_str(self) -> str:
        """Full ISO timestamp: '2024-01-08 08:30'."""
        return self._current.strftime("%Y-%m-%d %H:%M")

    @property
    def tick_count(self) -> int:
        return self._tick_count

    # ------------------------------------------------------------------
    # Convenience predicates
    # ------------------------------------------------------------------

    def hour(self) -> int:
        return self._current.hour

    def minute(self) -> int:
        return self._current.minute

    def is_sleeping_hours(self) -> bool:
        """Rough heuristic: agents sleep between 22:00 and 07:00."""
        h = self.hour()
        return h >= 22 or h < 7

    def __repr__(self) -> str:
        return f"SimClock({self.iso_str()}, tick={self._tick_count})"
