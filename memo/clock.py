"""A simulated clock (Phase 3).

The library never reads the real time: every call takes `now` from the caller. The demo uses this clock to jump
days ahead; benchmarks use the message dates from the dataset instead.
"""

from datetime import datetime, timedelta


class SimClock:
    def __init__(self, start: datetime):
        self.start = start
        self.now = start

    def advance(self, days: float = 0, hours: float = 0) -> datetime:
        """Move forward and return the new time. Time never goes backwards."""
        if days < 0 or hours < 0:
            raise ValueError("the clock only moves forward")
        self.now += timedelta(days=days, hours=hours)
        return self.now

    def move_to(self, when: datetime) -> datetime:
        """Jump to a given time (e.g. the date of the next message in a benchmark)."""
        if when < self.now:
            raise ValueError(f"cannot move back from {self.now} to {when}")
        self.now = when
        return self.now

    @property
    def day(self) -> float:
        """Days since the start (handy for printing)."""
        return (self.now - self.start) / timedelta(days=1)
