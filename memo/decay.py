"""Forgetting curve for memories (plain Python, no database).

retention = exp(-days_since_last_mention / S)

- S ("stability", in days) starts from the memory's importance (see config.STABILITY_BY_IMPORTANCE).
- Mentioning the memory again resets its clock and multiplies S by config.RECALL_GROWTH.
- Importance >= config.PERMANENT_IMPORTANCE gives S = infinity: retention stays 1 forever.
- A memory is forgotten when retention drops below config.FORGET_THRESHOLD.

Time is a datetime, so the clock can be simulated days (demo) or real message dates (benchmarks).
Run `python -m memo.decay` to print how long each importance level lasts.
"""

import math
from dataclasses import dataclass
from datetime import datetime, timedelta

from memo import config

DAY = timedelta(days=1)


def initial_stability(importance: int) -> float:
    """Starting stability S in days for an importance score from 1 to 10 (math.inf = permanent)."""
    if not isinstance(importance, int) or not 1 <= importance <= 10:
        raise ValueError(f"importance must be an int from 1 to 10, got {importance!r}")
    if importance >= config.PERMANENT_IMPORTANCE:
        return math.inf
    return float(config.STABILITY_BY_IMPORTANCE[importance])


def days_between(start: datetime, end: datetime) -> float:
    """Days from start to end; 0 if end is before start (the clock never runs backwards for a memory)."""
    return max(0.0, (end - start) / DAY)


@dataclass
class Strength:
    """How strongly one memory is held. Stored as plain properties on the event node (Phase 3)."""

    importance: int
    stability: float          # S in days; math.inf = permanent
    last_recalled: datetime   # when it was created or last mentioned
    recall_count: int = 0     # how many times it was mentioned again

    @classmethod
    def new(cls, importance: int, now: datetime) -> "Strength":
        return cls(importance=importance, stability=initial_stability(importance), last_recalled=now)

    @property
    def permanent(self) -> bool:
        return math.isinf(self.stability)

    def retention(self, now: datetime) -> float:
        """Memory strength between 0 and 1 at time `now`."""
        if self.permanent:
            return 1.0
        return math.exp(-days_between(self.last_recalled, now) / self.stability)

    def is_forgotten(self, now: datetime, enabled: bool | None = None) -> bool:
        """True once retention < FORGET_THRESHOLD. Always False when forgetting is switched off."""
        if enabled is None:
            enabled = config.FORGETTING_ENABLED
        return enabled and self.retention(now) < config.FORGET_THRESHOLD

    def forget_date(self) -> datetime | None:
        """When this memory will be forgotten if nobody mentions it again (None = never)."""
        if self.permanent:
            return None
        days = self.stability * math.log(1 / config.FORGET_THRESHOLD)
        return self.last_recalled + days * DAY

    def revive(self, now: datetime) -> None:
        """The memory was mentioned again: reset its clock and make it fade more slowly."""
        self.stability *= config.RECALL_GROWTH  # inf stays inf
        self.last_recalled = now
        self.recall_count += 1


def _print_table() -> None:
    start = datetime(2026, 1, 1)
    print(f"{'importance':>10} {'S (days)':>9} {'forgotten after':>16} {'... after 1 mention on day 3':>30}")
    for imp in range(1, 11):
        s = Strength.new(imp, start)
        if s.permanent:
            print(f"{imp:>10} {'inf':>9} {'never':>16} {'never':>30}")
            continue
        first = days_between(start, s.forget_date())
        s.revive(start + 3 * DAY)
        after = days_between(start, s.forget_date())
        print(f"{imp:>10} {initial_stability(imp):>9.0f} {first:>12.1f} days {after:>25.1f} days")


if __name__ == "__main__":
    _print_table()
