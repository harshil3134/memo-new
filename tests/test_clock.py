from datetime import datetime, timedelta

import pytest

from memo.clock import SimClock

START = datetime(2026, 1, 1)


def test_starts_at_start():
    c = SimClock(START)
    assert c.now == START and c.day == 0


def test_advance_adds_days_and_hours():
    c = SimClock(START)
    assert c.advance(days=5) == START + timedelta(days=5)
    c.advance(hours=12)
    assert c.day == 5.5


def test_move_to_jumps_forward():
    c = SimClock(START)
    c.move_to(START + timedelta(days=40))
    assert c.day == 40


def test_time_never_goes_backwards():
    c = SimClock(START)
    c.advance(days=3)
    with pytest.raises(ValueError):
        c.advance(days=-1)
    with pytest.raises(ValueError):
        c.move_to(START)
