import math
from datetime import datetime, timedelta

import pytest

from memo import config
from memo.decay import Strength, initial_stability

START = datetime(2026, 1, 1)


def day(n: float) -> datetime:
    return START + timedelta(days=n)


# --- starting stability from importance ---

def test_more_important_memories_start_more_stable():
    values = [initial_stability(i) for i in range(1, 11)]
    assert values == sorted(values)


@pytest.mark.parametrize("importance", [9, 10])
def test_very_high_importance_is_permanent(importance):
    assert math.isinf(initial_stability(importance))


@pytest.mark.parametrize("bad", [0, 11, -1, 5.5, "5", None])
def test_importance_outside_1_to_10_is_rejected(bad):
    with pytest.raises(ValueError):
        initial_stability(bad)


# --- the curve itself ---

def test_new_memory_has_full_strength():
    assert Strength.new(5, START).retention(START) == 1.0


def test_retention_is_exp_minus_one_after_S_days():
    s = Strength.new(5, START)
    assert s.retention(day(s.stability)) == pytest.approx(math.exp(-1))


def test_retention_only_goes_down_without_mentions():
    s = Strength.new(4, START)
    values = [s.retention(day(d)) for d in range(0, 60)]
    assert all(a > b for a, b in zip(values, values[1:]))


def test_time_before_last_mention_counts_as_zero_days():
    assert Strength.new(2, day(10)).retention(day(5)) == 1.0


# --- the user's targets ---

@pytest.mark.parametrize("importance", [1, 2, 3])
def test_low_impact_is_forgotten_within_1_to_2_weeks(importance):
    s = Strength.new(importance, START)  # e.g. "Kishan helped me deliver a package"
    assert not s.is_forgotten(day(7))
    assert s.is_forgotten(day(14))


@pytest.mark.parametrize("importance", [5, 6])
def test_mid_impact_lasts_about_two_months(importance):
    s = Strength.new(importance, START)  # e.g. "watched a horror movie with Kishan, then dinner"
    assert not s.is_forgotten(day(30))
    assert s.is_forgotten(day(90))


def test_head_surgery_is_never_forgotten():
    s = Strength.new(10, START)  # "I had head surgery when I was 8"
    assert s.retention(day(365 * 30)) == 1.0
    assert not s.is_forgotten(day(365 * 30))
    assert s.forget_date() is None


def test_forget_date_matches_threshold():
    s = Strength.new(3, START)
    when = s.forget_date()
    assert not s.is_forgotten(when - timedelta(hours=1))
    assert s.is_forgotten(when + timedelta(hours=1))


# --- revival by mentioning ---

def test_mention_resets_clock_and_doubles_stability():
    s = Strength.new(2, START)
    old_s = s.stability
    s.revive(day(5))
    assert s.last_recalled == day(5)
    assert s.stability == old_s * config.RECALL_GROWTH
    assert s.recall_count == 1
    assert s.retention(day(5)) == 1.0


def test_mentioned_memory_outlives_unmentioned_one():
    package = Strength.new(2, START)  # mentioned again on day 5
    pen = Strength.new(2, START)      # never mentioned again
    package.revive(day(5))
    assert pen.is_forgotten(day(14))
    assert not package.is_forgotten(day(14))
    assert package.forget_date() > pen.forget_date()


def test_each_mention_makes_it_last_longer():
    s = Strength.new(3, START)
    lifetimes = []
    for n in range(1, 4):
        s.revive(day(n * 5))
        lifetimes.append(s.forget_date() - s.last_recalled)
    assert lifetimes == sorted(lifetimes) and len(set(lifetimes)) == 3


def test_reviving_permanent_memory_keeps_it_permanent():
    s = Strength.new(9, START)
    s.revive(day(100))
    assert s.permanent and s.recall_count == 1


# --- switch for benchmarks ---

def test_forgetting_can_be_switched_off(monkeypatch):
    s = Strength.new(1, START)
    assert s.is_forgotten(day(365))
    assert not s.is_forgotten(day(365), enabled=False)
    monkeypatch.setattr(config, "FORGETTING_ENABLED", False)
    assert not s.is_forgotten(day(365))
