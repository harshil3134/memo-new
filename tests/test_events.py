"""Tests for events in memo/store.py (Phase 3): storing, fading, revival, permanence. Needs Neo4j (else skipped)."""

import math

import pytest

from conftest import day
from memo import config
from memo.store import strength_from_props, strength_to_props
from memo.decay import Strength


def add_timeline(s):
    """The plan's day-0 events. Returns their ids."""
    return {
        "package": s.add_event("Kishan helped me deliver a package", ["Kishan"], 2, day(0)),
        "pen": s.add_event("Jay gave me a pen", ["Jay"], 2, day(0)),
        "movie": s.add_event("Watched a horror movie with Kishan, then dinner", ["Kishan"], 5, day(0)),
        "surgery": s.add_event("I had head surgery when I was 8", [], 10, day(0)),
    }


# --- Strength <-> node properties (no Neo4j needed) ---

def test_permanent_strength_is_stored_as_null_and_read_back_as_inf():
    s = Strength.new(10, day(0))
    props = strength_to_props(s)
    assert props["stability"] is None
    assert math.isinf(strength_from_props(props).stability)


def test_normal_strength_round_trips():
    s = Strength.new(4, day(0))
    s.revive(day(2))
    assert strength_from_props(strength_to_props(s)) == s


# --- storing events ---

def test_event_involves_participants_and_me(store):
    ev_id = store.add_event("Kishan helped me deliver a package", ["Kishan"], 2, day(0))
    ev = store.get_event(ev_id)
    assert ev["text"] == "Kishan helped me deliver a package"
    assert ev["participants"] == ["Kishan", "me"]
    assert ev["created"] == day(0) and ev["faded"] is False
    assert ev["strength"] == Strength.new(2, day(0))


def test_participants_are_matched_by_key_and_not_doubled(store):
    store.add_entity("Kishan", "person")
    ev_id = store.add_event("met up", ["kishan", "KISHAN", "Me"], 3, day(0))
    assert store.get_event(ev_id)["participants"] == ["Kishan", "me"]
    assert store.get_entity("Kishan")["kind"] == "person"


def test_new_participant_is_created(store):
    ev_id = store.add_event("went to Goa with Riya", ["Riya", "Goa"], 6, day(0))
    assert store.get_entity("Riya")["kind"] == "thing"
    assert store.get_event(ev_id)["participants"] == ["Goa", "me", "Riya"]


def test_events_by_person(store):
    ids = add_timeline(store)
    assert {e["id"] for e in store.events("Kishan")} == {ids["package"], ids["movie"]}
    assert [e["id"] for e in store.events("jay")] == [ids["pen"]]
    assert len(store.events("me")) == 4
    assert store.events("Nobody") == []


def test_permanent_event_has_no_stability_property_in_neo4j(store):
    ev_id = store.add_event("I had head surgery when I was 8", [], 10, day(0))
    rows = store._run("MATCH (ev:Event {graph_id: $graph_id, id: $id}) RETURN ev.stability AS s", id=ev_id)
    assert rows[0]["s"] is None
    assert store.get_event(ev_id)["strength"].permanent


@pytest.mark.parametrize("bad", [0, 11, 5.5])
def test_bad_importance_is_rejected_and_nothing_is_stored(store, bad):
    with pytest.raises(ValueError):
        store.add_event("something", ["Kishan"], bad, day(0))
    assert store.stats()["events"] == 0


def test_empty_text_is_rejected(store):
    with pytest.raises(ValueError):
        store.add_event("   ", [], 3, day(0))


# --- mention = revival ---

def test_mention_resets_clock_and_doubles_stability(store):
    ev_id = store.add_event("Kishan helped me deliver a package", ["Kishan"], 2, day(0))
    ev = store.mention_event(ev_id, day(5))
    s = ev["strength"]
    assert s.last_recalled == day(5)
    assert s.stability == config.STABILITY_BY_IMPORTANCE[2] * config.RECALL_GROWTH
    assert s.recall_count == 1
    assert store.get_event(ev_id)["strength"] == s  # it was saved, not just changed in memory


def test_mention_unknown_id_returns_none(store):
    assert store.mention_event("nope1234", day(1)) is None


# --- sweep = fading ---

def test_timeline_from_the_plan(store):
    ids = add_timeline(store)
    store.mention_event(ids["package"], day(5))

    assert store.sweep(day(7)) == []
    assert store.sweep(day(14)) == [ids["pen"]]          # pen faded (~day 11.5), package revived on day 5
    assert store.sweep(day(14)) == []                    # already flagged, not returned again
    assert store.sweep(day(30)) == [ids["package"]]      # package lasts until ~day 28
    assert store.sweep(day(45)) == []
    assert store.sweep(day(50)) == [ids["movie"]]        # movie (importance 5) fades ~day 46
    assert store.sweep(day(365 * 30)) == []              # surgery never

    surgery = store.get_event(ids["surgery"])
    assert not surgery["faded"] and surgery["strength"].retention(day(365 * 30)) == 1.0
    assert {e["id"] for e in store.events(status="faded")} == {ids["pen"], ids["package"], ids["movie"]}
    assert [e["id"] for e in store.events(status="live")] == [ids["surgery"]]


def test_sweep_only_flags_and_records_when(store):
    ev_id = store.add_event("Jay gave me a pen", ["Jay"], 2, day(0))
    store.sweep(day(14))
    ev = store.get_event(ev_id)
    assert ev["faded"] is True and ev["faded_at"] == day(14)
    assert store.stats()["events"] == 1  # still there; deleting is Phase 5


def test_mentioning_a_faded_event_brings_it_back(store):
    ev_id = store.add_event("Jay gave me a pen", ["Jay"], 2, day(0))
    store.sweep(day(14))
    ev = store.mention_event(ev_id, day(15))
    assert ev["faded"] is False and ev["faded_at"] is None
    assert [e["id"] for e in store.events(status="live")] == [ev_id]


def test_forgetting_switched_off_flags_nothing(store, monkeypatch):
    add_timeline(store)
    monkeypatch.setattr(config, "FORGETTING_ENABLED", False)
    assert store.sweep(day(365)) == []
    assert store.events(status="faded") == []


def test_bad_status_is_rejected(store):
    with pytest.raises(ValueError):
        store.events(status="old")


# --- graph_id isolation ---

def test_other_graph_cannot_see_events(store, other):
    add_timeline(store)
    assert other.events() == []
    assert other.sweep(day(365)) == []
    assert store.stats()["events"] == 4


def test_event_ids_are_the_same_on_replay(store):
    first = add_timeline(store)
    store.clear()
    store.add_entity("me")
    assert add_timeline(store) == first


def test_same_text_at_same_time_still_gets_its_own_id(store):
    a = store.add_event("had coffee", [], 2, day(0))
    b = store.add_event("had coffee", [], 2, day(0))
    assert a != b and store.stats()["events"] == 2
