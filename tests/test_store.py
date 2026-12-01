"""Tests for the entity/relation part of memo/store.py, against the real local Neo4j.

The `store` and `other` fixtures are in conftest.py; they skip the test if Neo4j is not reachable.
"""

import pytest

from conftest import day
from memo.store import MemoryStore


def build_example(s: MemoryStore) -> None:
    s.add_relation("Kishan", "friend_of", "me", day(0), subject_kind="person")
    s.add_relation("Kishan", "lives_in", "Valasan", day(0), object_kind="place")
    s.add_relation("Kishan", "has_pet", "Ruby", day(0), object_kind="pet")
    s.add_relation("Jay", "brother_of", "Kishan", day(0), subject_kind="person")
    s.add_relation("Jay", "friend_of", "me", day(0))


# --- entities ---

def test_me_exists_with_kind_self(store):
    assert store.get_entity("me")["kind"] == "self"
    assert store.get_entity("ME")["kind"] == "self"


def test_names_match_ignoring_case_and_spaces(store):
    store.add_entity("Kishan", "person")
    store.add_entity("  kishan ")
    assert store.get_entity("KISHAN")["name"] == "Kishan"  # first spelling is kept
    assert len(store.entities()) == 2  # me + Kishan


def test_bad_kind_is_rejected(store):
    with pytest.raises(ValueError):
        store.add_entity("Kishan", "friend")
    with pytest.raises(ValueError):
        store.add_entity("Kishan", "self")


def test_unknown_kind_gets_filled_in_later(store):
    store.add_relation("Kishan", "has_pet", "Ruby", day(0))
    assert store.get_entity("Ruby")["kind"] == "thing"
    store.add_entity("Ruby", "pet")
    assert store.get_entity("Ruby")["kind"] == "pet"
    store.add_entity("Ruby", "person")  # a known kind is not overwritten
    assert store.get_entity("Ruby")["kind"] == "pet"


# --- relations ---

def test_example_graph(store):
    build_example(store)
    assert {e["name"]: e["kind"] for e in store.entities()} == {
        "me": "self", "Kishan": "person", "Jay": "person", "Valasan": "place", "Ruby": "pet"}

    jay = {(n["type"], n["other"], n["direction"]) for n in store.neighbours("Jay")}
    assert jay == {("brother_of", "Kishan", "out"), ("friend_of", "me", "out")}

    kishan = {(n["type"], n["other"], n["direction"]) for n in store.neighbours("kishan")}
    assert kishan == {("friend_of", "me", "out"), ("lives_in", "Valasan", "out"),
                      ("has_pet", "Ruby", "out"), ("brother_of", "Jay", "in")}

    me = {n["other"] for n in store.neighbours("me")}
    assert me == {"Kishan", "Jay"}


def test_relation_type_is_normalised(store):
    store.add_relation("Kishan", "Lives In", "Valasan", day(0))
    assert store.relations() == [{"subject": "Kishan", "type": "lives_in", "role": None, "object": "Valasan",
                                  "custom": False}]


def test_same_fact_twice_changes_nothing(store):
    assert store.add_relation("Kishan", "lives_in", "Valasan", day(0)) == "added"
    assert store.add_relation("kishan", "lives_in", "valasan", day(3)) == "exists"
    history = store.fact_history("Kishan", "lives_in")
    assert len(history) == 1 and history[0]["valid_from"] == day(0)


def test_moving_closes_old_fact_and_keeps_history(store):
    build_example(store)
    assert store.add_relation("Kishan", "lives_in", "Ahmedabad", day(30), object_kind="place") == "replaced"

    current = [n["other"] for n in store.neighbours("Kishan") if n["type"] == "lives_in"]
    assert current == ["Ahmedabad"]

    old, new = store.fact_history("Kishan", "lives_in")
    assert (old["object"], old["current"], old["valid_from"], old["valid_to"]) == ("Valasan", False, day(0), day(30))
    assert (new["object"], new["current"], new["valid_from"], new["valid_to"]) == ("Ahmedabad", True, day(30), None)
    assert store.get_entity("Valasan") is not None  # the place itself is not deleted


def test_moving_back_adds_a_new_period(store):
    store.add_relation("Kishan", "lives_in", "Valasan", day(0))
    store.add_relation("Kishan", "lives_in", "Ahmedabad", day(30))
    store.add_relation("Kishan", "lives_in", "Valasan", day(90))
    history = [(h["object"], h["current"]) for h in store.fact_history("Kishan", "lives_in")]
    assert history == [("Valasan", False), ("Ahmedabad", False), ("Valasan", True)]


def test_symmetric_relation_is_stored_once(store):
    assert store.add_relation("Kishan", "friend_of", "me", day(0)) == "added"
    assert store.add_relation("me", "friend_of", "Kishan", day(1)) == "exists"
    assert store.add_relation("Jay", "brother_of", "Kishan", day(0)) == "added"
    assert store.add_relation("Kishan", "brother_of", "Jay", day(0)) == "added"  # not symmetric
    assert store.stats()["current_edges"] == 3


def test_multi_valued_facts_keep_all_values(store):
    store.add_relation("Kishan", "has_pet", "Ruby", day(0))
    assert store.add_relation("Kishan", "has_pet", "Max", day(5)) == "added"
    pets = {n["other"] for n in store.neighbours("Kishan") if n["type"] == "has_pet"}
    assert pets == {"Ruby", "Max"}


# --- graph_id isolation ---

def test_other_graph_cannot_see_it(store, other):
    build_example(store)
    assert other.get_entity("Kishan") is None
    assert other.neighbours("me") == []
    assert other.relations() == []


def test_clear_only_touches_its_own_graph(store, other):
    build_example(store)
    other.add_relation("Kishan", "friend_of", "me", day(0))
    store.clear()
    assert store.stats()["nodes"] == 0
    assert other.get_entity("Kishan") is not None
    assert other.stats()["current_edges"] == 1


# --- custom relations and attributes ---

def test_custom_relation_is_marked(store):
    store.add_relation("Jay", "plays_in_band_with", "me", day(0), custom=True)
    assert store.relations() == [{"subject": "Jay", "type": "plays_in_band_with", "role": None, "object": "me",
                                  "custom": True}]


def test_attribute_is_added_once(store):
    assert store.set_attribute("Kishan", "Birthday", "12 March", day(0)) == "added"
    assert store.set_attribute("kishan", "birthday", " 12  march ", day(3)) == "exists"
    assert store.attributes("Kishan") == [{"key": "birthday", "value": "12 March", "valid_from": day(0)}]
    assert store.get_entity("Kishan") is not None  # created on the way


def test_new_job_closes_the_old_one(store):
    store.set_attribute("dad", "job", "teacher", day(0))
    assert store.set_attribute("dad", "job", "principal", day(100)) == "replaced"
    assert [a["value"] for a in store.attributes("dad")] == ["principal"]
    old, new = store.attribute_history("dad", "job")
    assert (old["value"], old["current"], old["valid_to"]) == ("teacher", False, day(100))
    assert (new["value"], new["current"], new["valid_to"]) == ("principal", True, None)


def test_multi_valued_attribute_keeps_all_values(store):
    store.set_attribute("Riya", "hobby", "guitar", day(0))
    assert store.set_attribute("Riya", "hobby", "chess", day(1)) == "added"
    assert sorted(a["value"] for a in store.attributes("Riya")) == ["chess", "guitar"]


def test_attributes_are_per_graph_and_cleared(store, other):
    store.set_attribute("Riya", "hobby", "guitar", day(0))
    assert other.attributes("Riya") == []
    assert store.stats()["attributes"] == 1
    store.clear()
    assert store.stats()["nodes"] == 0


# --- roles ---

def test_many_people_with_roles_at_one_organisation(store):
    store.add_relation("Kishan", "works_at", "Infosys", day(0), role="CTO")
    store.add_relation("Jay", "works_at", "Infosys", day(0), role="project manager")
    roles = {(x["subject"], x["role"]) for x in store.relations() if x["object"] == "Infosys"}
    assert roles == {("Kishan", "CTO"), ("Jay", "project manager")}


def test_same_role_again_changes_nothing(store):
    store.add_relation("Jay", "works_at", "Infosys", day(0), role="Project Manager")
    assert store.add_relation("Jay", "works_at", "Infosys", day(5), role="project  manager") == "exists"
    assert store.add_relation("Jay", "works_at", "Infosys", day(6)) == "exists"  # no role: keeps the known one


def test_new_role_closes_the_old_one(store):
    store.add_relation("Jay", "works_at", "Infosys", day(0), role="project manager")
    assert store.add_relation("Jay", "works_at", "Infosys", day(90), role="director") == "replaced"
    history = [(h["role"], h["current"], h["valid_to"]) for h in store.fact_history("Jay", "works_at")]
    assert history == [("project manager", False, day(90)), ("director", True, None)]


def test_role_added_later_replaces_the_bare_link(store):
    store.add_relation("Jay", "works_at", "Infosys", day(0))
    assert store.add_relation("Jay", "works_at", "Infosys", day(1), role="CTO") == "replaced"
    assert [x["role"] for x in store.relations()] == ["CTO"]


def test_two_jobs_at_once(store):
    store.add_relation("Jay", "works_at", "Infosys", day(0), role="engineer")
    assert store.add_relation("Jay", "works_at", "Cafe Coffee Day", day(1), role="barista") == "added"
    assert len(store.relations()) == 2


def test_relation_types_counts_usage(store):
    store.add_relation("Kishan", "works_at", "Infosys", day(0))
    store.add_relation("Jay", "works_at", "Infosys", day(0))
    store.add_relation("Jay", "plays_in_band_with", "me", day(0), custom=True)
    assert store.relation_types() == [{"type": "works_at", "count": 2}, {"type": "plays_in_band_with", "count": 1}]


# --- ending facts (Phase 8) ---

def test_end_attribute_closes_one_value_and_keeps_history(store):
    store.set_attribute("me", "likes", "Australia", day(0))
    store.set_attribute("me", "likes", "jazz", day(0))
    assert store.end_attribute("me", "likes", " australia ", day(5)) == 1
    assert [a["value"] for a in store.attributes("me")] == ["jazz"]
    assert {(h["value"], h["current"]) for h in store.attribute_history("me", "likes")} == {
        ("Australia", False), ("jazz", True)}  # both added on day 0, so compared as a set
    assert store.end_attribute("me", "likes", "Australia", day(6)) == 0  # already ended


def test_end_relation_closes_the_link(store):
    store.add_relation("Kishan", "works_at", "Infosys", day(0), role="CTO")
    store.add_relation("Kishan", "friend_of", "me", day(0))
    assert store.end_relation("Kishan", "works_at", "Infosys", day(30)) == 1
    assert store.end_relation("me", "friend_of", "Kishan", day(31)) == 1   # symmetric: either direction
    assert store.relations() == []
    assert [(h["role"], h["valid_to"]) for h in store.fact_history("Kishan", "works_at")] == [("CTO", day(30))]


def test_entities_with_attributes_most_recent_first(store):
    store.set_attribute("Old Project", "budget", "$1", day(0))
    store.set_attribute("New Project", "budget", "$2", day(5))
    store.set_attribute("me", "likes", "jazz", day(9))  # the user is left out
    assert [e["name"] for e in store.entities_with_attributes()] == ["New Project", "Old Project"]
    assert len(store.entities_with_attributes(limit=1)) == 1
