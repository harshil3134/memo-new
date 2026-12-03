"""Tests for vector search (Phase 13): memo/embed.py, the store's similarity queries and recall by meaning.

Uses the real local embedding model (fastembed, no LLM, no API). Database tests need Neo4j (skipped if down).
"""

import pytest

from conftest import day
from memo import config, embed
from memo.recall import _recall, recall, without_words


# --- no database ---

def test_related_texts_are_closer_than_unrelated_ones():
    q = embed.query("How is my pup doing?")
    dog, laptop, lunch = embed.passages(["I walked Bruno the dog in the park", "I bought a new laptop for work",
                                         "I had lunch with Kishan at the cafe"])
    assert embed.similarity(q, dog) > max(embed.similarity(q, laptop), embed.similarity(q, lunch))
    assert len(dog) == 384 and embed.similarity(dog, dog) == pytest.approx(1.0, abs=1e-5)


def test_closeness_is_relative_to_the_question():
    close = embed.closeness({"a": 0.80, "b": 0.60, "c": 0.55, "d": 0.40})
    assert close["a"] == 1.0 and close["d"] == 0.0           # best = 1, below the minimum = 0
    assert close["b"] == pytest.approx((0.60 - 0.575) / (0.80 - 0.575))  # median of the four = 0.575
    assert close["c"] == 0.0                                  # below the median
    assert embed.closeness([0.7]) == [1.0] and embed.closeness([0.3]) == [0.0] and embed.closeness({}) == {}


def test_names_are_taken_out_of_the_question_before_embedding():
    assert without_words("Did Kishan's brother give me anything?", {"kishan"}) == "Did brother give me anything?"
    assert without_words("Where is Riya?", set()) == "Where is Riya?"


# --- with Neo4j ---

@pytest.fixture
def pets(store):
    s = store
    s.add_relation("me", "has_pet", "Bruno", day(0), object_kind="pet")
    s.set_attribute("Bruno", "breed", "golden retriever", day(0))
    s.set_attribute("Kishan", "birthday", "12 March", day(0), kind="person")
    s.add_event("I walked Bruno the dog in the park", ["Bruno"], 3, day(9))
    s.add_event("I bought a new laptop for work", [], 6, day(9))
    s.add_event("I had lunch with Kishan at the cafe", ["Kishan"], 5, day(9))
    s.add_event("Kishan helped me move a sofa", ["Kishan"], 4, day(9))
    return s


def test_events_and_facts_get_embeddings(pets):
    sims = pets.similar_events(embed.query("How is my pup doing?"))
    assert len(sims) == 4 and list(sims.values()) == sorted(sims.values(), reverse=True)
    facts = pets.similar_attributes(embed.query("What kind of dog do I have?"))
    assert facts[0]["name"] == "Bruno" and facts[0]["value"] == "golden retriever"


def test_meaning_ranks_the_right_memory_first(pets, monkeypatch):
    text = recall(pets, "How is my pup doing?", day(10), k=1)
    assert "walked Bruno the dog" in text                     # no shared word with "pup", found by meaning
    monkeypatch.setattr(config, "VECTOR_SEARCH", False)
    old = recall(pets, "How is my pup doing?", day(10), k=1)
    assert "new laptop" in old and "Related details" not in old  # off = the old ranking (importance 6 wins)


def test_event_outside_the_scope_joins_by_meaning(pets):
    # The question names only Kishan (no I/me/my), so only Kishan's events are in scope; the dog walk joins.
    text, info = _recall(pets, "Does Kishan enjoy walking dogs in the park?", day(10), k=10)
    assert info["focus"] == ["Kishan"] and info["events_joined_by_meaning"] >= 1
    assert "walked Bruno the dog" in text and "lunch with Kishan" in text
    assert "new laptop" not in text                            # unrelated and outside the scope


def test_fact_of_another_entity_joins_by_meaning(pets):
    text = recall(pets, "Remind me what breed my dog is", day(10))
    assert "Related details" in text and "Bruno breed: golden retriever" in text
    assert "Kishan birthday" not in text


def test_faded_events_are_not_found_by_meaning(store):
    store.add_event("I walked Bruno the dog in the park", ["Bruno"], 1, day(0))
    store.add_event("I bought a new laptop for work", [], 9, day(0))
    assert store.sweep(day(60))                                # the dog walk is forgotten by day 60
    assert "walked Bruno" not in recall(store, "How is my pup doing?", day(60))


def test_other_graph_finds_nothing(pets, other):
    assert other.similar_events(embed.query("How is my pup doing?")) == {}


def test_backfill_gives_old_nodes_embeddings(store, monkeypatch):
    monkeypatch.setattr(config, "VECTOR_SEARCH", False)       # written as before Phase 13: no embeddings
    store.add_event("I walked Bruno the dog in the park", ["Bruno"], 3, day(0))
    store.set_attribute("Bruno", "breed", "golden retriever", day(0))
    store.set_summary("Bruno", "Bruno is my dog.", day(0), event_count=1)
    assert store.similar_events(embed.query("my pup")) == {}
    assert store.backfill_embeddings() == 3
    assert store.backfill_embeddings() == 0                    # nothing left to do
    assert len(store.similar_events(embed.query("my pup"))) == 1
    assert store.similar_attributes(embed.query("dog breed"))[0]["value"] == "golden retriever"
