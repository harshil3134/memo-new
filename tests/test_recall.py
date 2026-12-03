"""Tests for memo/recall.py (Phase 6). No LLM is used by recall.

- Ranking and formatting: plain Python, no database.
- recall() / about(): Neo4j (skipped if it is down).
"""

import pytest

from conftest import day
from memo.decay import Strength
from memo.recall import NOTHING, about, describe_link, feel, rank_events, recall


def ev(text, participants, importance, created=0, event_id=None):
    return {"id": event_id or text, "text": text, "participants": participants + ["me"], "importance": importance,
            "created": day(created), "strength": Strength.new(importance, day(created))}


# --- no database ---

@pytest.mark.parametrize("retention, permanent, word", [(0.9, False, "clear"), (0.45, False, "fading"),
                                                         (0.12, False, "faint"), (1.0, True, "permanent")])
def test_feel(retention, permanent, word):
    assert feel(retention, permanent) == word


def test_describe_link_current_and_past():
    link = {"subject": "Kishan", "type": "works_at", "role": "CTO", "object": "Infosys",
            "valid_from": day(36), "valid_to": None, "current": True}
    assert describe_link(link) == "Kishan works at Infosys (role: CTO) [since 2026-02-06]"
    old = {"subject": "Kishan", "type": "lives_in", "role": None, "object": "Valasan",
           "valid_from": day(0), "valid_to": day(20), "current": False}
    assert describe_link(old) == "Kishan lives in Valasan [2026-01-01 to 2026-01-21, no longer true]"
    assert describe_link({**link, "object": "me", "role": None}).startswith("Kishan works at the user")


def test_more_important_ranks_higher():
    ranked = rank_events([ev("package", ["Kishan"], 2), ev("movie night", ["Kishan"], 5)], day(1), {"kishan"}, set())
    assert [e["text"] for _, e in ranked] == ["movie night", "package"]


def test_fresher_ranks_higher_at_same_importance():
    ranked = rank_events([ev("old coffee", ["Kishan"], 3, created=0), ev("new coffee", ["Kishan"], 3, created=9)],
                         day(10), {"kishan"}, set())
    assert ranked[0][1]["text"] == "new coffee"


def test_named_person_beats_neighbour_and_words_add_relevance():
    events = [ev("Jay gave me a pen at college", ["Jay"], 3), ev("Kishan helped with a package", ["Kishan"], 3)]
    ranked = rank_events(events, day(1), {"kishan"}, set())
    assert ranked[0][1]["text"] == "Kishan helped with a package"   # Jay is only a neighbour: 0.5 vs 1.0
    ranked = rank_events(events, day(1), {"kishan"}, {"pen", "college"})
    assert ranked[0][1]["text"] == "Jay gave me a pen at college"   # 0.5 + 2 x 0.5 = 1.5 beats 1.0


def test_permanent_memory_always_has_full_strength():
    ranked = rank_events([ev("head surgery when I was 8", [], 10)], day(3650), {"me"}, set())
    assert ranked[0][0] == pytest.approx(1.0)


# --- with Neo4j ---

@pytest.fixture
def graph(store):
    s = store
    s.add_relation("Kishan", "friend_of", "me", day(0), subject_kind="person")
    s.add_relation("Kishan", "lives_in", "Valasan", day(0), object_kind="place")
    s.add_relation("Kishan", "lives_in", "Ahmedabad", day(20), object_kind="place")
    s.add_relation("Kishan", "works_at", "Infosys", day(20), role="CTO")
    s.add_relation("Kishan", "has_pet", "Ruby", day(0), object_kind="pet")
    s.add_relation("Jay", "sibling_of", "Kishan", day(0), subject_kind="person", role="brother")
    s.set_attribute("Kishan", "birthday", "12 March", day(32))
    s.set_attribute("me", "allergy", "nuts", day(5))
    s.add_entity("Riya", "person")
    ids = {
        "package": s.add_event("Kishan helped me deliver a package", ["Kishan"], 2, day(30)),
        "movie": s.add_event("I watched a horror movie with Kishan, then dinner", ["Kishan"], 5, day(30)),
        "pen": s.add_event("Jay gave me a pen at college", ["Jay"], 2, day(30)),
        "riya": s.add_event("I went to a concert with Riya", ["Riya"], 6, day(30)),
        "surgery": s.add_event("I had head surgery when I was 8", [], 10, day(0)),
    }
    s.set_summary("Kishan", "In early 2026 Kishan often helped me with errands.", day(29), event_count=3)
    return ids


def test_recall_about_a_person(store, graph):
    text = recall(store, "Where does Kishan live now?", day(35))
    assert "Kishan lives in Ahmedabad [since 2026-01-21]" in text
    assert "Kishan lives in Valasan [2026-01-01 to 2026-01-21, no longer true]" in text
    assert "Kishan works at Infosys (role: CTO)" in text
    assert "Kishan birthday: 12 March" in text
    assert "About Kishan: In early 2026 Kishan often helped me with errands." in text
    assert text.index("horror movie") < text.index("deliver a package")   # importance 5 before 2
    assert "pen at college" in text          # Jay is Kishan's brother: a neighbour
    assert "concert with Riya" not in text   # Riya has nothing to do with Kishan
    assert "the user" in text and "Today: 2026-02-05" in text


def test_words_in_the_question_pull_a_memory_up(store, graph):
    text = recall(store, "Did Kishan's brother give me anything at college?", day(35))
    memories = text[text.index("Memories"):]
    assert memories.index("pen at college") < memories.index("deliver a package")


def test_question_about_me_uses_my_facts_and_all_my_memories(store, graph):
    text = recall(store, "Am I allergic to anything?", day(35))
    assert "the user allergy: nuts" in text
    assert "head surgery" in text            # permanent, and every event involves me


def test_k_limits_the_memories(store, graph):
    text = recall(store, "What do you remember about me?", day(35), k=2)
    assert text.count("\n- 2026-") == 2


def test_recall_does_not_revive_anything(store, graph):
    before = {e["id"]: e["strength"] for e in store.events()}
    recall(store, "Tell me about Kishan's package", day(35))
    assert {e["id"]: e["strength"] for e in store.events()} == before


def test_faded_events_are_not_recalled_but_their_summary_is(store, graph):
    store.sweep(day(45))  # package and pen (importance 2) have faded by now
    text = recall(store, "What about Kishan?", day(45))
    assert "deliver a package" not in text and "horror movie" in text
    assert "About Kishan:" in text


def test_memories_feel_weaker_over_time(store, graph):
    assert "then dinner (with: Kishan; clear)" in recall(store, "Kishan?", day(31))
    assert "then dinner (with: Kishan; fading)" in recall(store, "Kishan?", day(50))


def test_unknown_question_in_empty_graph(store):
    store.clear()
    assert recall(store, "Who is Kishan?", day(0)) == NOTHING


def test_about_a_person(store, graph):
    text = about(store, "kishan", day(35))
    assert text.startswith("About Kishan (person). Today: 2026-02-05.")
    assert "Jay sibling of Kishan (role: brother)" in text
    assert "History:\n- Kishan lives in Valasan" in text
    assert "birthday: 12 March" in text
    assert "importance 5, retention" in text
    assert "Older memories (summary of 3 faded events): In early 2026" in text


def test_about_me_shows_permanent_memory(store, graph):
    assert "I had head surgery when I was 8 (importance 10, never fades)" in about(store, "me", day(400))


def test_about_unknown(store):
    assert about(store, "Nobody", day(0)) == "Nothing is known about Nobody."


def test_other_graph_recalls_nothing(store, other, graph):
    assert recall(other, "Where does Kishan live?", day(35)) == NOTHING


def test_question_describing_a_document_finds_it(store):
    from memo.recall import document_matches
    name = "Propose faster checkout to reduce cart abandonment"
    store.set_attribute(name, "note", "2026-01-01 00:00: The recipients are the payments team.", day(0))
    store.set_attribute("Kishan", "job", "director", day(0))
    found = document_matches(store, "Write an email about: Propose a faster checkout to reduce cart abandonment.")
    assert [e["name"] for e in found] == [name]
    assert document_matches(store, "What did Kishan say about lunch?") == []
    text = recall(store, "Write an email about: Propose a faster checkout to reduce cart abandonment.", day(1))
    assert "The recipients are the payments team." in text


def test_badly_named_document_is_found_by_what_is_stored_on_it(store):
    from memo.recall import document_matches
    store.set_attribute("Organizing information email", "note",
                        "2026-01-01 00:00: I'm writing to propose a faster checkout to reduce cart abandonment.", day(0))
    store.set_attribute("Kishan", "job", "director at Infosys", day(0))
    found = document_matches(store, "Write an email about: Propose a faster checkout to reduce cart abandonment.")
    assert [e["name"] for e in found] == ["Organizing information email"]
