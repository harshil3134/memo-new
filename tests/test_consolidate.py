"""Tests for memo/consolidate.py (Phase 5) and the summary parts of memo/store.py.

- Grouping and the prompt: plain Python, no database, no model.
- Store summaries / deleting events: Neo4j (skipped if it is down).
- consolidate(): the REAL Groq model + Neo4j (skipped if no key or Neo4j is down). The model's wording varies,
  so the tests check what must be true (events gone, summary exists and mentions the topic), not exact text.
"""

from conftest import day
from memo import config
from memo.consolidate import build_user_prompt, consolidate, group_by_entity


def ev(text, participants, created=0, importance=2, event_id="x"):
    return {"id": event_id, "text": text, "participants": participants, "created": day(created),
            "importance": importance}


# --- grouping and prompt (no database, no model) ---

def test_shared_event_goes_to_every_person_and_me_only_to_me():
    groups = group_by_entity([ev("movie night", ["Jay", "Kishan", "me"], event_id="a"),
                              ev("package", ["Kishan", "me"], event_id="b"),
                              ev("went for a run", ["me"], event_id="c")])
    assert {name: [e["id"] for e in evs] for name, evs in groups.items()} == {
        "Jay": ["a"], "Kishan": ["a", "b"], "me": ["c"]}


def test_prompt_has_old_summary_dates_and_other_people():
    prompt = build_user_prompt("Kishan", "Kishan is my friend from Valasan.",
                               [ev("Watched a movie", ["Jay", "Kishan", "me"], created=3, importance=5),
                                ev("Kishan helped me deliver a package", ["Kishan", "me"], created=1)])
    assert "EXISTING SUMMARY: Kishan is my friend from Valasan." in prompt
    assert prompt.index("02 January 2026") < prompt.index("04 January 2026")  # oldest first
    assert "importance 5/10: Watched a movie (also with: Jay)" in prompt
    assert "SUMMARY ABOUT: the user's own life" in build_user_prompt("me", None, [ev("ran", ["me"])])


# --- store: summaries and deleting events (Neo4j) ---

def test_one_summary_per_entity_is_rewritten(store):
    store.add_entity("Kishan", "person")
    store.set_summary("Kishan", "first text", day(10), event_count=2)
    store.set_summary("kishan", "second   text", day(20), event_count=5)
    assert store.get_summary("Kishan") == {"text": "second text", "updated": day(20), "event_count": 5}
    assert store.stats()["summaries"] == 1
    assert store.summaries() == [{"name": "Kishan", "text": "second text", "updated": day(20), "event_count": 5}]


def test_delete_events_removes_only_those(store):
    a = store.add_event("pen from Jay", ["Jay"], 2, day(0))
    b = store.add_event("coffee with Jay", ["Jay"], 2, day(1))
    assert store.delete_events([a, "unknown1"]) == 1
    assert [e["id"] for e in store.events()] == [b]
    assert store.get_entity("Jay") is not None  # people are never deleted
    assert store.delete_events([]) == 0


def test_summaries_are_per_graph(store, other):
    store.add_entity("Kishan", "person")
    store.set_summary("Kishan", "text", day(0), event_count=1)
    other.add_entity("Kishan", "person")
    assert other.get_summary("Kishan") is None


# --- consolidate() with the REAL model ---

def add_timeline(s):
    s.add_entity("Kishan", "person")
    s.add_entity("Jay", "person")
    return {
        "package": s.add_event("Kishan helped me deliver a package", ["Kishan"], 2, day(0)),
        "pen": s.add_event("Jay gave me a pen at college", ["Jay"], 2, day(0)),
        "movie": s.add_event("I watched a horror movie with Kishan and Jay, then we had dinner",
                             ["Kishan", "Jay"], 5, day(0)),
        "surgery": s.add_event("I had head surgery when I was 8", [], 10, day(0)),
    }


def test_nothing_faded_means_no_llm_call(store, groq_llm):
    add_timeline(store)
    calls = groq_llm.calls + groq_llm.cache_hits
    r = consolidate(store, day(3), groq_llm)
    assert r.flagged == r.deleted == [] and r.summaries == {}
    assert groq_llm.calls + groq_llm.cache_hits == calls
    assert store.stats()["events"] == 4


def test_faded_events_become_summaries_and_are_deleted(store, groq_llm):
    ids = add_timeline(store)
    r = consolidate(store, day(14), groq_llm)  # package + pen faded (~day 11.5); movie and surgery live

    assert set(r.flagged) == set(r.deleted) == {ids["package"], ids["pen"]}
    assert r.errors == {} and r.kept == []
    assert {e["id"] for e in store.events()} == {ids["movie"], ids["surgery"]}  # nothing live was deleted

    assert "package" in store.get_summary("Kishan")["text"].lower()
    assert "pen" in store.get_summary("Jay")["text"].lower()
    assert store.get_summary("Kishan")["event_count"] == 1
    assert store.get_summary("me") is None  # the surgery never fades


def test_later_consolidation_keeps_the_old_summary(store, groq_llm):
    ids = add_timeline(store)
    consolidate(store, day(14), groq_llm)                 # package -> Kishan's summary
    r = consolidate(store, day(60), groq_llm)            # movie (with Kishan and Jay) fades ~day 46
    assert r.deleted == [ids["movie"]]
    kishan = store.get_summary("Kishan")
    assert "package" in kishan["text"].lower() and "movie" in kishan["text"].lower()
    assert kishan["event_count"] == 2
    assert "movie" in store.get_summary("Jay")["text"].lower()
    assert [e["id"] for e in store.events()] == [ids["surgery"]]


def test_me_only_event_goes_to_my_summary(store, groq_llm):
    store.add_event("I went for a long run by the river", [], 3, day(0))
    consolidate(store, day(30), groq_llm)
    assert "run" in store.get_summary("me")["text"].lower()
    assert store.stats()["events"] == 0


def test_llm_failure_keeps_the_events(store, tmp_path):
    """A real call with a key that does not exist: no summary is written and no memory is lost."""
    from memo.llm import GroqLLM
    ids = add_timeline(store)
    r = consolidate(store, day(14), GroqLLM(api_key="gsk_this_key_does_not_exist", cache_dir=tmp_path))
    assert set(r.kept) == {ids["package"], ids["pen"]} and r.deleted == []
    assert set(r.errors) == {"Kishan", "Jay"}
    assert store.stats()["events"] == 4 and store.stats()["summaries"] == 0


def test_forgetting_off_means_nothing_is_summarized(store, groq_llm, monkeypatch):
    add_timeline(store)
    monkeypatch.setattr(config, "FORGETTING_ENABLED", False)
    r = consolidate(store, day(365), groq_llm)
    assert r.deleted == [] and store.stats()["events"] == 4
