"""Tests for memo/chat.py (Phase 9): the logic behind chat_app.py.

- Graph picture and tables: Neo4j, no LLM.
- A chat turn and moving the clock: the REAL Groq model + Neo4j (skipped otherwise).
"""

from memo import config
from memo.chat import advance, build_answer_prompt, chat_turn, graph_dot, memory_rows
from tests.conftest import day


def test_answer_prompt_has_only_recent_turns():
    history = [{"role": "user" if i % 2 == 0 else "assistant", "text": f"turn {i}"} for i in range(20)]
    prompt = build_answer_prompt("where is Riya?", "Facts:\n- Riya lives in Pune", history)
    assert f"turn {20 - config.CHAT_CONTEXT_TURNS}" in prompt and f"turn {19 - config.CHAT_CONTEXT_TURNS}" not in prompt
    assert prompt.endswith("LATEST MESSAGE: where is Riya?") and "Riya lives in Pune" in prompt


def test_graph_dot_draws_entities_relations_and_events(store):
    store.add_relation("Riya", "relative_of", "me", day(0), subject_kind="person", role="cousin")
    store.set_attribute("Riya", "job", 'says "hi"', day(0), kind="person")
    store.add_event("Riya and I went hiking", ["me", "Riya"], 4, day(0))
    dot = graph_dot(store, day(1))
    assert dot.startswith("digraph memory {") and dot.endswith("}")
    assert '"riya" -> "me"' in dot and "relative_of\\n{cousin}" in dot
    assert "job: says 'hi'" in dot          # quotes in values cannot break the DOT text
    assert "Riya and I went hiking" in dot and dot.count("ev0 ->") == 2


def test_memory_rows_strongest_first(store):
    store.add_event("small errand", ["me"], 2, day(0))
    store.add_event("my wedding", ["me"], 10, day(0))
    rows = memory_rows(store, day(5))
    assert [r["text"] for r in rows] == ["my wedding", "small errand"]
    assert rows[0]["feel"] == "permanent" and rows[0]["fades"] == "never"
    assert 0 < rows[1]["retention"] < 1


def test_real_chat_turn_saves_then_answers_from_memory(store, groq_llm):
    first = chat_turn(store, "My sister Asha just moved to Pune for a new job.", day(0), groq_llm, [])
    assert first["reply"] and not first["saved"].get("error")
    assert any("Asha" in line for line in first["saved"].get("entities", []))
    history = [{"role": "user", "text": "My sister Asha just moved to Pune for a new job."},
               {"role": "assistant", "text": first["reply"]}]
    second = chat_turn(store, "Where does Asha live now?", day(3), groq_llm, history)
    assert "Pune" in second["memory"]          # recall found it...
    assert "pune" in second["reply"].lower()   # ...and the reply used it


def test_real_advance_summarizes_and_deletes_faded(store, groq_llm):
    store.add_relation("Kishan", "friend_of", "me", day(0), subject_kind="person")
    store.add_event("Kishan helped me carry a sofa", ["me", "Kishan"], 2, day(0))
    assert advance(store, day(5), groq_llm) == {}   # still remembered
    report = advance(store, day(30), groq_llm)
    assert len(report["faded and deleted"]) == 1 and "sofa" in report["faded and deleted"][0]
    assert any(line.startswith("Kishan:") for line in report["new summaries"])
    assert store.events(status="all") == []
