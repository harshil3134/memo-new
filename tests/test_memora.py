"""Tests for memo/bench/memora.py (Phase 8).

- Loading and scoring: Memora's real data files (skipped if third_party/Memora is missing), no database, no LLM.
- A small end-to-end run: the REAL Groq model + Neo4j on the first sessions of one persona (skipped otherwise).
"""

import pytest

from memo import config
from memo.bench.memora import fama_score, load_questions, load_sessions, persona_dir, run_persona, session_messages

PDIR = persona_dir("weekly", "academic_researcher")
needs_data = pytest.mark.skipif(not PDIR.exists(), reason=f"Memora data not found at {PDIR}")


@pytest.mark.parametrize("p_ok, p_n, f_ok, f_n, expected", [
    (5, 5, 2, 2, 1.0),            # everything right
    (4, 5, 0, 0, 0.8),            # no forgetting questions: FAMA = MPA
    (5, 5, 0, 5, 0.5),            # all remembered, nothing forgotten: 1 - 0.5 * 1
    (1, 5, 0, 5, 0.0),            # clipped at 0
    (0, 0, 0, 0, 0.0)])
def test_fama_matches_memora_formula(p_ok, p_n, f_ok, f_n, expected):
    assert fama_score(p_ok, p_n, f_ok, f_n) == pytest.approx(expected)


@needs_data
def test_sessions_load_in_order():
    sessions = load_sessions(PDIR)
    assert len(sessions) == 158
    assert [s["session_id"] for s in sessions] == sorted(s["session_id"] for s in sessions)
    assert len(load_sessions(PDIR, max_sessions=3)) == 3


@needs_data
def test_user_turns_get_assistant_context_and_ordered_times():
    session = load_sessions(PDIR, 1)[0]
    msgs = session_messages(session, context_chars=40)
    users = [t for t in session["conversation"] if t["speaker"] != "ai_agent"]
    assert len(msgs) == len(users)
    assert msgs[0][1].startswith("[the assistant had said: ")
    assert msgs[0][1].endswith(" ".join(users[0]["message"].split()))
    assert [t for t, _ in msgs] == sorted(t for t, _ in msgs)
    assert msgs[0][0].date().isoformat() == session["date"]


@needs_data
def test_questions_are_flattened_with_their_sub_questions():
    questions = load_questions(PDIR)
    assert len(questions) == 15
    assert {q["task"] for q in questions} == {"Remembering", "Reasoning", "Recommending"}
    q = questions[0]
    assert q["evals"] and {e["type"] for e in q["evals"]} <= {"memory_presence", "forgetting_absence"}
    assert all(e["expected"] in ("yes", "no") for e in q["evals"])


@needs_data
def test_real_small_run_end_to_end(store, groq_llm, tmp_path, monkeypatch):
    """First 3 sessions + 1 question, forgetting on. Checks the pipeline, not the score."""
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    report = run_persona("weekly", "academic_researcher", True, groq_llm, max_sessions=3, question_limit=1,
                         log=lambda *a: None)
    assert report["ingest"]["messages"] > 0 and report["ingest"]["message_errors"] == 0
    assert report["store"]["nodes"] > 1
    overall = report["scores"]["overall"]
    assert overall["questions"] == 1 and 0 <= overall["fama"] <= 100
    result = report["results"][0]
    assert result["answer"] and result["judged"] and all(j["answer"] in ("yes", "no") for j in result["judged"])
    assert (tmp_path / "memora").exists()
    # clean up the benchmark graph
    from memo.store import MemoryStore
    with MemoryStore(report["graph_id"]) as s:
        s.clear()
