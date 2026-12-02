"""Tests for memo/bench/golden.py (Phase 11): the test-set file loads and is consistent. No database, no LLM."""

import json

import pytest

from memo import config
from memo.bench.golden import load_golden, user_turns


def test_golden_set_loads_and_is_consistent():
    scenarios = load_golden()
    questions = [q for sc in scenarios for q in sc["questions"]]
    assert len(scenarios) >= 4 and len(questions) >= 10
    for sc in scenarios:
        first_message = sc["messages"][0]["when"]
        assert all(q["when"] > first_message for q in sc["questions"])


def test_wrong_expected_value_is_reported(tmp_path):
    data = json.loads(config.EVAL_SET.read_text())
    data["scenarios"][0]["questions"][0]["checks"][0]["expected"] = "no"   # a presence check must expect "yes"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="should expect 'yes'"):
        load_golden(path)


def test_user_turns_carry_the_assistant_reply_and_respect_time_windows():
    sc = next(s for s in load_golden() if s["id"] == "s1_people_changes")
    turns = user_turns(sc)
    users = [m for m in sc["messages"] if m["speaker"] == "user"]
    assert len(turns) == len(users) and turns[0][1] == "hey"          # the first message has no reply before it
    assert turns[1][1].startswith("[the assistant had said: Hey! How's it going?] not bad")
    assert all("\n" not in text for _, text in turns)                  # paragraphs stay one message
    q = sc["questions"][0]["when"]
    assert user_turns(sc, until=q) == turns and user_turns(sc, after=q) == []
