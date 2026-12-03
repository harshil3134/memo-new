"""Tests for memo/conversation.py and the raw-conversation recall (Phase 12). No LLM; Neo4j for the store parts."""

from datetime import timedelta

from conftest import day
from memo.conversation import new_session_starts, pack_sessions, split_sessions

T = day(0)


def at(minutes: int, text: str = "x") -> tuple:
    return (T + timedelta(minutes=minutes), text)


def test_messages_close_in_time_are_one_conversation():
    msgs = [at(0), at(1), at(5), at(100), at(101), at(600)]
    assert [len(s) for s in split_sessions(msgs)] == [3, 2, 1]
    assert new_session_starts([m[0] for m in msgs]) == {3, 5}


def test_batches_are_made_of_whole_conversations():
    sessions = [[1, 2, 3], [4, 5], [6, 7, 8, 9], [10]]
    assert pack_sessions(sessions, size=5) == [[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]]
    assert pack_sessions([[1, 2], list(range(3, 10))], size=3) == [[1, 2], [3, 4, 5], [6, 7, 8], [9]]


def test_raw_messages_are_kept_in_order(store):
    store.add_message("first", T)
    store.add_message("second, same minute", T)
    store.add_message("  later   one ", T + timedelta(days=1))
    assert [m["text"] for m in store.messages()] == ["first", "second, same minute", "later one"]


def test_document_question_gets_the_whole_dictation_and_later_changes(store):
    from memo.recall import document_conversations, recall
    for minute, text in [(0, "I need help organizing my meeting notes."),
                         (1, "The meeting was about the pilot cost reduction review for Biotech North America."),
                         (2, "The agenda was: review spending, plan next steps."),
                         (3, "Action items: Sarah models the savings."),
                         (300, "I watched a movie with Riya."),
                         (3000, "Remove 'plan next steps' from the Pilot Cost Reduction Review Biotech North America notes.")]:
        store.add_message(text, T + timedelta(minutes=minute))
    q = "Write meeting notes for: Pilot Cost-Reduction Review: Biotech North America"
    lines = document_conversations(store, q)
    assert len(lines) == 5 and "The agenda was" in lines[2] and "Remove 'plan next steps'" in lines[4]
    assert not any("movie" in line for line in lines)
    assert document_conversations(store, "Where does Kishan live?") == []
    assert "Action items: Sarah models the savings." in recall(store, q, T + timedelta(days=3))
