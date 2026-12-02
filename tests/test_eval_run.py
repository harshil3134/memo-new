"""Tests for memo/bench/eval_run.py (Phase 11): the parts that need no Langfuse, Neo4j or LLM."""

from memo.bench.eval_run import SYSTEM_STEPS, _tokens, dataset_items
from memo.bench.golden import load_golden


def test_one_dataset_item_per_question_with_stable_ids():
    scenarios = load_golden()
    items = dataset_items(scenarios, "v0")
    assert len(items) == sum(len(sc["questions"]) for sc in scenarios)
    assert len({it["id"] for it in items}) == len(items) and items[0]["id"].startswith("memo-golden-v0-")
    first = items[0]
    assert set(first["input"]) == {"scenario", "question", "asked_at"}          # what the system gets
    assert {"reference_answer", "recall_contains", "checks"} == set(first["expected_output"])
    assert first["metadata"]["area"] and first["metadata"]["question_id"]


def test_tokens_count_cached_replays_and_separate_system_steps():
    usage = {"extract-memories": {"calls": 1, "cache_hits": 2, "spent": 4000, "replayed": 8000},
             "generate-reply": {"calls": 3, "cache_hits": 0, "spent": 1500, "replayed": 0},
             "llm-call": {"calls": 1, "cache_hits": 0, "spent": 50, "replayed": 0}}
    tokens = _tokens(usage)
    assert tokens["tokens_extract_memories"] == 12000 and tokens["tokens_generate_reply"] == 1500
    assert tokens["tokens_system"] == 13500 and "llm-call" not in SYSTEM_STEPS
