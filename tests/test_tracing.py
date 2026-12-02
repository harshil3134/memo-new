"""Tests for memo/tracing.py (Phase 10). No network: tracing is switched off in conftest.py."""

import pytest

from memo import config, tracing


def test_usage_buckets_do_not_overlap_and_cost_uses_prices(monkeypatch):
    monkeypatch.setitem(config.LLM_PRICES, "m", (1.0, 0.5, 2.0))   # USD per 1M tokens
    usage = {"prompt_tokens": 1000, "completion_tokens": 300, "total_tokens": 1300,
             "prompt_tokens_details": {"cached_tokens": 400},
             "completion_tokens_details": {"reasoning_tokens": 200}}
    buckets, cost = tracing.usage_and_cost("m", usage)
    assert buckets == {"input": 600, "input_cached_tokens": 400, "output": 100, "output_reasoning_tokens": 200}
    assert sum(buckets.values()) == usage["total_tokens"]          # every token counted exactly once
    assert cost["input"] == pytest.approx(600e-6) and cost["input_cached_tokens"] == pytest.approx(200e-6)
    assert cost["output"] == pytest.approx(200e-6) and cost["output_reasoning_tokens"] == pytest.approx(400e-6)


def test_groq_style_usage_without_details_and_unknown_price():
    buckets, cost = tracing.usage_and_cost("not-priced", {"prompt_tokens": 162, "completion_tokens": 136})
    assert buckets == {"input": 162, "output": 136} and cost is None
    assert tracing.usage_and_cost("not-priced", None) == (None, None)


def test_tracing_off_does_nothing():
    assert not tracing.enabled() and tracing.client() is None
    with tracing.attributes(session_id="s"), tracing.observe("x", input="hi") as obs:
        assert obs.update(output="ok") is obs and obs.score_trace(name="s", value=1) is None
    tracing.flush()
