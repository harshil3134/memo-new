"""Tracing with Langfuse (Phase 10): see every LLM call, its tokens, cost and reasoning, grouped per unit of work.

    from memo import tracing
    with tracing.observe("chat-turn", input=message) as turn:      # the first observation starts a trace
        ...                                                        # anything traced inside nests under it
        turn.update(output=reply)
    tracing.flush()                                                # scripts: send what is left before exiting

What becomes a trace (one unit of work each):
    chat-turn                 one chat message: read-message-batch -> extract-memories, recall-memories,
                              generate-reply. All turns of one chat share a session.
    skip-ahead                the chat app's clock buttons: consolidate-memories -> summarize-faded-events
    ingest-memora-day         one benchmark day: read-message-batch -> extract-memories (per batch)
    answer-memora-question    one benchmark question: recall-memories, answer-question, judge-answer (x checks),
                              plus FAMA / presence / forgetting scores. One benchmark run = one session.

Every LLM call is a `generation` (memo/llm.py) with the exact prompt the model saw, its answer, its reasoning,
token usage split into non-overlapping buckets (input / input_cached_tokens / output / output_reasoning_tokens)
and the cost from config.LLM_PRICES. Answers replayed from the disk cache are traced too (metadata cache_hit,
zero usage, the original usage under metadata cached_usage), so a trace always shows what the model saw.

Tracing is off when config.TRACING_ENABLED is False or the Langfuse keys are missing from .env; then every
function here does nothing. Tests switch it off (tests/conftest.py).
"""

import os
import subprocess
from contextlib import contextmanager, nullcontext

from memo import config

_client = None
_client_failed = False


def enabled() -> bool:
    return bool(config.TRACING_ENABLED and config.LANGFUSE_PUBLIC_KEY and config.LANGFUSE_SECRET_KEY)


def client():
    """The Langfuse client, created on first use (None when tracing is off or could not start)."""
    global _client, _client_failed
    if _client is None and not _client_failed and enabled():
        try:
            os.environ.setdefault("OTEL_SERVICE_NAME", "memo-new")
            from langfuse import Langfuse
            _client = Langfuse(public_key=config.LANGFUSE_PUBLIC_KEY, secret_key=config.LANGFUSE_SECRET_KEY,
                               base_url=config.LANGFUSE_BASE_URL, environment=config.TRACING_ENVIRONMENT,
                               release=code_version())
        except Exception as e:  # noqa: BLE001  tracing must never stop the app
            _client_failed = True
            print(f"[tracing] Langfuse could not start, continuing without tracing: {e}")
    return _client


def code_version() -> str:
    """The git commit the code runs at, "+changes" when files were edited since: Langfuse's `release`, so runs
    of different prompt / code versions can be told apart and compared."""
    try:
        run = lambda *a: subprocess.run(["git", *a], cwd=config.PROJECT_ROOT, capture_output=True, text=True,
                                        timeout=5).stdout.strip()
        commit = run("rev-parse", "--short", "HEAD")
        return f"{commit}+changes" if run("status", "--porcelain", "--untracked-files=no") else commit
    except (OSError, subprocess.SubprocessError):
        return "unknown"


class _NoObservation:
    """Stands in for an observation when tracing is off: every method does nothing."""
    id = None
    trace_id = None

    def update(self, **_):
        return self

    def score_trace(self, **_):
        return None


@contextmanager
def observe(name: str, as_type: str = "span", **fields):
    """Start an observation and make it the current one, so observations started inside nest under it.
    `fields`: input, output, metadata, model, model_parameters, usage_details, cost_details, level, ..."""
    c = client()
    if c is None:
        yield _NoObservation()
        return
    with c.start_as_current_observation(name=name, as_type=as_type, **fields) as obs:
        yield obs


def attributes(**fields):
    """Attributes for every observation started inside: session_id, user_id, tags, metadata, version."""
    if client() is None:
        return nullcontext()
    from langfuse import propagate_attributes
    return propagate_attributes(**fields)


def flush() -> None:
    if _client is not None:
        _client.flush()


def usage_and_cost(model: str, usage: dict | None) -> tuple[dict | None, dict | None]:
    """OpenAI-style usage (prompt/completion counts that INCLUDE cached/reasoning tokens) -> Langfuse buckets that
    do not overlap, and their cost in USD from config.LLM_PRICES (None when the price is unknown)."""
    if not usage:
        return None, None
    prompt = usage.get("prompt_tokens", 0) or 0
    completion = usage.get("completion_tokens", 0) or 0
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
    reasoning = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0) or 0
    buckets = {"input": prompt - cached, "input_cached_tokens": cached,
               "output": completion - reasoning, "output_reasoning_tokens": reasoning}
    buckets = {k: v for k, v in buckets.items() if v or k in ("input", "output")}
    price = config.LLM_PRICES.get(model)
    if not price:
        return buckets, None
    per_input, per_cached, per_output = (p / 1_000_000 for p in price)
    cost = {"input": buckets["input"] * per_input, "output": buckets["output"] * per_output}
    if cached:
        cost["input_cached_tokens"] = cached * per_cached
    if reasoning:
        cost["output_reasoning_tokens"] = reasoning * per_output  # reasoning is billed as output
    return buckets, cost
