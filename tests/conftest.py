"""Shared test setup. pytest loads this file by itself; tests just name the fixtures they want.

Any test that uses `store` or `other` is skipped when Neo4j is not reachable.
"""

from datetime import datetime, timedelta

import pytest
from neo4j import GraphDatabase

from memo import config
from memo.store import MemoryStore

# Tests never send traces to Langfuse (tests/test_tracing.py checks the tracing code itself).
config.TRACING_ENABLED = False

TEST_GRAPH = "test_store"
OTHER_GRAPH = "test_store_other"
START = datetime(2026, 1, 1)


def day(n: float) -> datetime:
    return START + timedelta(days=n)


def _neo4j_up() -> bool:
    try:
        with GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD)) as d:
            d.verify_connectivity()
        return True
    except Exception:  # noqa: BLE001
        return False


_neo4j_state = {}


def neo4j_up() -> bool:
    """Checked once, and only when a test needs the database (so database-free tests never connect)."""
    if "up" not in _neo4j_state:
        _neo4j_state["up"] = _neo4j_up()
    return _neo4j_state["up"]


@pytest.fixture
def store():
    if not neo4j_up():
        pytest.skip("Neo4j is not reachable (start it in Neo4j Desktop)")
    s = MemoryStore(TEST_GRAPH)
    s.clear()
    s.add_entity("me")
    yield s
    s.clear()
    assert s.stats()["nodes"] == 0  # the test graph is left empty
    s.close()


@pytest.fixture
def groq_llm():
    """The REAL Groq API (never a fake). Answers are cached in cache/llm/, so a re-run replays the original
    API answers instead of paying again. Skipped when no key is set in .env."""
    if not config.GROQ_API_KEY:
        pytest.skip(f"no GROQ_API_KEY in {config.ENV_FILE}")
    from memo.llm import GroqLLM
    return GroqLLM()


@pytest.fixture
def other():
    if not neo4j_up():
        pytest.skip("Neo4j is not reachable (start it in Neo4j Desktop)")
    s = MemoryStore(OTHER_GRAPH)
    yield s
    s.clear()
    s.close()
