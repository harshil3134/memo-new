"""Embeddings (Phase 13): text -> 384 numbers, so recall can find memories by meaning ("my pup" ~ "Bruno the dog").

    vec = passage("I walked Bruno the dog")        # for stored memories (events, facts, summaries)
    q = query("How is my pup doing?")             # for questions (with bge's search instruction in front)
    similarity(q, vec)                            # cosine

Cosine values are only comparable within one question (bge-small: related ~0.5-0.8, unrelated ~0.3-0.7, and a
shared name lifts any pair), so recall uses closeness(): where a memory sits between the median and the best
similarity for that question (memo/recall.py).

Local model (fastembed, config.EMBED_MODEL), no API and no cost. Loaded once, on first use. Vectors are
normalised, so cosine = dot product. Neo4j stores them as a list property `embedding` (memo/store.py).
"""

import os

import numpy as np

from memo import config

_model = None


def _get():
    global _model
    if _model is None:
        from fastembed import TextEmbedding  # imported here: only loaded when vector search is used
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        _model = TextEmbedding(config.EMBED_MODEL, cache_dir=str(config.EMBED_CACHE_DIR))
    return _model


def _normalise(vectors) -> list[list[float]]:
    out = []
    for v in vectors:
        v = np.asarray(v, dtype=np.float32)
        out.append((v / (np.linalg.norm(v) or 1.0)).tolist())
    return out


def passages(texts: list[str]) -> list[list[float]]:
    """Vectors for stored texts, in order."""
    return _normalise(_get().passage_embed(list(texts))) if texts else []


def passage(text: str) -> list[float]:
    return passages([text])[0]


QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "  # bge's own retrieval prefix


def query(question: str) -> list[float]:
    """Vector for a question. fastembed does not add bge's instruction by itself, so it is added here."""
    prefix = QUERY_INSTRUCTION if "bge" in config.EMBED_MODEL.lower() else ""
    return _normalise(_get().embed([prefix + question]))[0]


def similarity(a: list[float], b: list[float]) -> float:
    return float(np.dot(a, b))


def closeness(similarities: list[float] | dict) -> dict | list:
    """Similarities for one question -> 0..1: 0 at or below the median (or below config.RECALL_VECTOR_MIN), 1 for
    the best. Keeps the shape: a dict stays a dict (same keys), a list stays a list."""
    values = list(similarities.values()) if isinstance(similarities, dict) else list(similarities)
    if not values:
        return {} if isinstance(similarities, dict) else []
    low, high = float(np.median(values)), max(values)

    def one(s: float) -> float:
        if s < config.RECALL_VECTOR_MIN:
            return 0.0
        if high <= low:  # one memory, or all equally similar
            return 1.0
        return max(0.0, (s - low) / (high - low))
    if isinstance(similarities, dict):
        return {k: one(v) for k, v in similarities.items()}
    return [one(v) for v in values]
