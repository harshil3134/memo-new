"""Tests for memo/llm.py against the REAL APIs. No simulated responses.

Groq tests need GROQ_API_KEY in .env (otherwise skipped). The Ollama test needs `ollama serve` (otherwise skipped).
Tests that check the cache use a temporary cache folder, so they make a real call each run (a few tokens).
"""

import pytest
import requests

from memo import config
from memo.llm import GroqLLM, LLMError, OllamaLLM, make_llm

SCHEMA = {"type": "object",
          "properties": {"city": {"type": "string"}, "country": {"type": "string"}},
          "required": ["city", "country"], "additionalProperties": False}
SYSTEM = "Answer in JSON."
QUESTION = "What is the capital of France? Give the city and the country."


def _ollama_up() -> bool:
    try:
        return requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=2).ok
    except requests.RequestException:
        return False


def test_groq_answer_matches_the_schema(groq_llm, tmp_path):
    llm = GroqLLM(cache_dir=tmp_path)
    answer = llm.chat_json(SYSTEM, QUESTION, SCHEMA)
    assert set(answer) == {"city", "country"}
    assert answer["city"].lower() == "paris"
    assert llm.calls == 1


def test_groq_second_ask_comes_from_cache(groq_llm, tmp_path):
    llm = GroqLLM(cache_dir=tmp_path)
    first = llm.chat_json(SYSTEM, QUESTION, SCHEMA)
    assert llm.chat_json(SYSTEM, QUESTION, SCHEMA) == first
    assert (llm.calls, llm.cache_hits) == (1, 1)
    again = GroqLLM(cache_dir=tmp_path)  # a new client (like a restart) reads the same cache
    assert again.chat_json(SYSTEM, QUESTION, SCHEMA) == first and again.calls == 0


def test_groq_cache_can_be_switched_off(groq_llm, tmp_path):
    llm = GroqLLM(cache_dir=tmp_path, use_cache=False)
    llm.chat_json(SYSTEM, QUESTION, SCHEMA)
    assert llm.calls == 1 and list(tmp_path.iterdir()) == []


def test_groq_wrong_key_is_rejected(tmp_path):
    """A real call with a key that does not exist: Groq answers 401."""
    with pytest.raises(LLMError, match="401"):
        GroqLLM(api_key="gsk_this_key_does_not_exist", cache_dir=tmp_path).chat_json(SYSTEM, QUESTION, SCHEMA)


def test_groq_missing_key_says_where_to_put_it(tmp_path):
    with pytest.raises(LLMError, match=".env"):
        GroqLLM(api_key="", cache_dir=tmp_path).chat_json(SYSTEM, QUESTION, SCHEMA)


@pytest.mark.skipif(not _ollama_up(), reason="Ollama is not running (`ollama serve`)")
def test_ollama_answer_matches_the_schema(tmp_path):
    answer = OllamaLLM(cache_dir=tmp_path).chat_json(SYSTEM, QUESTION, SCHEMA)
    assert answer["city"].lower() == "paris"


def test_make_llm_follows_config(monkeypatch):
    monkeypatch.setattr(config, "LLM_PROVIDER", "groq")
    assert isinstance(make_llm(), GroqLLM)
    monkeypatch.setattr(config, "LLM_PROVIDER", "ollama")
    assert isinstance(make_llm(), OllamaLLM)
    monkeypatch.setattr(config, "LLM_PROVIDER", "openai")
    with pytest.raises(ValueError):
        make_llm()


# --- FallbackLLM (chat app): real API calls only ---

def test_fallback_answers_and_says_which_model(groq_llm):
    from memo.llm import FallbackLLM, GroqLLM
    llm = FallbackLLM(groq_llm, GroqLLM(model=config.GROQ_FALLBACK_MODEL))
    answer = llm.chat_json("Answer in JSON.", "What is 2 + 3? Give the number as a word.",
                           {"type": "object", "properties": {"answer": {"type": "string"}},
                            "required": ["answer"], "additionalProperties": False})
    assert "five" in answer["answer"].lower()
    assert llm.last_model in (config.GROQ_MODEL, config.GROQ_FALLBACK_MODEL)


def test_fallback_does_not_hide_a_wrong_key(groq_llm):
    """Only a rate limit switches to the backup; a rejected key is a real error."""
    from memo.llm import FallbackLLM, GroqLLM, LLMError
    llm = FallbackLLM(GroqLLM(api_key="gsk_not_a_real_key", use_cache=False),
                      GroqLLM(model=config.GROQ_FALLBACK_MODEL, use_cache=False))
    with pytest.raises(LLMError, match="401"):
        llm.chat_json("Answer in JSON.", "Say hi.", {"type": "object", "properties": {"a": {"type": "string"}},
                                                   "required": ["a"], "additionalProperties": False})
    assert llm.backup.calls == 0
