"""LLM clients that return JSON (Phase 4).

    llm = make_llm()                                   # Groq or Ollama, from config.LLM_PROVIDER
    answer = llm.chat_json(system="...", user="...", schema={...})   # -> dict

- `schema` is a JSON schema and the model's answer is forced into that shape:
  Groq uses "structured outputs" in strict mode, Ollama turns the schema into a grammar.
  For Groq strict mode every object in the schema must list all its properties in "required" and set
  "additionalProperties": false.
- Temperature 0 and a fixed seed, so the same prompt gives (almost always) the same answer.
- Answers are cached on disk (config.LLM_CACHE_DIR), keyed by a hash of provider + model + prompt + schema +
  options. Re-running a demo or benchmark costs nothing, and changing the prompt automatically misses the cache.

Anything with the same `chat_json` method can be used instead (tests use a fake that returns fixed JSON).
"""

import hashlib
import json
import time
from pathlib import Path

import requests

from memo import config


class LLMError(RuntimeError):
    """The model could not be reached or did not return a JSON object."""


class LLMInvalidOutput(LLMError):
    """The model answered, but its answer did not fit the JSON schema (Groq: "Failed to validate JSON").
    It happens now and then with long answers; asking again, or with less input, usually works."""


class CachedLLM:
    """Shared part: the disk cache and JSON checking. Subclasses only implement _call()."""

    provider = "base"

    def __init__(self, model: str, cache_dir: Path | None = None, use_cache: bool | None = None):
        self.model = model
        self.cache_dir = Path(cache_dir or config.LLM_CACHE_DIR)
        self.use_cache = config.LLM_CACHE_ENABLED if use_cache is None else use_cache
        self.calls = 0       # real API / model calls
        self.cache_hits = 0
        self.tokens = 0      # tokens used by real calls (prompt + answer), when the API reports it

    def _options(self) -> dict:
        """Settings that change the answer (part of the cache key)."""
        return {"temperature": config.LLM_TEMPERATURE, "seed": config.LLM_SEED}

    def _call(self, system: str, user: str, schema: dict) -> str:
        """Ask the model once and return its raw text answer."""
        raise NotImplementedError

    def _cache_path(self, system: str, user: str, schema: dict) -> Path:
        key_data = json.dumps({"provider": self.provider, "model": self.model, "system": system, "user": user,
                               "schema": schema, "options": self._options()}, sort_keys=True, ensure_ascii=False)
        return self.cache_dir / f"{hashlib.sha256(key_data.encode()).hexdigest()}.json"

    def chat_json(self, system: str, user: str, schema: dict) -> dict:
        path = self._cache_path(system, user, schema)
        if self.use_cache and path.exists():
            self.cache_hits += 1
            return json.loads(path.read_text())["answer"]

        content = self._call(system, user, schema)
        self.calls += 1
        try:
            answer = json.loads(content)
        except (json.JSONDecodeError, TypeError) as e:
            raise LLMError(f"model did not return valid JSON: {str(content)[:200]!r}") from e
        if not isinstance(answer, dict):
            raise LLMError(f"model returned {type(answer).__name__}, expected a JSON object")

        if self.use_cache:  # only good answers are cached
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"provider": self.provider, "model": self.model, "answer": answer},
                                       ensure_ascii=False, indent=1))
        return answer


class GroqLLM(CachedLLM):
    """Groq cloud API (OpenAI-style chat completions) with strict structured outputs."""

    provider = "groq"

    def __init__(self, model: str | None = None, api_key: str | None = None, **kwargs):
        """api_key: use only this key. Default: every key in config.GROQ_API_KEYS, switching to the next one when
        a key hits its rate limit for a long time (e.g. the daily limit) or is rejected."""
        super().__init__(model or config.GROQ_MODEL, **kwargs)
        self.api_keys = [api_key] if api_key is not None else list(config.GROQ_API_KEYS)
        self.key_index = 0  # which key is in use (0 = the first)

    @property
    def api_key(self) -> str:
        return self.api_keys[self.key_index] if self.key_index < len(self.api_keys) else ""

    def _next_key(self) -> bool:
        """Switch to the next key. False if there is none left."""
        if self.key_index + 1 < len(self.api_keys):
            self.key_index += 1
            return True
        return False

    def _options(self) -> dict:
        return {**super()._options(), "reasoning_effort": config.GROQ_REASONING_EFFORT}

    def _call(self, system: str, user: str, schema: dict) -> str:
        if not self.api_key:
            raise LLMError(f"GROQ_API_KEY is not set. Put  GROQ_API_KEY=gsk_...  in {config.ENV_FILE}")
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": config.LLM_TEMPERATURE,
            "seed": config.LLM_SEED,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "answer", "strict": True, "schema": schema}},
        }
        if config.GROQ_REASONING_EFFORT and self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = config.GROQ_REASONING_EFFORT
        attempt = 0
        while True:
            try:
                resp = requests.post(f"{config.GROQ_URL}/chat/completions", json=body, timeout=config.LLM_TIMEOUT,
                                     headers={"Authorization": f"Bearer {self.api_key}"})
            except requests.RequestException as e:
                raise LLMError(f"Groq call failed ({type(e).__name__}: {e})") from e
            if resp.status_code == 200:
                try:
                    data = resp.json()
                    self.tokens += data.get("usage", {}).get("total_tokens", 0)
                    return data["choices"][0]["message"]["content"]
                except (ValueError, KeyError, IndexError) as e:
                    raise LLMError(f"unexpected Groq response: {resp.text[:300]}") from e

            key_no = self.key_index + 1
            message = _error_message(resp)
            # This key can't be used now (daily limit / wrong key / restricted account): try the next key.
            wait = _retry_after(resp, default=2 ** attempt)
            # A per-minute limit clears within a minute: wait for it. Only a long wait (the daily limit) makes the
            # key unusable for now.
            per_minute = resp.status_code == 429 and "per minute" in message.lower()
            max_wait = config.LLM_MAX_WAIT_PER_MINUTE if per_minute else config.LLM_MAX_WAIT
            key_unusable = (resp.status_code in (401, 403)
                            or (resp.status_code == 400 and "restricted" in message)
                            or (resp.status_code == 429 and wait > max_wait))
            if key_unusable:
                if self._next_key():
                    attempt = 0
                    continue
                if resp.status_code == 401:
                    raise LLMError(f"Groq rejected API key {key_no} (HTTP 401). Check the keys in {config.ENV_FILE}.")
                if resp.status_code == 429:
                    raise LLMError(f"Groq rate limit on every key, try again in {wait / 60:.0f} min "
                                   f"(HTTP 429): {message}")
                raise LLMError(f"Groq returned HTTP {resp.status_code} for key {key_no}: {message}")
            # The request is bigger than the per-minute cap: retrying can't help, but a smaller input can.
            if resp.status_code == 413:
                raise LLMInvalidOutput(f"Groq: request too large for the per-minute limit (HTTP 413): {message}")
            # The model's answer did not fit the schema: ask once more, then give up (the caller may split the input).
            if resp.status_code == 400 and "validate json" in message.lower():
                if attempt < 1:
                    attempt += 1
                    continue
                raise LLMInvalidOutput(f"Groq: the model's answer did not fit the schema twice: {message}")
            # A short rate limit or a server error: wait a little and try the same key again.
            if (resp.status_code == 429 or resp.status_code >= 500) and attempt < config.LLM_MAX_RETRIES:
                time.sleep(wait)
                attempt += 1
                continue
            raise LLMError(f"Groq returned HTTP {resp.status_code}: {message}")



def _retry_after(resp, default: float) -> float:
    """Seconds the API asks us to wait (the retry-after header), or `default`."""
    try:
        return float(resp.headers.get("retry-after", default))
    except (TypeError, ValueError):
        return default


def _error_message(resp) -> str:
    try:
        return resp.json()["error"]["message"][:300]
    except (ValueError, KeyError, TypeError):
        return resp.text[:300]


class OllamaLLM(CachedLLM):
    """Local model through Ollama's /api/chat (start it with: ollama serve)."""

    provider = "ollama"

    def __init__(self, model: str | None = None, **kwargs):
        super().__init__(model or config.OLLAMA_MODEL, **kwargs)

    def _options(self) -> dict:
        return {**super()._options(), "num_ctx": config.OLLAMA_NUM_CTX}

    def _call(self, system: str, user: str, schema: dict) -> str:
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "format": schema,
            "stream": False,
            "options": self._options(),
        }
        try:
            resp = requests.post(f"{config.OLLAMA_URL}/api/chat", json=body, timeout=config.LLM_TIMEOUT)
            resp.raise_for_status()
            return resp.json()["message"]["content"]
        except (requests.RequestException, KeyError, ValueError) as e:
            raise LLMError(f"Ollama call failed ({type(e).__name__}: {e}). Is `ollama serve` running?") from e


def make_llm(**kwargs) -> CachedLLM:
    """The LLM chosen by config.LLM_PROVIDER."""
    if config.LLM_PROVIDER == "groq":
        return GroqLLM(**kwargs)
    if config.LLM_PROVIDER == "ollama":
        return OllamaLLM(**kwargs)
    raise ValueError(f'LLM_PROVIDER must be "groq" or "ollama", got {config.LLM_PROVIDER!r}')
