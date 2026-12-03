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

`name` says what the call is for (extract-memories, generate-reply, judge-answer, ...): every call, also one
replayed from the cache, is traced as a Langfuse generation under that name (memo/tracing.py).
"""

import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path

import requests

from memo import config, tracing


class LLMError(RuntimeError):
    """The model could not be reached or did not return a JSON object."""


class LLMRateLimited(LLMError):
    """Every key is at a long rate limit (e.g. the daily token limit) for this model."""


class LLMInvalidOutput(LLMError):
    """The model answered, but its answer did not fit the JSON schema (Groq: "Failed to validate JSON").
    It happens now and then with long answers; asking again, or with less input, usually works."""


# Groq HTTP 400 messages that mean "the model answered, but the answer was unusable": invalid / unparsable JSON,
# or cut off at the output limit. Asking again or with less input usually works (LLMInvalidOutput).
BAD_OUTPUT_MESSAGES = ("validate json", "failed to generate json", "parsing failed", "max completion tokens",
                       "max_completion_tokens", "does not match the expected schema")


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
        self.last_info = {}  # set by _call: {"usage": OpenAI-style usage dict, "reasoning": str, "key": n}
        # Tokens per call name (extract-memories, generate-reply, ...): "spent" = real calls, "replayed" = what
        # cached answers cost when they were first made. spent + replayed = what the prompts cost.
        self.usage = defaultdict(lambda: {"calls": 0, "cache_hits": 0, "spent": 0, "replayed": 0})
        self.step = "llm-call"  # name of the call in progress (settings can differ per step, e.g. reasoning effort)

    def _options(self) -> dict:
        """Settings that change the answer (part of the cache key)."""
        return {"temperature": config.LLM_TEMPERATURE, "seed": config.LLM_SEED}

    def _call(self, system: str, user: str, schema: dict, strict: bool = True) -> str:
        """Ask the model once and return its raw text answer. Also sets self.last_info (usage, reasoning)."""
        raise NotImplementedError

    def _cache_path(self, system: str, user: str, schema: dict, strict: bool = True) -> Path:
        data = {"provider": self.provider, "model": self.model, "system": system, "user": user,
                "schema": schema, "options": self._options()}
        if not strict:
            data["strict"] = False  # strict answers keep their old cache keys
        key_data = json.dumps(data, sort_keys=True, ensure_ascii=False)
        return self.cache_dir / f"{hashlib.sha256(key_data.encode()).hexdigest()}.json"

    def chat_json(self, system: str, user: str, schema: dict, name: str = "llm-call",
                  metadata: dict | None = None, strict: bool = True) -> dict:
        """Ask for a JSON object shaped like `schema`. `name` and `metadata` label the traced generation.
        strict=False: plain JSON mode (the schema is only described in the prompt), a fallback for an answer that
        strict mode keeps rejecting; the caller must check the answer's shape itself."""
        self.step = name
        path = self._cache_path(system, user, schema, strict)
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        params = {**self._options(), "response_format": "json_schema (strict)" if strict else "json_object"}
        with tracing.observe(name, as_type="generation", model=self.model, input=messages,
                             model_parameters={k: v for k, v in params.items() if v is not None},
                             metadata={"provider": self.provider, **(metadata or {})}) as gen:
            if self.use_cache and path.exists():
                self.cache_hits += 1
                cached = json.loads(path.read_text())
                self.usage[name]["cache_hits"] += 1
                self.usage[name]["replayed"] += (cached.get("usage") or {}).get("total_tokens", 0)
                gen.update(output={"role": "assistant", "content": cached["answer"],
                                   "reasoning": cached.get("reasoning")},
                           usage_details={"input": 0, "output": 0},
                           metadata={"cache_hit": True, "cached_usage": cached.get("usage")})
                return cached["answer"]

            self.last_info = {}
            try:
                content = self._call(system, user, schema, strict)
            except LLMError as e:
                gen.update(level="ERROR", status_message=str(e)[:500], metadata={"cache_hit": False})
                raise
            self.calls += 1
            self.usage[name]["calls"] += 1
            self.usage[name]["spent"] += (self.last_info.get("usage") or {}).get("total_tokens", 0)
            usage, cost = tracing.usage_and_cost(self.model, self.last_info.get("usage"))
            reasoning = self.last_info.get("reasoning")
            gen.update(output={"role": "assistant", "content": content, "reasoning": reasoning},
                       usage_details=usage, cost_details=cost,
                       metadata={"cache_hit": False, "api_key_number": self.last_info.get("key")})
            try:
                answer = json.loads(content)
            except (json.JSONDecodeError, TypeError) as e:
                gen.update(level="ERROR", status_message="model did not return valid JSON")
                raise LLMError(f"model did not return valid JSON: {str(content)[:200]!r}") from e
            if not isinstance(answer, dict):
                gen.update(level="ERROR", status_message=f"model returned {type(answer).__name__}")
                raise LLMError(f"model returned {type(answer).__name__}, expected a JSON object")
            gen.update(output={"role": "assistant", "content": answer, "reasoning": reasoning})

            if self.use_cache:  # only good answers are cached
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps({"provider": self.provider, "model": self.model, "answer": answer,
                                            "usage": self.last_info.get("usage"), "reasoning": reasoning},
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

    def reasoning_effort(self) -> str | None:
        """For the step in progress: config.REASONING_EFFORT_BY_STEP, else config.GROQ_REASONING_EFFORT."""
        return config.REASONING_EFFORT_BY_STEP.get(self.step, config.GROQ_REASONING_EFFORT)

    def _options(self) -> dict:
        return {**super()._options(), "reasoning_effort": self.reasoning_effort()}

    def _call(self, system: str, user: str, schema: dict, strict: bool = True) -> str:
        if not self.api_key:
            raise LLMError(f"GROQ_API_KEY is not set. Put  GROQ_API_KEY=gsk_...  in {config.ENV_FILE}")
        body = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "temperature": config.LLM_TEMPERATURE,
            "seed": config.LLM_SEED,
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "answer", "strict": True, "schema": schema}}
            if strict else {"type": "json_object"},
        }
        if self.reasoning_effort() and self.model.startswith("openai/gpt-oss"):
            body["reasoning_effort"] = self.reasoning_effort()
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
                    usage = data.get("usage", {})
                    self.tokens += usage.get("total_tokens", 0)
                    message = data["choices"][0]["message"]
                    self.last_info = {"usage": {k: v for k, v in usage.items() if not k.endswith("_time")},
                                      "reasoning": message.get("reasoning"), "key": self.key_index + 1}
                    return message["content"]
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
                    raise LLMRateLimited(f"Groq rate limit on every key, try again in {wait / 60:.0f} min "
                                   f"(HTTP 429): {message}")
                raise LLMError(f"Groq returned HTTP {resp.status_code} for key {key_no}: {message}")
            # The request is bigger than the per-minute cap: retrying can't help, but a smaller input can.
            if resp.status_code == 413:
                raise LLMInvalidOutput(f"Groq: request too large for the per-minute limit (HTTP 413): {message}")
            # The model's answer did not fit the schema (or was cut off because it got too long): ask once more,
            # then give up; the caller may split the input (shorter answers fit).
            if resp.status_code == 400 and any(s in message.lower() for s in BAD_OUTPUT_MESSAGES):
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

    def _call(self, system: str, user: str, schema: dict, strict: bool = True) -> str:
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
            data = resp.json()
            prompt, completion = data.get("prompt_eval_count", 0), data.get("eval_count", 0)
            self.tokens += prompt + completion
            self.last_info = {"usage": {"prompt_tokens": prompt, "completion_tokens": completion,
                                        "total_tokens": prompt + completion},
                              "reasoning": data["message"].get("thinking")}
            return data["message"]["content"]
        except (requests.RequestException, KeyError, ValueError) as e:
            raise LLMError(f"Ollama call failed ({type(e).__name__}: {e}). Is `ollama serve` running?") from e


class FallbackLLM:
    """Use `primary`; when every key of it is rate limited (daily limit), use `backup` instead and skip the
    primary for config.LLM_FALLBACK_PAUSE seconds. Groq limits are per model, so a smaller model usually still
    has tokens. Each model keeps its own cache. `last_model` says which one answered the last call."""

    def __init__(self, primary: CachedLLM, backup: CachedLLM):
        self.primary, self.backup = primary, backup
        self.model = primary.model
        self.last_model = primary.model
        self.skip_primary_until = 0.0

    def chat_json(self, system: str, user: str, schema: dict, name: str = "llm-call",
                  metadata: dict | None = None, strict: bool = True) -> dict:
        if time.time() >= self.skip_primary_until:
            if self.skip_primary_until and hasattr(self.primary, "key_index"):
                self.primary.key_index = 0  # back from the backup: the first keys' limits may have reset
                self.skip_primary_until = 0.0
            try:
                answer = self.primary.chat_json(system, user, schema, name, metadata, strict)
                self.last_model = self.primary.model
                return answer
            except LLMRateLimited:
                self.skip_primary_until = time.time() + config.LLM_FALLBACK_PAUSE
        answer = self.backup.chat_json(system, user, schema, name, {**(metadata or {}), "fallback": True}, strict)
        self.last_model = self.backup.model
        return answer

    @property
    def on_backup(self) -> bool:
        return time.time() < self.skip_primary_until

    @property
    def usage(self) -> dict:
        merged = defaultdict(lambda: {"calls": 0, "cache_hits": 0, "spent": 0, "replayed": 0})
        for llm in (self.primary, self.backup):
            for name, counts in llm.usage.items():
                for k, v in counts.items():
                    merged[name][k] += v
        return merged

    calls = property(lambda self: self.primary.calls + self.backup.calls)
    cache_hits = property(lambda self: self.primary.cache_hits + self.backup.cache_hits)
    tokens = property(lambda self: self.primary.tokens + self.backup.tokens)


def make_llm(**kwargs) -> CachedLLM:
    """The LLM chosen by config.LLM_PROVIDER."""
    if config.LLM_PROVIDER == "groq":
        return GroqLLM(**kwargs)
    if config.LLM_PROVIDER == "ollama":
        return OllamaLLM(**kwargs)
    raise ValueError(f'LLM_PROVIDER must be "groq" or "ollama", got {config.LLM_PROVIDER!r}')
