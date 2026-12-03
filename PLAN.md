# memo-new — build plan

Hand-over file: everything needed to continue in another session or an IDE.
Last updated: 2026-11-29.

## Goal
A memory for a conversational assistant that works a bit like a human brain. It is a graph centred on the user
("me"):
- people, places and pets are nodes
- relations and facts are edges, and facts keep their history
- events are their own nodes linked to the people involved

Events fade on a forgetting curve, come back stronger when mentioned, and very high-impact ones never fade.
Faded events get summarized and then deleted.

Example: Kishan –friend_of→ me, Kishan –lives_in→ Valasan, Kishan –has_pet→ Ruby (dog), Jay –brother_of→ Kishan,
Jay –friend_of→ me. Events: "Kishan helped me deliver a package" (low, fades in 1–2 weeks), "watched a horror
movie with Kishan, then dinner" (mid, ~2 months), "head surgery when I was 8" (permanent).

## Decisions (made by the user)
| Topic | Choice |
|---|---|
| Storage | **Neo4j**: a local instance in **Neo4j Desktop 2** (no Docker) |
| Input | **An LLM reads free text**: **Groq** `openai/gpt-oss-120b` with strict JSON schema (since 2026-11-30); Ollama `qwen2.5:7b-instruct-q4_K_M` still selectable with `LLM_PROVIDER = "ollama"` |
| Faded memories | **Summarize, then delete** |
| Way of working | **One phase at a time.** The user reviews every file before the next phase. Commit only when the user asks. |

## Conventions
- Python 3.11, venv in `venv/` (`source venv/bin/activate`). Install with `pip install -r requirements.txt`.
- **No CLI args.** All settings are variables in `memo/config.py`. Scripts run as `python file.py`.
- Branch `main`. No AI attribution in commit messages.
- `CLAUDE.md` is local only (gitignored).
- Tests: `python -m pytest`. Neo4j tests **skip** cleanly if Neo4j is down. **Check Neo4j yourself first
  (`python check_setup.py`); only if it is not reachable, ask the user to start it.** Database-free tests:
  `python -m pytest tests/test_decay.py tests/test_clock.py tests/test_llm.py tests/test_extract.py -k "not real"`.
- **LLM tests use the REAL API with the user's key. Never simulated / fake LLM responses** (user's rule, 2026-11-30).
  Replaying cached real answers from `cache/llm/` is fine.
- Secrets: `GROQ_API_KEY=...` and `NEO4J_PASSWORD=...` in `.env` at the project root (gitignored), read by
  `memo/config.py`.

## Benchmark hooks (keep these in every phase)
- Every node gets a `graph_id` property (`config.DEFAULT_GRAPH_ID = "demo"`), so many conversations can share one
  database. Every query filters on it.
- Time is always a `datetime` passed in by the caller (simulated days in the demo, real message dates in
  benchmarks). Never call `datetime.now()` inside the library.
- `config.FORGETTING_ENABLED = False` turns forgetting off.
- `recall()` must return plain text that an LLM can answer from.

---

## Status
| # | Phase | Status |
|---|---|---|
| 0 | Setup | **done** (Neo4j Kernel 2026.10.2 + Ollama both OK) |
| 1 | Forgetting math | **done**, 25 tests pass |
| 2 | Graph in Neo4j | **done**, 12 tests pass |
| 3 | Events + clock | **done**, 60 tests pass in total, demo timeline verified |
| 4 | LLM reads free text | **reworked**, 119 tests pass (incl. real Groq), try_extract checked, waiting for review |
| 5 | Summarize then delete | **written**, 10/11 tests pass; the "me" test waits for Groq's daily limit |
| 6 | Recall | **written**, 21 tests pass, waiting for review |
| 7 | Full demo + docs | **done**; main.py shows every goal incl. revival (package lasts to day 35, pen fades day 14) |
| 8 | Benchmarks (Memora first) | **done**: ended facts + adapter; smoke run passes. First full run (weekly academic_researcher, forgetting on): **FAMA 53.9** (presence 0.64, forgetting 0.86) |
| 9 | Chat app | **written**: `chat_app.py` (Streamlit) + `memo/chat.py` + tests/test_chat.py, waiting for review |
| 10 | Tracing (Langfuse) | **done, waiting for review**: chat-turn / skip-ahead traces audited in Langfuse; 202 tests pass |
| 11 | Test set + experiments | **done, waiting for review**: dataset memo-golden-v0 in Langfuse, run_eval.py; baseline-3 FAMA 89.3, 54k system tokens |
| 12 | Token reduction | **mostly done**: low effort for replies kept (-5%); low-effort extraction + compact prompt rejected; Memora 3 personas FAMA 57.3 |

Also run `ollama serve` before Phase 4 and later.

---

## Done so far

### Phase 0 — Setup
Files:
- `.gitignore`, `requirements.txt` (neo4j, requests, pytest), `memo/__init__.py`
- `memo/config.py`: all settings
- `check_setup.py`: checks Neo4j and Ollama, and prints a fix for whichever one fails
- `README.md`, `CLAUDE.md`

### Phase 1 — Forgetting math (`memo/decay.py`, `tests/test_decay.py`, `pytest.ini`)
- `retention = exp(-days_since_last_mention / S)`. Forgotten when retention < `FORGET_THRESHOLD` (0.1),
  which is after about 2.3 × S days.
- `STABILITY_BY_IMPORTANCE`: 1→4, 2→5, 3→6, 4→10, 5→20, 6→30, 7→60, 8→180 days. Importance ≥ 9 is permanent
  (S = inf).
- A mention resets the clock and multiplies S by `RECALL_GROWTH` (2.0).
- `Strength` dataclass: `new(importance, now)`, `retention(now)`, `is_forgotten(now, enabled=None)`,
  `forget_date()`, `revive(now)`, `permanent`.
- `python -m memo.decay` prints the lifetime table. Low: 9–14 days. Mid (5–6): 46–69 days. 8: 14 months.
  9–10: never.

### Phase 2 — Graph in Neo4j (`memo/store.py`, `tests/test_store.py`, `main.py`)
- As planned. Also `config.SYMMETRIC` (friend_of, sibling_of, married_to, dating, colleague_of, relative_of):
  an edge in either direction counts as the same fact, so it is stored once (added in Phase 4).

### Phase 3 — Events + clock (`memo/clock.py`, `memo/store.py`, `tests/test_events.py`, `tests/conftest.py`)
- Permanent events are stored with **no `stability` property (null)**. `faded_at` is set by `sweep`.
- `events(name=None, status="all"|"live"|"faded")`, `get_event`, `mention_event` (also un-fades), `sweep`.
- Event ids are 8 hex chars, a **hash of graph_id + time + text** (not random), so a replay gives the same
  ids, the same LLM prompts and therefore LLM cache hits (changed in Phase 4).
- Shared fixtures in `tests/conftest.py` skip any test that needs Neo4j when it is down.

### Phase 4 — LLM reads free text (`memo/llm.py`, `memo/extract.py`, `try_extract.py`, tests)
- `OllamaLLM.chat_json(system, user, schema)`: temperature 0, seed 42, num_ctx 8192, disk cache in `cache/llm/`.
- `process_message(store, text, now, llm)` as planned, with these changes found by the real-model check:
  - `new_events` is a **list** (not `new_event | null`): one message can hold two events.
  - Relation types must be in `config.RELATION_TYPES` (enum in the JSON schema). Without it the model invented
    `gave_pen_to`, `argued_with`, `crying_for`...
  - **Grounding:** entities, participants and relation ends must be written in the message ("me" excepted).
    It dropped many invented facts.
  - **Duplicate guard:** a new event whose content words overlap a known event >= `config.DUPLICATE_OVERLAP`
    (Jaccard 0.6) counts as a mention of it.
  - Prompt examples use made-up names (Sam, Lisa, Max); with "Kishan" in the examples the model put Kishan into
    unrelated events. Worked examples fixed "facts turned into events" and the importance scores.
- Manual check (`python try_extract.py`, 12 sentences, ~10 s per message uncached): final importance scores
  package 2, pen 2, movie+dinner 5, surgery 10, coffee 2, move 7, pet sick 6, grandmother died 10, argument 5.
  All as expected.
- **Rework (2026-11-30, user's request):**
  - Relations: more core types (cousin_of, grandparent_of, uncle_of, aunt_of, boss_of, teacher_of, born_in, from,
    owns...) plus `other` + `label`, stored with `custom = true`. likes / dislikes / allergic_to moved to attributes.
  - Attributes: `(:Entity)-[:HAS_ATTR]->(:Attribute {key, value, valid_from, valid_to, current})`, with history
    like facts. `config.MULTI_VALUED_ATTRIBUTES` keys (hobby, likes...) keep several values; others replace.
    `store.set_attribute / attributes / attribute_history`. LLM output gets `attributes[{entity, key, value}]`;
    the value must share a word with the message (grounding).
  - Why: with the closed list the 7B model stored "Kishan owns a Honda City" as `has_pet`, "dad is a doctor" as
    `works_at doctor`, and dropped cousin / birthday / hobby.
  - LLM: `memo/llm.py` now has `GroqLLM` and `OllamaLLM` on a shared cached base; `make_llm()` follows
    `config.LLM_PROVIDER`. Groq: strict json_schema (all properties required, additionalProperties false),
    retries on 429/5xx. `check_setup.py` checks the chosen provider.
  - **Open relation types + roles (2026-11-30, user's idea):** the closed list and `other`+label are gone.
    `config.CORE_RELATION_TYPES` (type -> meaning) is in the system prompt; the user prompt adds
    "RELATION TYPES ALREADY USED" (`store.relation_types()`), and the LLM must reuse a type when the meaning
    matches. New types are stored with `custom = true` (max 4 words). Relations carry an optional `role`
    (works_at {role: "CTO"}, relative_of {role: "cousin"}). A different role on the same link closes the old
    edge (promotion history); repeating a link without a role keeps the known role. works_at is no longer
    single-valued (two jobs are allowed).
  - Tests: fake-LLM tests removed; real Groq tests added (skip without key). On 2026-11-30 Groq first returned
    `organization_restricted`; the user fixed the account the same day and the real LLM tests pass.
- **Groq check (2026-11-30, `python try_extract.py`, 22 sentences, ~14 s per call):** importance all as expected
  (grandmother 9 = still permanent). Correct: sibling_of {brother}, relative_of {cousin}, manager_of, parent_of +
  dad.job, owns Honda City, from Surat + studies_at Pune, works_at with CTO / project manager / intern, promotion
  -> director replaced, Kishan's move replaced Valasan, birthday attribute.
  Still wrong: (1) temporary states became attributes (`me.emotion = upset`, `Ruby.health = really sick`);
  (2) "the package arrived" was a new event, not a recall of the package event; (3) an unnamed band became one
  generic entity "band"; (4) a junk role ("plays").
- **Four fixes applied (2026-11-30):** attributes are lasting only (`config.TEMPORARY_ATTRIBUTE_KEYS` dropped,
  health/mood not suggested); continuing a story recalls the known event (and adds the new part as an event);
  unnamed things are named after their owner ("my band", "Kishan's aunt") while named ones keep just the name
  ("my cousin Riya" -> Riya, also enforced in `_clean_name`); roles are titles, never verbs; one outing = one
  event, feelings raise importance. 137 tests pass (19 real-Groq tests).
- **Groq free tier limits (found 2026-11-30):** `gpt-oss-120b` = 8,000 tokens/minute and **200,000 tokens/day**.
  One extraction call is about 2,600 prompt tokens plus the model's reasoning, so roughly 60 messages a day.
  That is too little for Phase 8 benchmarks (thousands of messages). Options: Groq Dev Tier (paid; about
  $0.15 / $0.60 per million input / output tokens for 120b), `gpt-oss-20b`, `GROQ_REASONING_EFFORT = "low"`,
  a shorter prompt, or Ollama for bulk runs. User's decision.
  `config.LLM_MAX_WAIT = 30`: if Groq asks to wait longer (daily limit), stop with an error instead of retrying.
  Several keys: every `.env` line whose name starts with GROQ is used in order, switching key on a long rate limit,
  401 or a restricted account. Limits are **per organisation**: the user's second key (`groq_2`) is in the same
  organisation, so it shares the same daily limit.
- Known limits of the 7B model: it may flip a direction ("Jay is Kishan's brother" -> Kishan brother_of Jay);
  "the package arrived" became a new event instead of a recall; "we" can produce `me has_pet Ruby`.
  Recall from free text is weak; Phase 6 recall does not depend on it.

### Phase 8 — first full Memora result (2026-12-02)
weekly / academic_researcher / forgetting on, 1,220 user turns read with 0 errors (~500k tokens), 15 questions:
FAMA 53.9; Remembering 68.9, Reasoning 33.3, Recommending 59.3. Memory presence 0.64, forgetting absence 0.86.
Weak spots: (1) weekly totals (food $309.69, coffee $82.77, lunch vs budget, steps vs goal) fail: individual
purchases / step counts are not stored as separate countable items; (2) removed document fields and a changed
preference ("tropical") still mentioned; (3) document fields missing (project lead, objectives, attendees);
(4) liked films/books/places missed. The forgetting-off run was stopped (user, 2026-12-02): over one week nothing
fades, and it missed the cache (prompts differ per graph), so it would cost another ~500k tokens for the same score.

### Phase 9 — Chat app (`chat_app.py`, `memo/chat.py`, `tests/test_chat.py`)
`streamlit run chat_app.py`. Graph `chat` (config.CHAT_GRAPH_ID). Each message: forgetting runs (real time
passes), then process_message (save) -> recall -> LLM answer from the recalled text + last CHAT_CONTEXT_TURNS
turns. Under each user message "saved" lists entities / relations / details / new memories (with fade date) /
revived / ended / thrown away (reason); under each reply "recalled" shows the memory text it was written from.
Right side: graph picture (Graphviz, events coloured grey -> green by retention), memories table with retention
bars, details, summaries. Sidebar clock: +1 day / week / month (offset kept in cache/chat_state.json with the chat)
runs consolidate. ~2 LLM calls per message. All logic in memo/chat.py (testable without the UI).
Fallback: Groq limits are per model, so when every key hits the 120b daily limit the app switches to
config.GROQ_FALLBACK_MODEL (gpt-oss-20b, own quota) for LLM_FALLBACK_PAUSE (10 min), then tries 120b again
(llm.FallbackLLM; only LLMRateLimited triggers it, a wrong key is still an error). Sidebar warns when on fallback.

### Phase 10 — Tracing with Langfuse (`memo/tracing.py`, langfuse 5.3.0)
Langfuse skill from github.com/langfuse/skills installed in ~/.claude/skills/langfuse (user, 2026-12-02); docs
fetched first (best-practices page, Python SDK v4->v5 notes). Keys in .env (LANGFUSE_PUBLIC_KEY / SECRET_KEY /
BASE_URL = us.cloud). Design:
- `CachedLLM.chat_json(system, user, schema, name=..., metadata=...)`: every call is a `generation` with the
  role-labelled prompt, output {role, content, reasoning}, model_parameters, usage split into non-overlapping
  buckets (Groq's completion_tokens include reasoning_tokens: output = completion - reasoning) and cost_details
  from config.LLM_PRICES. Cache hits traced with cache_hit + zero usage + cached_usage (cache files now store
  usage and reasoning). Errors -> level ERROR. FallbackLLM marks backup calls fallback=true.
- Names (stable, verb first): extract-memories, summarize-faded-events, generate-reply, answer-question,
  judge-answer; parents read-message-batch (chain; splits nest), consolidate-memories (chain, only when something
  faded), recall-memories (retriever, with focus/scope/count metadata).
- Trace roots: chat-turn (session per chat, state["session_id"]), skip-ahead, ingest-memora-day,
  answer-memora-question (+ trace scores). Run settings as propagated metadata; environment "development";
  release = git commit (+changes). Tests: conftest sets TRACING_ENABLED False; tests/test_tracing.py.
- Seen in the first trace: a 2+3 question used 76 reasoning tokens for a 17-token answer -> reasoning effort is a
  token-reduction lever (Phase 12).
- Audited chat traces (2026-12-02): extract-memories = 3,284 input tokens for ONE short message (the instructions),
  + 250-500 reasoning tokens; generate-reply ~500. A pure question ("Who helped me with the sofa?") still pays a
  full extraction (3.6k tokens) that saves nothing. Phase 12 candidates: shorter system prompt, prompt caching
  (keep the prefix identical), lower reasoning effort, skip/cheapen extraction for questions.

### Phase 11 — Test set + Langfuse experiments (2026-12-02)
- evals/golden/v0.json (user reviewed): s1 people/changes + health and s4 preferences/todos as realistic chats
  (speaker user/assistant, long messages), s2 fading/revival, s3 totals. 14 questions, 24 checks.
- memo/bench/eval_run.py: upload_dataset() (items upserted by id memo-golden-v0-<qid>), run_experiment():
  client.run_experiment(data=sorted DatasetItems, max_concurrency=1) so questions run in time order (a sync task
  is called directly by the runner). ScenarioReplay: graph per scenario, user_turns up to the question time,
  process_messages(EVAL_BATCH_SIZE=10), consolidate at the question time; answer = recall + chat reply prompt.
  Evaluators: recall_hit (no LLM), judge (Memora prompt, EVAL_JUDGE_MODEL 120b) -> fama / presence / forgetting.
  Run evaluator: averages, fama_<area>, tokens per step (CachedLLM.usage: spent + replayed from cache).
- Runs: baseline (FAMA 50: s1/s4 batches failed with Groq 400 "max completion tokens" / "Failed to generate JSON",
  not recognised as bad output -> no split; fixed with llm.BAD_OUTPUT_MESSAGES), baseline-2 (85.7; 20b judge
  replaced by 120b; s2_q4 check needed rephrasing because the judge never sees the question), baseline-3 (89.3).
- Real failures left: s4_q2 holiday (changed preference beach -> mountains not recalled, recall_hit 0),
  s3_q2 answer omits the goal. Run-to-run noise ~1 question (batch split / LLM nondeterminism).
- Tokens (baseline-3): extract-memories 42k, generate-reply 11k, summaries 1k = 54k system; judge 12k.

### Phase 12 — Token reduction (2026-12-02, in progress)
Experiments with run_eval.py (SETTINGS override config for one run). Baseline-3 = FAMA 89.3, 54.1k system tokens.

| Run | Change | FAMA | System tokens | Notes |
|---|---|---|---|---|
| reasoning-low | low effort for extract + reply + summaries | 82.1 | 35.5k (-34%) | low-effort extraction stored nothing for the pre-diabetic message -> health question lost |
| reply-low | low effort for reply + summaries only | 89.3 | 51.7k (-4.5%) | no loss; extraction is ~82% of tokens |
| compact-prompt | + EXTRACT_PROMPT = "compact" (4.7k chars vs 10.6k) | 67.9 | 31.9k | model answered messages 1-3 of a 10-message batch; 4-10 silently dropped |
| compact-prompt-resend | same, after the cut-off fix | **89.3** | **40.2k (-26%)** | same two misses as baseline (s4_q2 holiday, s3_q2 goal) |

- Fix: a cut-off answer (no entries after message k) applies 1..k and resends the rest as a new batch; no entry
  at all -> split in half (extract._read_batch). Helps the full prompt too.
- Decided by the data: extraction must stay on medium effort. Compact prompt adds one rule (health conditions are
  lasting attributes, example "asthma", not the test's wording).
- Compact prompt REJECTED after the unit tests: 25 real extraction tests x 3 uncached runs: full 74/75, compact
  67/75 (surgery not permanent, unnamed band, outing importance, move). The 14-question test set was too small to
  see it. Kept in code (EXTRACT_PROMPT = "compact") for later work; default "full".
- Defaults now: REASONING_EFFORT_BY_STEP low for generate-reply, answer-question, summarize-faded-events;
  MEMORA_FORGETTING_MODES = [True]. Memora reports record their settings.
- Groq Dev Tier paid (user, 2026-12-02). Memora weekly, forgetting on, full prompt, answers on low effort:

| Persona | FAMA | Remembering | Reasoning | Recommending | Tokens |
|---|---|---|---|---|---|
| academic_researcher (old run: 53.9) | 66.6 | 47.0 | 86.7 | 66.0 | 544k |
| software_engineer | 56.4 | 50.4 | 53.3 | 65.5 | 601k |
| startup_founder | 48.8 | 46.5 | 40.0 | 60.0 | 1,138k |
| **all 45 questions** | **57.3** | 48.0 | 60.0 | 63.8 | 2.28M (~$0.70) |

  Failures: (1) whole documents never stored -> "I don't have enough information" (3 emails, 1 meeting notes);
  (2) food/coffee totals wrong (summing many small events); (3) "daily step goal" judged from one day only.
  startup_founder used 2x the tokens of the others: to check (batch splits/retries?).
- Totals fix (2026-12-02, after commit a3b5866): storage was fine (all purchases stored, sums = expected); the answer
  LLM added up wrong. memo/tally.py computes in code: per-category spending over the 7 calendar days ending today,
  food total, steps per day / average / total, and each goal checked ("NOT met on average", "OVER budget by $x").
  recall adds it as a Totals block when the question is about money/steps/goals. Prompt line: one event per
  purchase/count in a fixed form with a category word. On the stored graphs every expected number matches except
  one startup_founder coffee stored as "a new bag of beans" (the new prompt line covers it).
  Re-answer on free keys: academic 86.7 (only the step goal missed -> goal checks added after), stopped by the free
  org's daily limit (200k). To do: finish the re-answer + real extraction tests when the free quota frees up.
- Keys: config.GROQ_USE_KEYS; free keys for fixing, Dev Tier keys only for benchmark runs (user).
- Totals fix committed (e8b8be9).
- Documents fix (2026-12-02): cause = untitled email; messages like "The recipients are ..." do not name it, so
  the model returned nothing for them (no drop, just empty), and recipient / call_to_action were not listed fields.
  Fix: per-message `document` field in the schema; the user's own words (assistant context removed) are stored
  verbatim as dated `note` attributes on the document, in order (attribute `seq` keeps creation order within one
  timestamp), so later "remove X" notes follow what they change; match_document maps a reworded name to the
  stored document; recall.document_matches puts a document in focus when most of its name words are in the
  question. Fields recipient / call_to_action / subject added. Check: doc-only replay per persona on free keys
  (scratch doc_check.py), then the real extraction tests.
- Conversations A+B (2026-12-03, `memo/conversation.py`): when a document is dictated inside a long batch the
  model misfiled its details. B: batches are whole conversations (30-minute gap, `SESSION_GAP_MINUTES`) with a
  "--- new conversation ---" marker in the prompt. A: every raw message is kept (`Message` node, `KEEP_RAW_MESSAGES`);
  a "write/draft ... email/notes/proposal" question gets the original conversations about that document.
  Doc-only check on free keys (11 Write questions, 3 personas): **69 -> 92** (software_engineer 100, academic_researcher
  87.9, startup_founder 90.2; the lost Pilot meeting 11 -> 86). 436k tokens, 1 message still failed the schema.

---

## Next phases

### Phase 2 — Graph in Neo4j (`memo/store.py`, `tests/test_store.py`, `main.py`)
- Class `MemoryStore(graph_id=config.DEFAULT_GRAPH_ID)`. It wraps the neo4j driver and has `close()` and
  `clear()` (deletes only this graph_id's nodes).
- **Entities:** `(:Entity {graph_id, name, key, kind})`.
  - `key` = lower-cased name, used for matching.
  - `kind` is one of: self / person / place / pet / thing.
  - "me" is created automatically with kind self.
  - Unique on (graph_id, key) via MERGE.
- **Relations and facts:** one edge type, `[:REL {type, valid_from, valid_to, current}]`, with `type` as a property
  (Cypher can't take relationship types as parameters without APOC).
  - Examples: `friend_of`, `brother_of`, `lives_in`, `has_pet`.
  - `add_relation(subject, type, object, now, subject_kind=..., object_kind=...)` creates missing entities.
  - **Single-valued predicates** (`config.SINGLE_VALUED = {"lives_in", "works_at", "studies_at"}`): when a new
    value is added, the current edge is closed (`valid_to = now`, `current = false`), never deleted.
  - Re-adding the same current fact does nothing.
- Read helpers: `neighbours(name)` (current edges both ways), `fact_history(name, type)`, `get_entity(name)`.
- Tests: build the Kishan/Jay/Ruby graph under a test graph_id. Check that:
  - Jay links to both Kishan (brother_of) and me (friend_of)
  - Kishan moving to Ahmedabad closes the Valasan fact and keeps it in the history
  - another graph_id can't see any of it
  - the test graph is cleared afterwards
  - everything is skipped if Neo4j is unreachable
- `main.py`: builds the example graph and prints it. The user can also view it at http://localhost:7474 with
  `MATCH (n {graph_id:'demo'}) RETURN n`.

### Phase 3 — Events + clock (`memo/store.py`, `memo/clock.py`, `main.py`)
- `(:Event {graph_id, id, text, importance, stability, last_recalled, recall_count, created, faded})`, with
  `-[:INVOLVES]->(:Entity)` for every participant plus me. Uses `decay.Strength` to/from node properties
  (store `stability` as a large number or `null` for inf; pick one and test it).
- `add_event(text, participants, importance, now)`, `mention_event(id, now)` (calls `Strength.revive`),
  `events(name=None)`.
- `clock.py`: `SimClock(start)` with `advance(days)` and `now`.
- `sweep(now)`: works out the retention of every event and sets `faded = true` for forgotten ones. In this phase
  they are only flagged, not deleted.
- `main.py` timeline, printing retention every few days:
  - Day 0: add package (2), pen from Jay (2), movie (5), surgery (10).
  - Day 5: mention the package.
  - Day 14: the pen has faded and the package hasn't.
  - Around day 46: the movie fades (importance 5, S = 20).
  - Surgery stays at 1.0 the whole time.
- Tests: fading, revival, permanence and `FORGETTING_ENABLED=False`, all against Neo4j (skip if down).

### Phase 4 — LLM reads free text (`memo/llm.py`, `memo/extract.py`, `tests/test_extract.py`)
- `llm.py`: an Ollama `/api/chat` client with `format` = JSON schema and temperature 0. It caches answers on disk
  in `cache/llm/` (key = hash of model + prompt).
- `extract.py`: `process_message(store, text, now, llm=...)`.
  1. Find known entity names in the text with a cheap string match.
  2. Load the live events of those people as candidates.
  3. One LLM call with the message + candidates returns JSON: `entities[{name, kind}]`,
     `relations[{subject, type, object}]`, `new_event{text, participants, importance 1-10} | null`,
     `recalled_event_ids[]`.
  4. Check the output (drop unknown ids, clamp importance to 1–10, lower-case relation types), then apply it to the
     store (add relations, add the event, revive the recalled events).
- The prompt includes an importance rubric with the user's examples: package = 2, movie + emotions = 5–6,
  surgery/health/life events = 9–10, an explicit "remember this" raises the score.
- Tests use a fake LLM that returns fixed JSON (and a test for malformed JSON).
- Manual check: about 10 sentences through the real model. Write down the importance scores it gives and fix the
  rubric if needed.

### Phase 5 — Summarize then delete (`memo/consolidate.py`, tests)
- After `sweep`, group the faded events by person (the main participant other than me; events involving only
  me go to "me").
- One LLM call per person merges the old summary + the faded events into a new short summary:
  `(:Summary {graph_id, text, updated})-[:ABOUT]->(:Entity)` (one per entity, rewritten each time).
- Then `DETACH DELETE` the faded events.
- Tests with the REAL model (user's rule): the events are gone, the summary exists and mentions them, and nothing
  that hasn't faded is deleted.
- **As built (2026-11-30):** `consolidate(store, now, llm) -> ConsolidationResult(flagged, summaries, deleted,
  kept, errors)`. It runs `sweep` itself, then takes all faded events.
  - Deviation: a faded event goes to **every** participant's summary (participants have no order, so "main" is
    undefined); me-only events go to "me".
  - An event is deleted only when all its summaries were written; on an LLM error it stays flagged (`kept`).
  - Store: `set_summary`, `get_summary`, `summaries`, `delete_events`; `(:Summary {about, text, updated,
    event_count})-[:ABOUT]->(:Entity)`. `config.SUMMARY_MAX_WORDS = 80`.

### Phase 6 — Recall (`memo/recall.py`, tests)
- `recall(store, text, now, k=10) -> str`:
  - candidates = events of the entities named in the text + their 1-hop neighbours
  - score = retention × importance/10 × relevance, where relevance = keyword overlap for now (embeddings later)
  - adds current facts and summaries
  - returns readable text
- `about(store, name, now) -> str`: links, current facts, fact history, live events with their retention, and the
  summary.
- Recall should **not** revive memories by itself (only real mentions in the conversation do).
  This is open: the user may want recall to count as a mention.
- **As built (2026-11-30):** `recall(store, question, now, k)` and `about(store, name, now)` in `memo/recall.py`.
  Focus = entities named in the question (+ me for I/me/my or when nobody is named); scope = focus + 1-hop
  neighbours; events ranked by retention x importance/10 x relevance (1.0 focus / 0.5 neighbour, +0.5 per shared
  content word); facts with roles and since-dates, past facts, attributes, summaries. Memories are labelled
  clear / fading / faint / permanent. New store method `links(name, include_past)`. No LLM, so no tokens.
  Fix found by the tests: the user is never added as a neighbour (Kishan friend_of me made "me" a neighbour, and
  since every event involves me, every memory was pulled in).
- **Batching (2026-11-30, before Phase 6):** `process_messages(store, [(time, text)...], llm)` sends
  `config.BATCH_SIZE` (10) messages per LLM call; the instructions are paid once per batch. The model sees earlier
  messages of the batch (for "he"/"she"); grounding uses them too. A happening told twice in one batch is stored
  once. `process_message` = a batch of one. Real batch tests written, waiting for the Groq daily limit.

### Phase 7 — Full demo + docs
- `main.py`: a free-text conversation over simulated weeks and months through the LLM. It shows extraction,
  fading, revival via mention, a summary replacing faded events, the surgery staying, the Kishan-moves fact update,
  and `about("Kishan")` at the end.
- Final README and CLAUDE.md.
- **As built (2026-11-30):** `main.py` = 10 messages over 120 days, checkpoints [5, 14, 35, 60, 120] (sweep +
  consolidate), then recall + about. Old timeline demo kept as `demo_timeline.py` (graph `demo_timeline`).
  Run result: facts/roles/birthday extracted, pen + package summarized on day 14, movie merged into Kishan's summary
  on day 60, surgery permanent, Valasan kept as history. The day-6 revival batch hit the Groq daily limit.
- Robustness found by the demo: Groq sometimes rejects the model's answer ("Failed to validate JSON") for a big
  batch. `LLMInvalidOutput`: ask once more, then `_process_batch` splits the batch in half.
- Token use measured: a 7-message batch = 2,736 prompt + 3,072 completion tokens, of which **2,819 are hidden
  reasoning**. `GROQ_REASONING_EFFORT = "low"` would cut most of that (quality to be checked).

### Phase 8 — Benchmarks (`memo/bench/memora.py`)
- Memora (ACL 2026, arXiv 2604.20006) is already cloned at `../TRACE-Mem/third_party/Memora` (commit a6493188).
  Copy or clone it into memo-new's gitignored `third_party/`, and don't edit TRACE-Mem.
- Data: `data/{weekly,monthly,quarterly}/<persona>/`, 10 personas, roughly 150 / 600 / 2000 sessions. There are
  15 / 15 / 30 questions, each with yes/no sub-questions tagged `memory_presence` or `forgetting_absence`. The score
  is FAMA (the judge is in `evals/`).
- Adapter steps:
  1. Create one graph_id per persona-period.
  2. Replay the sessions in order with their dates through `process_message`, `sweep` and consolidation.
  3. Answer each question with `recall()` + LLM.
  4. Score with Memora's judge.
- Start with `weekly`. Run with forgetting on and off.
- Caveats:
  - Memora is LLM-generated, and the user already looked at it in TRACE-Mem.
  - Scores only match the paper's Table 3 (A-Mem, LangMem, Mem0, MemoBase, MemoryOS) with the same judge model,
    which means a paid API. That's the user's call. A local judge is fine for comparing on vs off.
  - Memora's "forgetting" means "the user updated or deleted it", not "it faded with time".
- Later, the same adapter style for: LoCoMo (arXiv 2402.17753), LongMemEval, REALTALK (arXiv 2502.13270, real
  chats).
- **As built (2026-11-30):**
  - **8a, ending facts.** Memora's forgetting is explicit ("I no longer need to track X", "not keen on Australia
    anymore"), which the system could not do. The extractor now returns `ended_relations` / `ended_attributes`;
    `store.end_relation` / `store.end_attribute` close them (kept as history), applied before new facts. The prompt
    shows KNOWN FACTS (current facts of me + named entities, `config.MAX_KNOWN_FACTS`). `todo` and `goal` are
    multi-valued attribute keys.
  - **8b, adapter** `memo/bench/memora.py` + `run_memora.py`. Memora copied to `third_party/Memora` (gitignored).
    User turns only, each with the assistant's previous turn as context; replayed day by day (process_messages,
    then consolidate as the night); questions answered on their date from `recall()` with Memora's answer prompt;
    judged with Memora's judge prompt by our LLM (one judge); FAMA with Memora's formula. One graph per
    persona x mode (`memora_<period>_<persona>_<forget|keep>`); reports in `results/memora/` (gitignored).
    On a rate limit the run stops (`BenchmarkStopped`); re-running continues from the cache.
  - Settings: `MEMORA_PERIOD`, `MEMORA_PERSONAS`, `MEMORA_MAX_SESSIONS`, `MEMORA_QUESTION_LIMIT`,
    `MEMORA_FORGETTING_MODES` in config.
  - **Verified (2026-11-30):** all 189 tests pass with the real Groq model and Neo4j, including ending facts,
    batching, consolidation for "me" and a small Memora run (3 sessions, 1 question).
  - Rate limits: a **per-minute** limit (8,000 tokens/min on the free tier) is now waited out
    (`config.LLM_MAX_WAIT_PER_MINUTE = 65`); only the daily limit switches key or stops. Running all tests back to
    back used to fail on it.
  - **First real run (2026-11-30, weekly academic_researcher, forgetting on):** all 7 days read (1,220 turns,
    84 calls, 406k tokens, 0 errors), stopped on the daily limit after question 1 (FAMA 12). Diagnosis from the
    graph: forgetting worked (the deleted to-do was closed), but casual tasks ("I need to plan the field work
    schedule") were never stored as to-dos, and document edits ("revert the budget", "remove X from the
    stakeholders") became events instead of facts. Only 36 attributes and 4 relations from 1,220 turns.
  - **Fixes:** prompt rules for TASKS (casual "I need to ..." -> me todo) and DOCUMENTS (one entity per proposal /
    email / meeting named by its title, list fields such as deliverable, stakeholder, attendee are multi-valued);
    the most recently updated documents (`store.entities_with_attributes`, `MAX_RECENT_DOCUMENTS`) are shown as
    KNOWN ENTITIES and may be updated without their name in the message; `MEMORA_RECALL_K = 100` so totals
    ("coffee spending this week") see every event. The prompt changed, so the run must re-read everything.
  - **Cost:** one weekly persona = 1,220 user turns (~120 read calls) + ~15 answers + ~100 judge calls: more than
    one day of the Groq free tier. A full weekly run (10 personas x 2 modes) needs the paid Dev Tier (estimated a
    few dollars) or several days. Matching Table 3 needs the paper's 3 judges via OpenRouter (paid; user's call).

### Layout (2026-12-03)
Library in `memo/` (+ `memo/bench/`); runnable scripts in `scripts/` (check_setup, run_eval, run_memora); demos in
`demos/` (full_demo = the old main.py, timeline_demo = the old demo_timeline.py); `chat_app.py` stays at the root;
`try_extract.py` removed (the real extraction tests and the test set cover it). `pip install -e .` (pyproject.toml)
makes `memo` importable from any folder. Older notes below keep the old file names.

### Phase 13 — Vector search next to the graph (approved 2026-12-03; WRITTEN, measuring)
Goal: find memories by meaning, not only by shared words ("pup" vs "dog", "my job" vs "work at Acme"), the way
Supermemory mixes vectors with its graph. The graph, forgetting, totals and document recall stay as they are; vectors
only add candidates and a relevance signal. Start after the A+B document check is reported.

1. **Embedding model (local, free):** `fastembed` with `BAAI/bge-small-en-v1.5` (384 numbers per text, ONNX, no
   torch, ~70 MB, runs on the Mac CPU in milliseconds). Groq has no embeddings API. New `memo/embed.py`:
   `embed(texts) -> list[list[float]]`, model loaded once.
2. **Storage:** an `embedding` property on Event, Attribute (incl. notes), Message and Summary nodes, written when
   the node is created (`add_event`, `set_attribute`, `add_message`, `set_summary`; batched per process_messages
   call). Search = numpy cosine over the graph's nodes in Python, so the `graph_id` filter stays exact (graphs are a
   few thousand nodes). Neo4j's vector index only if this gets slow.
3. **Recall (`memo/recall.py`):**
   - events: score relevance += `RECALL_VECTOR_WEIGHT * similarity`; also add the top `RECALL_VECTOR_K` live
     events by similarity even if they are outside the focus/neighbour scope (the main gain: questions that name no
     entity). Ranking still multiplies by retention x importance, so forgetting still decides.
   - facts: attributes of non-focus entities whose similarity >= `RECALL_VECTOR_MIN` join "Details".
   - documents: `document_matches` also accepts a document whose stored text is similar to the question.
   - raw messages: unchanged for now (only document requests get them); vector-matched messages are a later option.
4. **Settings (`memo/config.py`):** `VECTOR_SEARCH = True/False`, `EMBED_MODEL`, `RECALL_VECTOR_K`,
   `RECALL_VECTOR_WEIGHT`, `RECALL_VECTOR_MIN`. Off = exactly today's recall.
5. **Old graphs:** `store.backfill_embeddings()` embeds nodes that have none (chat graph, benchmark graphs), so
   nothing must be re-read by the LLM.
6. **Tests (`tests/test_embed.py`, `tests/test_recall.py`; real embedding model, no LLM):** synonym question finds
   the event ("my pup" -> "walked Bruno the dog"); graph_id isolation; off switch gives the old text; faded events
   are not brought back; backfill.
7. **Measure (on/off):** golden test set on free keys (FAMA + recall tokens); doc check; then 3 new Memora personas
   on Dev Tier only with the user's OK. Keep it on only if the score goes up without a big token increase.

**As built (2026-12-03):** `memo/embed.py` (fastembed `bge-small-en-v1.5`, model files in cache/fastembed, bge's
query instruction added by hand because fastembed's query_embed does not); `embedding` on Event / Attribute /
Summary written on create; `store.similar_events` / `similar_attributes` compute cosine in Neo4j
(`vector.similarity.cosine`, exact graph_id filter); `store.backfill_embeddings()`. Changes from the plan:
- Raw cosine is not comparable across questions (bge-small: related 0.51-0.79, unrelated 0.32-0.71; a shared name
  lifts any pair), so a fixed threshold did not work. Recall uses **closeness** per question: 0 at the median
  similarity over all live events (or below `RECALL_VECTOR_MIN` 0.5), 1 for the best. relevance +=
  `RECALL_VECTOR_WEIGHT` (2.0) x closeness; events outside the scope join from closeness `RECALL_VECTOR_JOIN` 0.5
  (max `RECALL_VECTOR_K` 20, relevance starts at 0 for them); facts of other entities join "Related details" from
  closeness `RECALL_VECTOR_FACT_JOIN` 0.7 (max `RECALL_VECTOR_FACTS` 8).
- Focus names (not "me") are removed from the question before embedding: the graph already handles them, and
  "Kishan's brother ... college" otherwise looked closest to every Kishan event.
- Messages are not embedded yet; document_matches unchanged (similar facts cover badly named documents).
Tests: `tests/test_embed.py` (10, real model + Neo4j). 205 non-LLM tests pass.
Test set on/off (2026-12-03, finished on Dev keys): FAMA 85.7 both, same answers, tokens the same (51.1k vs 52.3k
system). Short chats: keywords already find everything, so no gain expected there. The two misses are old ones:
s4_q2 holiday (always 0) and s3_q2 step goal (50 before the tally change, now 0: "reached on 0 days", expected 1 day
of a 10,000 goal) -> check tally goal reading. Real test of vectors = Memora (long chats).

**Memora, 3 new personas (2026-12-03, Dev keys, weekly, forgetting on, everything on: totals, documents, A+B,
vectors): FAMA 82.2** (business_executive 80.3, content_writer 85.9, financial_analyst 80.3; was 57.3 on the 3
earlier personas). By task: Reasoning (totals) 100 / 100 / 100, Remembering 83.3 / 77.3 / 90.2, Recommending
57.7 / 80.3 / 50.7. 446 calls, 1.9M tokens. Weakest: recommendations (movie 0 twice, travel 13 and 47) and
"todo list this week" (50-91). Next: look at the recommendation misses (preferences not stored / not recalled).

**Final, all 6 personas on the current system (2026-12-03, Dev keys): FAMA 83.0.**

| Persona | FAMA | Remembering | Reasoning | Recommending |
|---|---|---|---|---|
| academic_researcher | 79.9 (was 66.6) | 83.7 | 100 | 56.0 |
| software_engineer | 86.6 (was 56.4) | 84.3 | 100 | 75.5 |
| startup_founder | 85.0 (was 48.8) | 91.6 | 100 | 63.3 |
| business_executive | 80.3 | 83.3 | 100 | 57.7 |
| content_writer | 85.9 | 77.3 | 100 | 80.3 |
| financial_analyst | 80.3 | 90.2 | 100 | 50.7 |
| **6 personas, 90 questions** | **83.0** | 85.1 | 100 | 63.9 |

~4.0M tokens over both runs (929 calls). Remaining weakness: Recommending (movie / travel suggestions).

Cost: no API money for embeddings. Risk: more recall text = more answer tokens, and changed recall text means
benchmark answer/judge calls are not cached (costs money on Dev reruns). `RECALL_VECTOR_MIN` keeps weak matches out.

---

## After this plan: learned forgetting (not started)
Replace the hand-set `STABILITY_BY_IMPORTANCE` with a model learned from real chats.
- Label: does a memory come up again, and how soon? (survival analysis)
- Train on MSC (arXiv 2107.07567, human crowdworkers). Test on REALTALK (real 21-day chats, 728 memory questions).
- Models: logistic regression, gradient boosting, Cox (`lifelines`).
- Compare at a fixed memory budget against "most recent only" and the hand-set decay.

## Related work
Generative Agents (arXiv 2304.03442), MemoryBank (arXiv 2305.10250), Zep/Graphiti (arXiv 2501.13956),
Mem0 (arXiv 2504.19413), A-MEM (arXiv 2502.12110), Memora (arXiv 2604.20006).
- Documents fix, result (2026-12-03, doc-only replay of the 3 personas on Dev Tier): document questions 0.35 -> 0.69.
  Added after the first version: document field first in the schema; Groq "does not match the expected schema"
  counts as bad output (retry, split); one-message loose-JSON fallback; generic names ("email") renamed to the
  title/purpose; list fields one item per value; the document inferred from document fields when the model leaves
  `document` empty; recall finds documents by everything stored on them. Remaining gap: when a document is first
  dictated in a 20-message batch the model sometimes files its details under other entities or returns nothing.
  Idea (not built): keep the raw conversation and pull the surrounding messages of the session for document questions.

