# memo-new

A memory for a conversational assistant that works a bit like a human brain: a **graph** centred on you,
where memories **fade over time**, come back stronger when you **talk about them again**, very important ones
**never fade**, and faded ones leave a short **summary** behind.

Status: **Phases 0-13 built. Memora, 6 personas: FAMA 83.0.** Build plan, decisions and results: [PLAN.md](PLAN.md).

## The idea

```
   Kishan ─friend_of──────────────► me ◄──relative_of {cousin}── Riya
   Kishan ─lives_in───────────────► Ahmedabad        (before: Valasan, kept as history)
   Kishan ─works_at {role: CTO}───► Infosys ◄──works_at {role: intern}── Riya
   Kishan ─has_pet────────────────► Ruby (pet)
   Jay ───sibling_of {brother}────► Kishan
   Kishan.birthday = "12 March"

   [event] "Kishan helped me deliver a package"   importance 2: fades in ~2 weeks
   [event] "I watched a horror movie with Kishan"  importance 5: fades in ~7 weeks
   [event] "I had head surgery when I was 8"       importance 10: permanent
   [summary of Kishan] "In early 2026 Kishan often helped me with errands..."
```

| Kind | Examples | Fades? |
|---|---|---|
| **Entities** (nodes) | me, Kishan, Ruby, Infosys, "my band" | no |
| **Relations** (edges, with an optional role) | Kishan works_at Infosys {role: CTO} | no, but a change (a move, a promotion) closes the old edge and keeps it as history |
| **Attributes** (values with history) | Kishan.birthday = "12 March", dad.job = "doctor" | no, but a new job replaces the old one (kept as history) |
| **Events** (linked to everyone involved) | "watched a horror movie with Kishan" | **yes**, on the forgetting curve |
| **Summaries** (one per entity) | "Kishan often helped me with errands" | no, rewritten when more events fade |

Relation types are **open**: the LLM sees core types (friend_of, works_at, relative_of, ...) and every type the
graph already uses, and must reuse one when the meaning matches, so the graph doesn't fill with synonyms.

## Forgetting curve

```
retention = exp(-days_since_last_mention / S)
```

- **Importance 1-10 (judged by the LLM) sets the starting S.** Importance >= 9 is permanent.
- **Mentioning a memory again** resets its clock and doubles S, like spaced repetition.
- **Below retention 0.1 the memory has faded.** Faded events are summarized into each involved person's summary
  by the LLM, then deleted. If the LLM call fails, the events are kept and tried again later.

How long each importance level lasts (`python -m memo.decay`, numbers in `memo/config.py`):

| Importance | S (days) | Forgotten after | ...if mentioned once on day 3 |
|---|---|---|---|
| 1 | 4 | 9 days | 21 days |
| 2 | 5 | 12 days | 26 days |
| 3 | 6 | 14 days | 31 days |
| 4 | 10 | 23 days | 49 days |
| 5 | 20 | 46 days | 95 days |
| 6 | 30 | 69 days | 141 days |
| 7 | 60 | 4.5 months | 9 months |
| 8 | 180 | 14 months | 2.3 years |
| 9-10 | inf | never | never |

## How a message is read

`process_messages(store, [(time, text), ...], llm)` sends messages to the LLM in **batches** (10 per call by
default), so the long instructions are paid once per batch. Batches are made of **whole conversations** (a gap of
more than 30 minutes starts a new one, marked in the prompt), so a document dictated over several messages is read
together. Every raw user message is also kept word for word. The LLM (Groq `openai/gpt-oss-120b` with a strict
JSON schema; Ollama works too) returns, per message: entities, relations with roles, attributes, new events with
an importance, and which known events the message talks about again (those are revived).

The user can also **end** a fact ("I'm not keen on Australia anymore", "that to-do is done", "I left Infosys"):
it is closed and kept as history. To make that work, the LLM sees the current KNOWN FACTS.

Its answer is never trusted blindly (`clean_output`): names must be written in the message (or an earlier one in
the batch), feelings and short-term states are never stored as attributes, a "new" event that repeats a known one
counts as a mention, importance is clamped to 1-10, and everything thrown away is listed with a reason.

## Recall

`recall(store, question, now)` returns plain text for an LLM to answer from: the facts about the people the
question names (with roles, since-dates and past values), their details, their summaries, and their live memories
ranked by `retention x importance/10 x relevance`, each labelled clear / fading / faint / permanent.
Relevance combines the graph (named people and their neighbours), shared words and **meaning**: a small local
embedding model (`memo/embed.py`, fastembed bge-small, free) lets "my pup" find "walked Bruno the dog", and lets
close events and facts outside the named people join. Money, step and goal questions get **exact totals**
computed in code (`memo/tally.py`); requests to write a document get the **original conversations** about it.
Recall never revives a memory. `about(store, name, now)` shows everything about one entity.

## Benchmark: Memora

`scripts/run_memora.py` replays a Memora persona (ACL 2026, [arXiv 2604.20006](https://arxiv.org/abs/2604.20006)) day by
day at the real dates, answers its questions from `recall()`, judges them with Memora's judge prompt and scores
**FAMA** (rewards remembering what is still true and *not* mentioning what the user deleted or changed). It runs
with forgetting on and off. Put the Memora repo in `third_party/Memora` first. Scores use one judge and our answer
model, so compare on vs off rather than with the paper's Table 3. One weekly persona needs more tokens than the
Groq free tier gives per day; a stopped run continues from the cache when started again.

Results (2026-12-03, weekly, forgetting on, gpt-oss-120b answers + judge, 15 questions per persona):

| Persona | FAMA | Remembering | Reasoning | Recommending |
|---|---|---|---|---|
| academic_researcher | 79.9 | 83.7 | 100 | 56.0 |
| software_engineer | 86.6 | 84.3 | 100 | 75.5 |
| startup_founder | 85.0 | 91.6 | 100 | 63.3 |
| business_executive | 80.3 | 83.3 | 100 | 57.7 |
| content_writer | 85.9 | 77.3 | 100 | 80.3 |
| financial_analyst | 80.3 | 90.2 | 100 | 50.7 |
| **6 personas, 90 questions** | **83.0** | **85.1** | **100** | **63.9** |

The first three scored 57.3 on 2026-12-02, before exact totals, document notes, whole-conversation batches and
vector search. Weakest area left: recommendations (movie and travel suggestions).

## Tracing (Langfuse)

With Langfuse keys in `.env`, every LLM call is traced (`memo/tracing.py`): the exact prompt, the answer, the
model's reasoning, tokens (input / cached / output / reasoning, never counted twice) and cost. Calls are grouped
into one trace per unit of work:

| Trace | Steps inside |
|---|---|
| `chat-turn` (one per chat message; a chat = a session) | consolidate-memories, read-message-batch -> extract-memories, recall-memories, generate-reply |
| `skip-ahead` (chat clock buttons) | consolidate-memories -> summarize-faded-events |
| `ingest-memora-day` (benchmark; a run = a session) | read-message-batch -> extract-memories per batch, consolidate-memories |
| `answer-memora-question` | recall-memories, answer-question, judge-answer per check; scores fama, memory_presence_accuracy, forgetting_absence_accuracy |

Answers replayed from the disk cache are traced with `cache_hit` and zero usage. `release` = the git commit
(`+changes` if edited), so runs of different prompt versions can be compared. Tests never send traces.
`TRACING_ENABLED = False` in `memo/config.py` turns it off.

## Test set (Phase 11)

`evals/golden/v0.json`: 4 short conversations (two written like real chats, with assistant replies and long
messages) and 14 questions asked on given days. Each question has a reference answer, words `recall()` must
return, and Memora-style yes/no checks. `python scripts/run_eval.py` uploads it as the Langfuse dataset `memo-golden-v0`
and runs it as an experiment: one graph per scenario (`eval_<run>_<scenario>`, cleared and deleted, so it can be
run any number of times), the scenario's messages read up to each question's time, then recall + the chat reply
prompt. Scores per question (recall_hit, fama, presence / forgetting accuracy; judge gpt-oss-120b) and per run
(averages, fama per area, tokens per step). Compare runs in Langfuse: Datasets -> memo-golden-v0.

Baseline (2026-12-02, run baseline-3): FAMA 89.3, recall_hit 0.92, 54k system tokens + 12k judge tokens.
Runs vary by about one question (the LLM sometimes splits a batch differently), so treat +-7 FAMA as noise.
Vector search on vs off (2026-12-03): FAMA 85.7 both, same tokens: the chats are short, so words already find
everything. Two known misses: the holiday suggestion and the step-goal day count.

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
pip install -e .        # makes `memo` importable from scripts/ and demos/
```

1. **Neo4j:** in Neo4j Desktop, create a local instance (Neo4j 5 or newer) and start it.
2. **Secrets** go in `.env` in the project root (it is in `.gitignore`):
   ```
   NEO4J_PASSWORD=your-local-neo4j-password
   GROQ_API_KEY=gsk_...
   LANGFUSE_PUBLIC_KEY=pk-lf-...      # optional: tracing (Phase 10)
   LANGFUSE_SECRET_KEY=sk-lf-...
   LANGFUSE_BASE_URL=https://us.cloud.langfuse.com
   ```
   More Groq keys can be added as more lines starting with `GROQ` (used in turn when one hits its limit; note that
   Groq limits are per organisation, not per key).
3. Check: `python scripts/check_setup.py`

All other settings are variables in `memo/config.py` (`LLM_PROVIDER = "ollama"` uses a local model instead).
Scripts take no command-line arguments.

## Run

| Command | What it does | Needs |
|---|---|---|
| `streamlit run chat_app.py` | **chat with the memory**: see what each message saved, what each reply recalled, the graph, retention bars; skip time ahead to watch fading | Neo4j + LLM |
| `python demos/full_demo.py` | full demo: a 4-month conversation read by the LLM, fading, summaries, recall | Neo4j + LLM |
| `python demos/timeline_demo.py` | the forgetting curve on hand-made events, day by day | Neo4j |
| `python -m memo.decay` | print the forgetting table | nothing |
| `python scripts/run_eval.py` | our test set (`evals/golden/`) as a Langfuse experiment: scores per area + tokens per step | Neo4j + LLM + Langfuse |
| `python scripts/run_memora.py` | Memora benchmark (settings `MEMORA_*` in config), forgetting on vs off | Neo4j + LLM + `third_party/Memora` |
| `python -m pytest` | all tests | Neo4j + Groq key (those tests skip otherwise) |

Browse the graph at http://localhost:7474 with `MATCH (n {graph_id: 'demo'}) RETURN n`.

LLM answers are cached in `cache/llm/` (keyed by model + prompt), so re-runs are free. Tests use the real API,
never simulated answers. The Groq free tier allows about 200,000 tokens a day for `gpt-oss-120b`.

## Files

| File | Role |
|---|---|
| `memo/config.py` | every setting; reads secrets from `.env` |
| `memo/decay.py` | forgetting curve (`Strength`: retention, revive, forget date) |
| `memo/store.py` | the Neo4j graph: entities, relations, attributes, events, summaries |
| `memo/clock.py` | simulated clock |
| `memo/llm.py` | Groq and Ollama clients with a disk cache |
| `memo/conversation.py` | split messages into conversations (30-minute gap), pack whole conversations per batch |
| `memo/embed.py` | local embeddings (fastembed bge-small) for vector search |
| `memo/tally.py` | exact money / step totals and goal checks, computed in code |
| `memo/extract.py` | messages -> graph updates (prompt, schema, checks) |
| `memo/consolidate.py` | faded events -> summaries, then delete |
| `memo/recall.py` | question -> plain text for an LLM (graph + keywords + meaning) |
| `memo/bench/memora.py` | Memora benchmark: replay sessions, answer, judge, FAMA |
| `memo/bench/golden.py`, `memo/bench/eval_run.py` | our test set and its Langfuse experiment runner |
| `scripts/` | `check_setup.py`, `run_eval.py`, `run_memora.py` |
| `demos/` | `full_demo.py` (LLM), `timeline_demo.py` (no LLM) |
| `evals/golden/` | the test set |
| `memo/tracing.py` | Langfuse tracing: every LLM call with prompt, answer, reasoning, tokens, cost |
| `memo/chat.py`, `chat_app.py` | chat turn (save, recall, answer), clock, graph picture; the Streamlit app |

## Phases

| # | Phase | Main files |
|---|---|---|
| 0 | Setup | `memo/config.py`, `scripts/check_setup.py` |
| 1 | Forgetting math | `memo/decay.py` |
| 2 | Graph in Neo4j | `memo/store.py` |
| 3 | Events + clock | `memo/store.py`, `memo/clock.py`, `demos/timeline_demo.py` |
| 4 | LLM reads free text | `memo/llm.py`, `memo/extract.py` |
| 5 | Summarize then delete | `memo/consolidate.py` |
| 6 | Recall | `memo/recall.py` |
| 7 | Full demo + docs | `demos/full_demo.py`, this README |
| 8 | Benchmarks (Memora first; later LoCoMo, LongMemEval, REALTALK) | `memo/bench/` |
| 9 | Chat app: talk to it and watch the memory | `chat_app.py`, `memo/chat.py` |
| 10 | Tracing with Langfuse (tokens and cost per step) | `memo/tracing.py` |
| 11 | Test set + experiments | `evals/golden/v0.json`, `memo/bench/golden.py`, `memo/bench/eval_run.py`, `scripts/run_eval.py` |
| 12 | Token reduction, exact totals, documents, whole-conversation batches | `memo/tally.py`, `memo/conversation.py` |
| 13 | Vector search next to the graph | `memo/embed.py`, `memo/recall.py` |

Built in for benchmarks: every node has a `graph_id` (one per conversation), the clock follows real message dates,
and forgetting can be switched off (`FORGETTING_ENABLED = False`) to measure what it costs.

## Related work

- **Generative Agents**, Park et al. 2023 ([arXiv 2304.03442](https://arxiv.org/abs/2304.03442)): ranks memories
  by recency, importance and relevance; importance scored 1-10 by an LLM.
- **MemoryBank**, Zhong et al., AAAI 2024 ([arXiv 2305.10250](https://arxiv.org/abs/2305.10250)): Ebbinghaus
  forgetting curve `R = e^(-t/S)` for LLM memory, with recall resetting the clock.
- **Zep / Graphiti**, Rasmussen et al. 2025 ([arXiv 2501.13956](https://arxiv.org/abs/2501.13956)): knowledge graph
  where facts have time ranges.
- **Mem0**, Chhikara et al. 2025 ([arXiv 2504.19413](https://arxiv.org/abs/2504.19413)): memory layer with a graph
  variant (Mem0g).
- **A-MEM**, Xu et al., NeurIPS 2025 ([arXiv 2502.12110](https://arxiv.org/abs/2502.12110)): linked memory notes.
- **Memora**, ACL 2026 ([arXiv 2604.20006](https://arxiv.org/abs/2604.20006)): benchmark that scores both
  remembering and forgetting (Phase 8).
