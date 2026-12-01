# memo-new

A memory for a conversational assistant that works a bit like a human brain: a **graph** centred on you,
where memories **fade over time**, come back stronger when you **talk about them again**, and very important
ones **never fade**.

Status: **Phase 1 (forgetting math) done**. See [Phases](#phases) and the detailed build plan in [PLAN.md](PLAN.md).

## The idea

```
            friend_of                 lives_in
   Kishan ─────────────► me    Kishan ─────────► Valasan
     ▲                   ▲     Kishan ─has_pet─► Ruby (dog)
     │ brother_of        │ friend_of
    Jay ─────────────────┘

   [event] "Kishan helped me deliver a package"   (low impact, fades in ~1-2 weeks)
   [event] "Kishan and I watched a horror movie"   (mid impact, lasts ~2 months)
   [event] "I had head surgery when I was 8"       (very high impact, permanent)
```

Three kinds of things live in the graph:

| Kind | Examples | Fades? |
|---|---|---|
| **Entities** (nodes) | me, Kishan, Jay, Ruby, Valasan | no |
| **Relations / facts** (edges) | Kishan friend_of me, Kishan lives_in Valasan | no, but they get **updated**: if Kishan moves, the old fact gets an end date and stays as history |
| **Events** (nodes linked to people) | "watched a horror movie" | **yes**, following the forgetting curve |

## Forgetting curve

Each event has a stability `S` (in days) and a retention (memory strength):

```
retention = exp(-days_since_last_mention / S)
```

- **Importance 1-10 sets the starting S.** Low impact gives a small S (fades in ~1-2 weeks), mid impact a larger S
  (~2 months), and importance >= 9 is permanent.
- **Mentioning a memory again** resets its clock and doubles S, like spaced repetition. A memory you bring up
  a few times lasts much longer.
- **Below retention 0.1 the memory has faded.** Faded events about a person get **summarized** by the LLM into
  one short note on that person (e.g. "Kishan often helps me with errands"), and then the details are deleted.

How long each importance level lasts (`python -m memo.decay`, numbers set in `memo/config.py`):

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

## Reading free text

A local LLM (Ollama, `qwen2.5:7b-instruct`) reads normal sentences like *"Kishan's brother Jay is also my friend"* and
pulls out the people, relations, facts and events, with an impact score. It also decides whether a message
**brings up an old memory** (which revives it) or adds a new one.

## Recall

Memories are ranked by `retention × importance × relevance`, plus the people linked to whoever you named.

## Phases

Built one phase at a time; each phase is reviewed before the next.

| # | Phase | Main files |
|---|---|---|
| 0 | Setup: repo, venv, Neo4j Desktop + Ollama check | `memo/config.py`, `check_setup.py` |
| 1 | Forgetting math (plain Python) | `memo/decay.py`, `tests/test_decay.py` |
| 2 | Graph in Neo4j: entities, relations, fact history | `memo/store.py`, `main.py` |
| 3 | Events + clock: fading, revival, permanent | `memo/store.py`, `main.py` |
| 4 | LLM reads free text | `memo/llm.py`, `memo/extract.py` |
| 5 | Summarize then delete | `memo/consolidate.py` |
| 6 | Recall | `memo/recall.py` |
| 7 | Full demo + docs | `main.py`, README |
| 8 | Benchmarks (Memora first; later LoCoMo, LongMemEval, REALTALK) | `memo/bench/` |

Built in for benchmarks: every node has a `graph_id` (one per conversation), the clock can follow real message
dates, and forgetting can be switched off to measure what it costs.

## Setup

```bash
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Neo4j: in **Neo4j Desktop**, create a local instance (Neo4j 5), set its password, and start it. Put that password in
`NEO4J_PASSWORD` in `memo/config.py`. Browse the graph at http://localhost:7474.

```bash
ollama serve              # in another terminal, if not already running
python check_setup.py
python -m pytest          # tests
python -m memo.decay      # print the forgetting table
```

All settings live in `memo/config.py`; scripts take no command-line arguments.

## Related work

- **Generative Agents**, Park et al. 2023 ([arXiv 2304.03442](https://arxiv.org/abs/2304.03442)): ranks memories
  by recency, importance and relevance.
- **MemoryBank**, Zhong et al., AAAI 2024 ([arXiv 2305.10250](https://arxiv.org/abs/2305.10250)): Ebbinghaus
  forgetting curve for LLM memory.
- **Zep / Graphiti**, Rasmussen et al. 2025 ([arXiv 2501.13956](https://arxiv.org/abs/2501.13956)): knowledge graph
  where facts have time ranges.
- **Mem0**, Chhikara et al. 2025 ([arXiv 2504.19413](https://arxiv.org/abs/2504.19413)): memory layer with a graph
  variant (Mem0g).
- **A-MEM**, Xu et al., NeurIPS 2025 ([arXiv 2502.12110](https://arxiv.org/abs/2502.12110)): linked memory notes.
- **Memora**, ACL 2026 ([arXiv 2604.20006](https://arxiv.org/abs/2604.20006)): benchmark that scores both
  remembering and forgetting (planned for Phase 8).
