"""Run the Memora benchmark (Phase 8). Run: python scripts/run_memora.py   (needs Neo4j and the LLM)

Settings are in memo/config.py: MEMORA_PERIOD, MEMORA_PERSONAS, MEMORA_MAX_SESSIONS (a small number = cheap
smoke test), MEMORA_QUESTION_LIMIT and MEMORA_FORGETTING_MODES. Each persona x mode clears and rebuilds its own
graph (memora_<period>_<persona>_<forget|keep>). Reports go to results/memora/.

Cost: one weekly persona is ~1,200 user turns = ~120 LLM calls to read, plus ~15 answers and ~100 judge calls.
That is more than the Groq free tier gives per day for gpt-oss-120b. If the limit is hit, the run stops with a
message; run it again later: everything already answered comes from the cache, so it continues where it stopped.
"""

from memo import config, tracing
from memo.bench.memora import BenchmarkStopped, run_persona
from memo.llm import make_llm


def main() -> None:
    llm = make_llm()
    print(f"Memora {config.MEMORA_PERIOD}: personas {config.MEMORA_PERSONAS}, max sessions "
          f"{config.MEMORA_MAX_SESSIONS or 'all'}, questions {config.MEMORA_QUESTION_LIMIT or 'all'}, "
          f"LLM {config.LLM_PROVIDER}/{llm.model}\n")
    rows = []
    for persona in config.MEMORA_PERSONAS:
        for forgetting in config.MEMORA_FORGETTING_MODES:
            try:
                report = run_persona(config.MEMORA_PERIOD, persona, forgetting, llm,
                                     max_sessions=config.MEMORA_MAX_SESSIONS,
                                     question_limit=config.MEMORA_QUESTION_LIMIT)
            except BenchmarkStopped as e:
                print(f"\nSTOPPED (rate limit). Run again later; cached answers make it continue.\n  {e}")
                return
            s = report["scores"]["overall"]
            rows.append((persona, "on" if forgetting else "off", s, report["file"]))
            print()

    print(f"{'persona':<24} {'forgetting':<10} {'FAMA':>6} {'presence':>9} {'forgetting ok':>14}  report")
    for persona, mode, s, path in rows:
        fmt = lambda v: "-" if v is None else f"{v:.2f}"
        print(f"{persona:<24} {mode:<10} {s['fama']:>6} {fmt(s['memory_presence_accuracy']):>9} "
              f"{fmt(s['forgetting_absence_accuracy']):>14}  {path}")
    print(f"\nLLM calls {llm.calls}, cache hits {llm.cache_hits}. "
          "Single judge + our answer model: compare forgetting on vs off, not the paper's Table 3.")


if __name__ == "__main__":
    try:
        main()
    finally:
        tracing.flush()  # send the last traces to Langfuse
