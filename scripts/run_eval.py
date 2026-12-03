"""Run our test set (evals/golden/) as a Langfuse experiment (Phase 11). Run: python scripts/run_eval.py

Needs Neo4j, the LLM and Langfuse keys in .env. Each run uses its own graphs (eval_<run>_<scenario>), cleared
first and deleted after, so it can be repeated as often as wanted. Results: printed here, saved in results/eval/,
and in Langfuse under Datasets -> memo-golden-<version> (compare runs side by side there).

Change a setting in memo/config.py (prompt, batch size, reasoning effort, ...), give the run a new RUN_NAME, run
again, and compare: the scores should stay up while tokens_system goes down.
"""

from memo import config, tracing
from memo.bench.eval_run import run_experiment, upload_dataset

RUN_NAME = "compact-prompt-resend"  # name of this run in Langfuse; use a new one for every variant you try
DESCRIPTION = ("Experiment 3b (cut-off answers now resent): compact extraction prompt (4.7k chars instead of 10.6k) + reply/summaries "
               "on low effort (experiment 2: no loss). Extraction effort stays medium.")
UPLOAD_FIRST = False      # (re)upload evals/golden/<version>.json to the Langfuse dataset before running
QUESTION_LIMIT = None     # None = every question; a number = only the first N (a cheap smoke test)
# Settings for this run only: they override memo/config.py while the run lasts. {} = the current system.
SETTINGS = {
    "REASONING_EFFORT_BY_STEP": {"generate-reply": "low", "summarize-faded-events": "low"},
    "EXTRACT_PROMPT": "compact",
}


def main() -> None:
    for name, value in SETTINGS.items():
        if not hasattr(config, name):
            raise SystemExit(f"SETTINGS: memo/config.py has no setting {name}")
        setattr(config, name, value)
        print(f"setting {name} = {value!r}")
    if UPLOAD_FIRST:
        name, n = upload_dataset()
        print(f"Dataset {name}: {n} questions uploaded ({config.EVAL_SET.name})\n")
    result, report = run_experiment(RUN_NAME, DESCRIPTION, question_limit=QUESTION_LIMIT)

    print("\nPer question:")
    for q in report["questions"]:
        s = q["scores"]
        fmt = lambda k: "-" if k not in s else f"{s[k]:g}"
        print(f"  {q['id']:7} {q['area']:16} fama {fmt('fama'):>5}  recall {fmt('recall_hit'):>5}  {q['question']}")
        if s.get("fama", 100) < 100:
            print(f"          {q['comments'].get('fama')}")
    print("\nRun scores:")
    for name, value in report["run_scores"].items():
        print(f"  {name:32} {value:,}" if isinstance(value, int) else f"  {name:32} {value}")
    if report["stopped"]:
        print(f"\nSTOPPED (rate limit): {report['stopped'][:200]}\nRun again later; cached answers replay for free.")
    print(f"\nReport: {report['file']}\nLangfuse: {report['experiment_url']}")


if __name__ == "__main__":
    try:
        main()
    finally:
        tracing.flush()
