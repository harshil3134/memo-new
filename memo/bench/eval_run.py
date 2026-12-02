"""Run our test set as a Langfuse experiment (Phase 11).

    upload_dataset()                       # evals/golden/<version>.json -> Langfuse dataset memo-golden-<version>
    result = run_experiment("baseline")    # one experiment run; scores + tokens show up in Langfuse

How a run works:
- The questions are run one at a time, in time order per scenario (the experiment runner calls a plain function
  directly, so max_concurrency=1 keeps the order). Each scenario has its own graph eval_<run>_<scenario>,
  cleared at the start and deleted at the end (config.EVAL_KEEP_GRAPHS keeps them), so runs never touch the chat
  or demo graphs and can be repeated as often as wanted.
- Before a question, the scenario's user messages up to the question time are read (config.EVAL_BATCH_SIZE per
  LLM call, each with the assistant's previous reply as context), then forgetting runs at the question time.
  Then the answer: recall() + the chat app's reply prompt (generate-reply), so the test checks the real system.
- Scores per question: recall_hit (share of `recall_contains` words found in the recalled text, no LLM),
  fama / memory_presence_accuracy / forgetting_absence_accuracy (the judge, config.EVAL_JUDGE_MODEL, with
  Memora's judge prompt). Run scores: their averages, fama per area, and tokens per step (system vs judge;
  answers replayed from the cache count with what they first cost, so prompt changes are compared fairly).
"""

import json
import re
from datetime import datetime
from pathlib import Path

from memo import config, tracing
from memo.bench.golden import load_golden, user_turns
from memo.bench.memora import fama_score, judge
from memo.chat import ANSWER_SCHEMA, ANSWER_SYSTEM, build_answer_prompt
from memo.consolidate import consolidate
from memo.extract import process_messages
from memo.llm import GroqLLM, LLMError, LLMRateLimited, make_llm
from memo.recall import recall
from memo.store import MemoryStore

# Steps of the memory system itself (what token reduction should lower); everything else is the judge.
SYSTEM_STEPS = ("extract-memories", "summarize-faded-events", "generate-reply")


def dataset_name(version: str) -> str:
    return f"{config.EVAL_DATASET_PREFIX}-{version}"


def _version(path: Path | None = None) -> str:
    return json.loads(Path(path or config.EVAL_SET).read_text())["version"]


def dataset_items(scenarios: list[dict], version: str) -> list[dict]:
    """One Langfuse dataset item per question: input = what the system is asked, expected_output = what the
    evaluators compare against, metadata = labels for filtering."""
    items = []
    for sc in scenarios:
        for q in sc["questions"]:
            items.append({
                "id": f"{dataset_name(version)}-{q['id']}",
                "input": {"scenario": sc["id"], "question": q["question"], "asked_at": f"{q['when']:%Y-%m-%d %H:%M}"},
                "expected_output": {"reference_answer": q["reference_answer"],
                                    "recall_contains": q["recall_contains"],
                                    "checks": [{k: c[k] for k in ("type", "question", "expected")}
                                               for c in q["checks"]]},
                "metadata": {"question_id": q["id"], "scenario": sc["id"], "area": q["area"], "version": version},
            })
    return items


def upload_dataset(path: Path | None = None) -> tuple[str, int]:
    """Create or update the Langfuse dataset from the file (items are upserted by id, so re-running after an edit
    updates them). Returns (dataset name, number of items)."""
    client = tracing.client()
    if client is None:
        raise RuntimeError("Langfuse is not configured: set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env")
    version = _version(path)
    name = dataset_name(version)
    client.create_dataset(name=name, description=f"memo-new test set {version} (evals/golden/{version}.json): "
                                                 "short conversations + questions with checks",
                          metadata={"version": version, "file": f"evals/golden/{version}.json"})
    items = dataset_items(load_golden(path), version)
    for it in items:
        client.create_dataset_item(dataset_name=name, id=it["id"], input=it["input"],
                                   expected_output=it["expected_output"], metadata=it["metadata"])
    tracing.flush()
    return name, len(items)


class ScenarioReplay:
    """One graph per scenario; reads its messages up to each question time, then runs forgetting."""

    def __init__(self, run_tag: str, scenarios: list[dict], llm):
        self.run_tag, self.llm = run_tag, llm
        self.scenarios = {sc["id"]: sc for sc in scenarios}
        self.stores: dict[str, MemoryStore] = {}
        self.read_until: dict[str, datetime | None] = {}
        self.message_errors = 0

    def store_at(self, scenario_id: str, when: datetime) -> MemoryStore:
        if scenario_id not in self.stores:
            store = MemoryStore(f"eval_{self.run_tag}_{scenario_id}")
            store.clear()
            store.add_entity(config.SELF_NAME)
            self.stores[scenario_id], self.read_until[scenario_id] = store, None
        store, last = self.stores[scenario_id], self.read_until[scenario_id]
        if last is not None and when < last:
            raise RuntimeError(f"{scenario_id}: questions must be asked in time order")
        turns = user_turns(self.scenarios[scenario_id], after=last, until=when)
        if turns:
            with tracing.observe("replay-messages", as_type="chain",
                                 input={"scenario": scenario_id, "messages": len(turns),
                                        "until": f"{when:%Y-%m-%d %H:%M}"}) as span:
                results = process_messages(store, turns, self.llm, batch_size=config.EVAL_BATCH_SIZE)
                errors = [r.error for r in results if r.error]
                self.message_errors += len(errors)
                span.update(output={"message_errors": len(errors)}, level="ERROR" if errors else None)
            if any("rate limit on every key" in e.lower() for e in errors):
                raise LLMRateLimited(errors[0])
        consolidate(store, when, self.llm)
        self.read_until[scenario_id] = when
        return store

    def close(self) -> None:
        for store in self.stores.values():
            if not config.EVAL_KEEP_GRAPHS:
                store.clear()
            store.close()


def _tokens(usage: dict) -> dict:
    """Per-step tokens (spent + replayed from the cache) and the system / judge totals."""
    steps = {name: u["spent"] + u["replayed"] for name, u in usage.items()}
    out = {f"tokens_{name.replace('-', '_')}": n for name, n in sorted(steps.items())}
    out["tokens_system"] = sum(n for name, n in steps.items() if name in SYSTEM_STEPS)
    return out


def run_experiment(run_name: str, description: str = "", llm=None, judge_llm=None, path: Path | None = None,
                   question_limit: int | None = None, log=print):
    """Run every question of the dataset once and score it. Returns (Langfuse ExperimentResult, report dict)."""
    from langfuse import Evaluation

    client = tracing.client()
    if client is None:
        raise RuntimeError("Langfuse is not configured: set LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY in .env")
    llm = llm or make_llm()
    judge_llm = judge_llm or GroqLLM(model=config.EVAL_JUDGE_MODEL)
    version = _version(path)
    scenarios = load_golden(path)
    order = {f"{dataset_name(version)}-{q['id']}": i
             for i, q in enumerate(q for sc in scenarios for q in sc["questions"])}
    dataset = client.get_dataset(dataset_name(version))
    items = sorted((it for it in dataset.items if it.id in order), key=lambda it: order[it.id])
    if len(items) < len(order):
        raise RuntimeError(f"dataset has {len(items)} of {len(order)} questions: run upload_dataset() first")
    items = items[:question_limit] if question_limit else items

    run_tag = re.sub(r"[^a-z0-9]+", "_", run_name.lower()).strip("_")
    replay = ScenarioReplay(run_tag, scenarios, llm)
    stopped: list[str] = []

    def task(*, item, **_):
        if stopped:  # after a rate limit every later question would fail too: don't spend more calls
            raise LLMRateLimited(stopped[0])
        question, asked_at = item.input["question"], datetime.fromisoformat(item.input["asked_at"])
        try:
            store = replay.store_at(item.input["scenario"], asked_at)
            memory = recall(store, question, asked_at)
            raw = llm.chat_json(ANSWER_SYSTEM, build_answer_prompt(question, memory, []), ANSWER_SCHEMA,
                                name="generate-reply")
        except LLMRateLimited as e:
            stopped.append(str(e))
            raise
        answer = " ".join(str(raw.get("answer", "")).split()) or "(empty answer)"
        log(f"  {item.metadata['question_id']:7} {question}\n          -> {answer}")
        return {"answer": answer, "recalled_memory": memory}

    def recall_evaluator(*, output, expected_output, **_):
        words = expected_output.get("recall_contains") or []
        if not words or not output:
            return []
        memory = output["recalled_memory"].lower()
        missing = [w for w in words if w.lower() not in memory]
        return Evaluation(name="recall_hit", value=round(1 - len(missing) / len(words), 3),
                          comment=f"missing from recall: {missing}" if missing else "all words recalled")

    def judge_evaluator(*, output, expected_output, **_):
        if not output:
            return []
        judged = []
        for c in expected_output["checks"]:
            verdict = judge(output["answer"], c["question"], judge_llm, {"check": c["type"], "expected": c["expected"]})
            judged.append({**c, **verdict, "correct": verdict["answer"] == c["expected"]})
        presence = [j for j in judged if j["type"] == "memory_presence"]
        forget = [j for j in judged if j["type"] == "forgetting_absence"]
        fama = fama_score(sum(j["correct"] for j in presence), len(presence),
                          sum(j["correct"] for j in forget), len(forget))
        missed = [f"{j['question']} (expected {j['expected']})" for j in judged if not j["correct"]]
        evals = [Evaluation(name="fama", value=round(fama * 100, 1),
                            comment="missed: " + "; ".join(missed) if missed else "all checks passed")]
        if presence:
            evals.append(Evaluation(name="memory_presence_accuracy",
                                    value=round(sum(j["correct"] for j in presence) / len(presence), 3)))
        if forget:
            evals.append(Evaluation(name="forgetting_absence_accuracy",
                                    value=round(sum(j["correct"] for j in forget) / len(forget), 3)))
        return evals

    def summary_evaluator(*, item_results, **_):
        scores: dict[str, list[float]] = {}
        for r in item_results:
            area = (r.item.metadata or {}).get("area", "?")
            for e in r.evaluations:
                scores.setdefault(f"{e.name}_avg", []).append(e.value)
                if e.name == "fama":
                    scores.setdefault(f"fama_{area}", []).append(e.value)
        evals = [Evaluation(name=name, value=round(sum(v) / len(v), 3)) for name, v in sorted(scores.items())]
        tokens = _tokens(llm.usage)
        tokens["tokens_judge"] = sum(u["spent"] + u["replayed"] for u in judge_llm.usage.values())
        evals += [Evaluation(name=name, value=n) for name, n in tokens.items()]
        return evals

    settings = {"llm": llm.model, "judge": judge_llm.model, "batch_size": str(config.EVAL_BATCH_SIZE),
                "recall_k": str(config.RECALL_K), "reasoning_effort": str(config.GROQ_REASONING_EFFORT),
                "reasoning_by_step": json.dumps(config.REASONING_EFFORT_BY_STEP),
                "extract_prompt": config.EXTRACT_PROMPT,
                "release": tracing.code_version(), "forgetting": str(config.FORGETTING_ENABLED)}
    log(f"{dataset_name(version)}: {len(items)} questions, run '{run_name}', settings {settings}")
    try:
        result = client.run_experiment(name=dataset_name(version), run_name=run_name, description=description,
                                       data=items, task=task, evaluators=[recall_evaluator, judge_evaluator],
                                       run_evaluators=[summary_evaluator], max_concurrency=1, metadata=settings)
    finally:
        replay.close()
        tracing.flush()

    report = {"run_name": run_name, "dataset": dataset_name(version), "settings": settings,
              "experiment_url": result.experiment_url, "stopped": stopped[0] if stopped else None,
              "message_errors": replay.message_errors,
              "run_scores": {e.name: e.value for e in result.run_evaluations},
              "questions": [{"id": r.item.metadata["question_id"], "area": r.item.metadata["area"],
                             "question": r.item.input["question"], "answer": (r.output or {}).get("answer"),
                             "scores": {e.name: e.value for e in r.evaluations},
                             "comments": {e.name: e.comment for e in r.evaluations}}
                            for r in result.item_results]}
    out = Path(config.RESULTS_DIR) / "eval" / f"{run_tag}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False, default=str))
    report["file"] = str(out)
    return result, report
