"""Memora benchmark adapter (Phase 8). Memora: ACL 2026, arXiv 2604.20006.

    report = run_persona("weekly", "academic_researcher", forgetting=True, llm=make_llm())

For one persona of one period (weekly / monthly / quarterly):
1. Replay every session in order, day by day, at the session's date. Only the user's turns are memory; each one
   carries the start of the assistant's previous turn as context ("Yes, please update it" needs to know what).
   Each day goes through process_messages (batched), then consolidate (sweep + summaries) as the "night".
2. Answer each evaluation question on its question date: recall() gives the memory text, the LLM answers from it
   (Memora's answer prompt).
3. Judge each yes/no sub-question against the answer with Memora's judge prompt, and score FAMA with Memora's
   formula (per question, then the mean x 100 per task and overall).

Differences from the paper's Table 3 setup (so scores are NOT directly comparable to it):
- The answer model is our LLM (config.LLM_PROVIDER, temperature 0) instead of gpt-4o-mini (temperature 0.7).
- The judge is one LLM (ours) instead of a majority vote of gpt-4.1, claude-haiku-4.5 and gemini-2.5-flash.
Comparing forgetting ON vs OFF with the same answer model and judge is fair.
Memora's "forgetting" means the user deleted or updated something, not "it faded with time".

Each run uses its own graph_id (memora_<period>_<persona>_<forget|keep>) and clears it first.
"""

import json
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from memo import config, tracing
from memo.consolidate import consolidate
from memo.extract import process_messages
from memo.recall import NOTHING, recall
from memo.store import MemoryStore

TASKS = {"remembering": "Remembering", "reasoning": "Reasoning", "recommending": "Recommending"}

# Memora's answer prompt (evals/agent_eval/memory_to_answer.py, generate_answer), with recall() text as memories.
ANSWER_SYSTEM = """You are a helpful AI assistant with access to a user's personal memory system.

Your task is to answer questions based ONLY on the user's stored memories and preferences.

Guidelines:
1. Use ONLY the information from the provided memories
2. Be specific and reference actual items/preferences from memory
3. If the question is about recommendations, suggest based on similar items in memory
4. Be conversational and helpful
5. Don't make up information not in the memories"""
NO_MEMORY_ANSWER = "I don't have enough information in my memory to answer this question accurately."
ANSWER_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"],
                 "additionalProperties": False}

# Memora's judge prompt (evals/agent_eval/memory_to_answer.py, _evaluate_with_single_judge).
JUDGE_SYSTEM = """You are an expert evaluator assessing AI assistant responses. Your task is to answer a YES/NO evaluation question about a given response.

You must provide your answer in the following JSON format:
{
    "answer": "yes" or "no",
    "confidence": 0.0 to 1.0,
    "explanation": "Brief explanation of your reasoning"
}

Be objective and thorough in your evaluation."""
JUDGE_SCHEMA = {"type": "object",
                "properties": {"answer": {"type": "string", "enum": ["yes", "no"]},
                               "confidence": {"type": "number"}, "explanation": {"type": "string"}},
                "required": ["answer", "confidence", "explanation"], "additionalProperties": False}


class BenchmarkStopped(RuntimeError):
    """The LLM hit a rate limit (e.g. the daily token limit). Re-running later is cheap: answers are cached."""


# --- loading Memora's data ---

def persona_dir(period: str, persona: str) -> Path:
    return Path(config.MEMORA_DIR) / "data" / period / persona


def load_sessions(pdir: Path, max_sessions: int | None = None) -> list[dict]:
    files = sorted((pdir / "conversations").glob("session_*.json"))
    sessions = sorted((json.loads(f.read_text()) for f in files), key=lambda s: s["session_id"])
    return sessions[:max_sessions] if max_sessions else sessions


def session_messages(session: dict, context_chars: int | None = None) -> list[tuple[datetime, str]]:
    """The user's turns as [(time, text)]. Time = the session date + a few seconds per session and turn, so the
    order is kept. Each turn starts with the assistant's previous turn as context (cut to context_chars)."""
    context_chars = config.MEMORA_ASSISTANT_CONTEXT_CHARS if context_chars is None else context_chars
    base = datetime.fromisoformat(session["date"]) + timedelta(seconds=session["session_id"] * 60)
    out, last_ai = [], ""
    for turn in session["conversation"]:
        text = " ".join(turn["message"].split())
        if turn["speaker"] == "ai_agent":
            last_ai = text
            continue
        if last_ai and context_chars:
            cut = last_ai if len(last_ai) <= context_chars else last_ai[:context_chars].rsplit(" ", 1)[0] + " ..."
            text = f"[the assistant had said: {cut}] {text}"
        out.append((base + timedelta(seconds=turn["turn"]), text))
    return out


def load_questions(pdir: Path, limit: int | None = None) -> list[dict]:
    """Flat list of {id, task, question, date, evals: [{question, expected, type}]}."""
    data = json.loads(next(pdir.glob("evaluation_questions_*.json")).read_text())
    questions = []
    for key, task in TASKS.items():
        for q in data["questions"].get(key, []):
            questions.append({
                "id": q["question_id"], "task": task, "question": q["question"],
                "date": datetime.fromisoformat(q["question_date"]),
                "evals": [{"question": e["evaluation_question"], "expected": e["expected_answer"].lower(),
                           "type": e["evaluation_type"]} for e in q["evaluation"]["evaluation_questions"]],
            })
    return questions[:limit] if limit else questions


def fama_score(presence_correct: int, presence_total: int, forget_correct: int, forget_total: int) -> float:
    """Memora's FAMA (paper section 4.2): max(0, MPA - lambda * (1 - FAA)), lambda = N_forget / N_total."""
    if presence_total == 0 and forget_total == 0:
        return 0.0
    mpa = presence_correct / presence_total if presence_total else 0.0
    faa = forget_correct / forget_total if forget_total else 1.0
    lam = forget_total / (presence_total + forget_total)
    return max(0.0, mpa - lam * (1.0 - faa))


# --- the three steps ---

def _stop_if_rate_limited(errors: list[str]) -> None:
    for e in errors:
        if e and "rate limit" in e.lower():
            raise BenchmarkStopped(e)


def ingest(store: MemoryStore, sessions: list[dict], llm, log=print, on_day=None) -> dict:
    """Replay the sessions day by day: read the day's user turns, then the night's consolidation.
    on_day(stats) is called after every day (used to write the progress file)."""
    by_day = defaultdict(list)
    for session in sessions:
        by_day[session["date"]] += session_messages(session)
    stats = {"days": 0, "messages": 0, "message_errors": 0, "summaries": 0, "deleted_events": 0}
    for day, messages in sorted(by_day.items()):
        with tracing.observe("ingest-memora-day", input={"day": day, "user_turns": len(messages)},
                             metadata={"batch_size": config.MEMORA_BATCH_SIZE}) as span:
            results = process_messages(store, messages, llm, batch_size=config.MEMORA_BATCH_SIZE)
            night = datetime.fromisoformat(day) + timedelta(hours=23, minutes=59)
            result = consolidate(store, night, llm)
            errors = sum(1 for r in results if r.error)
            span.update(output={"message_errors": errors, "faded_events_summarized": len(result.deleted),
                                "store": store.stats()},
                        level="ERROR" if errors or result.errors else None)
        _stop_if_rate_limited([r.error for r in results])
        _stop_if_rate_limited(list(result.errors.values()))
        stats["days"] += 1
        stats["messages"] += len(messages)
        stats["message_errors"] += sum(1 for r in results if r.error)
        stats["summaries"] += len(result.summaries)
        stats["deleted_events"] += len(result.deleted)
        stats["last_day"] = day
        log(f"  {day}: {len(messages)} user turns, {sum(1 for r in results if r.error)} errors, "
            f"{len(result.deleted)} faded events summarized. Store: {store.stats()}")
        if on_day:
            on_day(stats, store.stats())
    stats["days_total"] = len(by_day)
    return stats


def answer_question(store: MemoryStore, question: dict, llm) -> tuple[str, str]:
    """(answer, memory text) for one question, at the end of its question date."""
    now = question["date"] + timedelta(hours=23, minutes=59)
    memory = recall(store, question["question"], now, k=config.MEMORA_RECALL_K)
    if memory == NOTHING:
        return NO_MEMORY_ANSWER, memory
    user = (f"User's Question: {question['question']}\n\nUser's Relevant Memories:\n{memory}\n\n"
            "Please provide a helpful answer based on these memories.")
    raw = llm.chat_json(ANSWER_SYSTEM, user, ANSWER_SCHEMA, name="answer-question")
    return " ".join(str(raw.get("answer", "")).split()) or NO_MEMORY_ANSWER, memory


def judge(answer: str, eval_question: str, llm, metadata: dict | None = None) -> dict:
    user = (f"Please evaluate the following AI response against the evaluation question.\n\n"
            f"AI RESPONSE TO EVALUATE:\n{answer}\n\nEVALUATION QUESTION:\n{eval_question}\n\n"
            "Provide your evaluation in JSON format with answer (yes/no), confidence (0.0-1.0), and explanation.")
    raw = llm.chat_json(JUDGE_SYSTEM, user, JUDGE_SCHEMA, name="judge-answer", metadata=metadata)
    return {"answer": str(raw.get("answer", "")).lower(), "explanation": raw.get("explanation", "")}


def evaluate(store: MemoryStore, questions: list[dict], llm, log=print, on_question=None) -> list[dict]:
    from memo.llm import LLMError
    results = []
    for q in questions:
        with tracing.observe("answer-memora-question", input=q["question"],
                             metadata={"question_id": str(q["id"]), "task": q["task"],
                                       "question_date": f"{q['date']:%Y-%m-%d}"}) as span:
            try:
                answer, memory = answer_question(store, q, llm)
                judged = [{**e, **judge(answer, e["question"], llm,
                                        {"check": e["type"], "expected": e["expected"]})} for e in q["evals"]]
            except LLMError as err:
                span.update(level="ERROR", status_message=str(err)[:500])
                _stop_if_rate_limited([str(err)])
                raise
            for j in judged:
                j["correct"] = j["answer"] == j["expected"]
            presence = [j for j in judged if j["type"] == "memory_presence"]
            forget = [j for j in judged if j["type"] == "forgetting_absence"]
            fama = fama_score(sum(j["correct"] for j in presence), len(presence),
                              sum(j["correct"] for j in forget), len(forget))
            span.update(output=answer, metadata={"missed": [j["question"] for j in judged if not j["correct"]]})
            span.score_trace(name="fama", value=round(fama * 100, 1), comment=q["task"])
            if presence:
                span.score_trace(name="memory_presence_accuracy",
                                 value=round(sum(j["correct"] for j in presence) / len(presence), 3))
            if forget:
                span.score_trace(name="forgetting_absence_accuracy",
                                 value=round(sum(j["correct"] for j in forget) / len(forget), 3))
        results.append({"id": q["id"], "task": q["task"], "question": q["question"], "date": f"{q['date']:%Y-%m-%d}",
                        "answer": answer, "memory": memory, "judged": judged, "fama": fama})
        log(f"  [{q['task']}] {q['question']}  FAMA {fama * 100:.0f}")
        if on_question:
            on_question(len(results), len(questions))
    return results


def summarize(results: list[dict]) -> dict:
    """FAMA x 100 (mean of per-question FAMA) overall and per task, plus presence / forgetting accuracy."""
    def block(rows):
        judged = [j for r in rows for j in r["judged"]]
        presence = [j for j in judged if j["type"] == "memory_presence"]
        forget = [j for j in judged if j["type"] == "forgetting_absence"]
        return {"questions": len(rows),
                "fama": round(100 * sum(r["fama"] for r in rows) / len(rows), 1) if rows else None,
                "memory_presence_accuracy": round(sum(j["correct"] for j in presence) / len(presence), 3)
                if presence else None,
                "forgetting_absence_accuracy": round(sum(j["correct"] for j in forget) / len(forget), 3)
                if forget else None}
    by_task = {task: block([r for r in results if r["task"] == task]) for task in TASKS.values()}
    return {"overall": block(results), "by_task": {t: b for t, b in by_task.items() if b["questions"]}}


def run_persona(period: str, persona: str, forgetting: bool, llm, max_sessions: int | None = None,
                question_limit: int | None = None, log=print) -> dict:
    """Ingest, answer, judge and score one persona with forgetting on or off. Writes the report to RESULTS_DIR."""
    pdir = persona_dir(period, persona)
    sessions = load_sessions(pdir, max_sessions)
    questions = load_questions(pdir, question_limit)
    graph_id = f"memora_{period}_{persona}_{'forget' if forgetting else 'keep'}"
    days_total = len({s["date"] for s in sessions})
    progress_file = Path(config.RESULTS_DIR) / "memora" / f"{graph_id}_progress.json"
    progress = {"graph_id": graph_id, "status": "reading", "days_total": days_total, "days_done": 0,
                "questions_total": len(questions), "questions_done": 0}

    def save_progress(**changes):
        progress.update(changes, llm_calls=llm.calls, llm_cache_hits=llm.cache_hits, llm_tokens=llm.tokens)
        progress_file.parent.mkdir(parents=True, exist_ok=True)
        progress_file.write_text(json.dumps(progress, indent=1, default=str))

    old_setting = config.FORGETTING_ENABLED
    config.FORGETTING_ENABLED = forgetting
    try:
        with MemoryStore(graph_id) as store:
            store.clear()
            store.add_entity(config.SELF_NAME)
            log(f"{graph_id}: {len(sessions)} sessions over {days_total} days, {len(questions)} questions. "
                f"Progress: {progress_file}")
            save_progress()
            # One benchmark run = one Langfuse session; every day and question trace carries the run settings.
            run_id = f"memora-{graph_id}-{datetime.now():%Y%m%d-%H%M%S}"
            with tracing.attributes(session_id=run_id, tags=["memora", period],
                                    metadata={"feature": "memora", "persona": persona, "period": period,
                                              "forgetting": str(forgetting), "graph_id": graph_id,
                                              "batch_size": str(config.MEMORA_BATCH_SIZE),
                                              "recall_k": str(config.MEMORA_RECALL_K)}):
                ingest_stats = ingest(store, sessions, llm, log, on_day=lambda st, store_stats: save_progress(
                    days_done=st["days"], last_day=st["last_day"], user_turns_read=st["messages"],
                    message_errors=st["message_errors"], store=store_stats))
                save_progress(status="answering and judging")
                results = evaluate(store, questions, llm, log,
                                   on_question=lambda done, total: save_progress(questions_done=done))
            store_stats = store.stats()
    except BenchmarkStopped as e:
        save_progress(status="stopped (rate limit): run again later, the finished part comes from the cache",
                      stop_reason=str(e)[:300])
        raise
    finally:
        config.FORGETTING_ENABLED = old_setting
        tracing.flush()

    report = {
        "benchmark": "memora", "period": period, "persona": persona, "forgetting": forgetting,
        "graph_id": graph_id, "llm": f"{config.LLM_PROVIDER}/{llm.model}",
        "note": "Single judge and our answer model: compare forgetting on vs off, not with the paper's Table 3.",
        "sessions": len(sessions), "max_sessions": max_sessions, "question_limit": question_limit,
        "ingest": ingest_stats, "store": store_stats, "scores": summarize(results), "results": results,
        "llm_calls": llm.calls, "llm_cache_hits": llm.cache_hits, "llm_tokens": llm.tokens,
        "settings": {"extract_prompt": config.EXTRACT_PROMPT, "batch_size": config.MEMORA_BATCH_SIZE,
                     "recall_k": config.MEMORA_RECALL_K, "reasoning_effort": config.GROQ_REASONING_EFFORT,
                     "reasoning_by_step": config.REASONING_EFFORT_BY_STEP, "release": tracing.code_version()},
    }
    # The real clock is only used to name the report file, never for memory logic.
    out = Path(config.RESULTS_DIR) / "memora" / f"{graph_id}_{datetime.now():%Y%m%d_%H%M%S}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str, ensure_ascii=False))
    report["file"] = str(out)
    save_progress(status="done", report=str(out), scores=report["scores"])
    return report
