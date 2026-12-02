"""Chat with the memory (Phase 9): the logic behind chat_app.py, kept here so it can be tested without a UI.

One chat turn:
    1. save   process_message() reads the user's message into the graph (what was added, revived, thrown away)
    2. recall recall() picks the facts and memories relevant to the message
    3. answer the LLM replies from that recalled text + the last few chat turns, nothing else

    turn = chat_turn(store, "my cousin Riya started at Infosys", now, llm, history)
    turn["reply"], turn["saved"], turn["memory"]

Moving the clock forward: advance(store, now, llm) sweeps, summarizes faded events and deletes them.
Everything returned is plain strings/lists, so the app can store it in a JSON file.
"""

from datetime import datetime

from memo import config, tracing
from memo.consolidate import consolidate
from memo.extract import MessageResult, process_message
from memo.llm import LLMError
from memo.recall import NOTHING, feel, recall
from memo.store import MemoryStore, make_key

ANSWER_SYSTEM = """You are a friendly personal assistant with a long-term memory of the user.
Reply to the user's LATEST message. You know only what is in MEMORY (what your memory recalled for this message)
and the RECENT CHAT. In MEMORY, "I", "me" and "my" mean the user.
- If the message shares news or feelings, reply naturally and briefly.
- If it asks about something, answer from MEMORY. If MEMORY does not contain the answer, say you don't remember
  it. Never invent facts.
- A memory labelled "fading" or "faint" is one you only vaguely remember: you may say so.
- "Past facts" are no longer true: use them only when the user asks about the past.
Keep replies short: 1-4 sentences."""

ANSWER_SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}},
                 "required": ["answer"], "additionalProperties": False}


# --- 1. what a message saved ---

def _forget_text(ev: dict | None) -> str:
    if ev is None:
        return ""
    when = ev["strength"].forget_date()
    return "never fades" if when is None else f"fades on {when:%Y-%m-%d} if not mentioned again"


def describe_saved(store: MemoryStore, result: MessageResult) -> dict[str, list[str]]:
    """What process_message did, as readable lines per kind (empty kinds are left out)."""
    ex = result.extraction
    rel = lambda r: f"{r['subject']} {r['type']}{' {' + r['role'] + '}' if r.get('role') else ''} {r['object']}"
    out = {
        "entities": [f"{e['name']} ({e['kind']})" for e in ex.entities],
        "relations": [f"{rel(r)}  [{status}]" for r, status in result.relation_results],
        "details": [f"{a['entity']}.{a['key']} = {a['value']}  [{status}]" for a, status in result.attribute_results],
        "new memories": [],
        "revived memories": [],
        "ended (kept as history)": [],
        "thrown away": list(ex.dropped),
    }
    for event_id, ev in zip(result.new_event_ids, ex.new_events):
        out["new memories"].append(f"\"{ev['text']}\" (importance {ev['importance']}, "
                                   f"{_forget_text(store.get_event(event_id))})")
    for event_id in result.revived_event_ids:
        ev = store.get_event(event_id)
        if ev:
            out["revived memories"].append(f"\"{ev['text']}\" (mentioned {ev['strength'].recall_count}x, "
                                           f"{_forget_text(ev)})")
    for fact, closed in result.ended_results:
        name = f"{fact['subject']} {fact['type']} {fact['object']}" if "subject" in fact else \
            f"{fact['entity']}.{fact['key']}{' = ' + fact['value'] if fact.get('value') else ''}"
        out["ended (kept as history)"].append(f"{name}  [{'closed' if closed else 'nothing to close'}]")
    if result.error:
        out["error"] = [result.error]
    return {k: v for k, v in out.items() if v}


# --- 2-3. answer ---

def build_answer_prompt(message: str, memory: str, history: list[dict]) -> str:
    recent = history[-config.CHAT_CONTEXT_TURNS:]
    chat = "\n".join(f"{'User' if t['role'] == 'user' else 'Assistant'}: {t['text']}" for t in recent) or "(none)"
    return f"RECENT CHAT:\n{chat}\n\nMEMORY:\n{memory}\n\nLATEST MESSAGE: {message}"


def chat_turn(store: MemoryStore, message: str, now: datetime, llm, history: list[dict],
              session_id: str | None = None) -> dict:
    """Forget what has faded by now, save the message, recall for it, answer.

    Returns {reply, saved, memory, forgotten}. history = earlier turns [{role: "user"/"assistant", text}], used
    only for the answer (not saved again). Traced as one chat-turn; session_id groups the turns of one chat.
    """
    with tracing.attributes(session_id=session_id, tags=["chat"],
                            metadata={"graph_id": store.graph_id, "feature": "chat"}), \
            tracing.observe("chat-turn", input=message,
                            metadata={"simulated_now": f"{now:%Y-%m-%d %H:%M}"}) as turn:
        forgotten = _forget(store, now, llm)  # real time passes between messages too
        result = process_message(store, message, now, llm)
        saved = describe_saved(store, result)
        memory = recall(store, message, now)
        try:
            raw = llm.chat_json(ANSWER_SYSTEM, build_answer_prompt(message, memory, history), ANSWER_SCHEMA,
                                name="generate-reply", metadata={"history_turns": min(len(history),
                                                                                    config.CHAT_CONTEXT_TURNS)})
            reply = " ".join(str(raw.get("answer", "")).split()) or "(empty answer)"
        except LLMError as e:
            reply = f"(could not answer: {e})"
        turn.update(output=reply, level="ERROR" if reply.startswith("(could not answer") or result.error else None,
                    metadata={"saved": saved, "forgotten": forgotten})
    return {"reply": reply, "saved": saved, "memory": memory, "forgotten": forgotten}


# --- clock ---

def _forget(store: MemoryStore, now: datetime, llm) -> dict[str, list[str]]:
    """Run forgetting at `now`: faded events -> summaries -> deleted. Readable lines of what happened."""
    texts = {ev["id"]: ev["text"] for ev in store.events(status="live")} | \
            {ev["id"]: ev["text"] for ev in store.events(status="faded")}
    res = consolidate(store, now, llm)
    out = {"faded and deleted": [f"\"{texts.get(i, i)}\"" for i in res.deleted],
           "new summaries": [f"{name}: {text}" for name, text in res.summaries.items()],
           "kept (summary failed, will retry)": [f"\"{texts.get(i, i)}\"" for i in res.kept],
           "errors": [f"{name}: {err}" for name, err in res.errors.items()]}
    return {k: v for k, v in out.items() if v}


def advance(store: MemoryStore, now: datetime, llm, skipped_days: float = 0,
            session_id: str | None = None) -> dict[str, list[str]]:
    """The user skipped ahead in time: run forgetting at the new `now`. Traced as skip-ahead."""
    with tracing.attributes(session_id=session_id, tags=["chat"],
                            metadata={"graph_id": store.graph_id, "feature": "chat"}), \
            tracing.observe("skip-ahead", input={"skipped_days": skipped_days, "now": f"{now:%Y-%m-%d %H:%M}"}
                            ) as span:
        report = _forget(store, now, llm)
        span.update(output=report or "nothing faded")
    return report


# --- what the app shows ---

def memory_rows(store: MemoryStore, now: datetime) -> list[dict]:
    """Live events, strongest first: {text, who, importance, retention, feel, fades}."""
    rows = []
    for ev in store.events(status="live"):
        s = ev["strength"]
        when = s.forget_date()
        rows.append({"text": ev["text"], "who": ", ".join(ev["participants"]), "importance": ev["importance"],
                     "retention": round(s.retention(now), 2), "feel": feel(s.retention(now), s.permanent),
                     "mentions": s.recall_count, "fades": "never" if when is None else f"{when:%Y-%m-%d}"})
    return sorted(rows, key=lambda r: -r["retention"])


def _q(text: str) -> str:
    """A quoted DOT string; real line breaks become DOT line breaks."""
    return '"' + str(text).replace("\\", "/").replace('"', "'").replace("\n", "\\n") + '"'


def graph_dot(store: MemoryStore, now: datetime, max_events: int | None = None) -> str:
    """Graphviz DOT of the graph: entities (with up to 3 details), current relations, and the most recent live
    events as notes linked to who was involved, greener = remembered more clearly."""
    max_events = config.CHAT_GRAPH_MAX_EVENTS if max_events is None else max_events
    lines = ["digraph memory {", "rankdir=LR; bgcolor=transparent;",
             'node [fontname="Helvetica", fontsize=11, style=filled]; edge [fontname="Helvetica", fontsize=9];']
    for e in store.entities():
        attrs = store.attributes(e["name"])
        label = e["name"] + "".join(f"\n{a['key']}: {a['value'][:30]}" for a in attrs[:3])
        if len(attrs) > 3:
            label += f"\n(+{len(attrs) - 3} more)"
        colour = "#f4c430" if e["kind"] == "self" else "#cfe2ff"
        lines.append(f"{_q(e['key'])} [label={_q(label)}, "
                     f"shape=box, fillcolor=\"{colour}\", style=\"filled,rounded\"];")
    for r in store.relations():
        label = r["type"] + (f"\n{{{r['role']}}}" if r["role"] else "")
        lines.append(f"{_q(make_key(r['subject']))} -> {_q(make_key(r['object']))} [label={_q(label)}];")
    events = store.events(status="live")[-max_events:] if max_events else []
    for i, ev in enumerate(events):
        ret = ev["strength"].retention(now)
        faint, clear = (221, 221, 221), (126, 217, 87)  # grey -> green
        colour = "#" + "".join(f"{round(a + (b - a) * ret):02x}" for a, b in zip(faint, clear))
        text = ev["text"] if len(ev["text"]) <= 40 else ev["text"][:38] + "..."
        lines.append(f"ev{i} [label={_q(f'{text} ({ret:.2f})')}, shape=note, fillcolor=\"{colour}\", fontsize=9];")
        for p in ev["participants"]:
            lines.append(f"ev{i} -> {_q(make_key(p))} [style=dashed, arrowhead=none, color=gray];")
    lines.append("}")
    return "\n".join(lines)


def summary_rows(store: MemoryStore) -> list[dict]:
    return [{"about": s["name"], "summary": s["text"], "events": s["event_count"],
             "updated": f"{s['updated']:%Y-%m-%d}"} for s in store.summaries()]


def detail_rows(store: MemoryStore) -> list[dict]:
    rows = []
    for e in store.entities():
        for a in store.attributes(e["name"]):
            rows.append({"entity": e["name"], "key": a["key"], "value": a["value"],
                         "since": f"{a['valid_from']:%Y-%m-%d}"})
    return rows


__all__ = ["chat_turn", "advance", "describe_saved", "memory_rows", "graph_dot", "summary_rows", "detail_rows",
           "NOTHING"]
