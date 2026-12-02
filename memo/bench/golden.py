"""Our own test set (Phase 11): evals/golden/<version>.json, small enough to run after every change.

A scenario is a short conversation (messages on given days) followed by questions asked on given days. Each
question has a reference answer, words recall() must return (`recall_contains`, checked without an LLM) and
yes/no checks for the judge, Memora style:
    memory_presence      something that should be in the answer          -> expected "yes"
    forgetting_absence   outdated / removed info presented as current    -> expected "no"

Messages have a speaker, "user" or "assistant". Only the user's messages go into memory, each read with the
assistant's previous reply as context (like the Memora replay), so "yes, that one" can be understood.

    scenarios = load_golden()          # config.EVAL_SET; messages and questions get real datetimes
    turns = user_turns(scenario, until=question["when"])   # [(when, text)] to feed process_messages
"""

import json
from datetime import datetime, timedelta
from pathlib import Path

from memo import config

CHECK_TYPES = {"memory_presence": "yes", "forgetting_absence": "no"}
SPEAKERS = {"user", "assistant"}


def _when(start: datetime, item: dict) -> datetime:
    hour, minute = (int(x) for x in item["time"].split(":"))
    return start + timedelta(days=item["day"], hours=hour, minutes=minute)


def load_golden(path: Path | None = None) -> list[dict]:
    """The scenarios, each message and question with a `when` datetime. Raises ValueError if the file is wrong."""
    data = json.loads(Path(path or config.EVAL_SET).read_text())
    start = datetime.fromisoformat(data["start_date"])
    problems, ids = [], set()
    for sc in data["scenarios"]:
        for item in sc["messages"] + sc["questions"]:
            item["when"] = _when(start, item)
        for m in sc["messages"]:
            if m.get("speaker", "user") not in SPEAKERS:
                problems.append(f"{sc['id']}: unknown speaker {m.get('speaker')!r}")
        times = [m["when"] for m in sc["messages"]]
        if times != sorted(times):
            problems.append(f"{sc['id']}: messages are not in time order")
        for q in sc["questions"]:
            if q["id"] in ids:
                problems.append(f"{q['id']}: duplicate question id")
            ids.add(q["id"])
            if not q["checks"]:
                problems.append(f"{q['id']}: no checks")
            for c in q["checks"]:
                if CHECK_TYPES.get(c["type"]) != c["expected"]:
                    problems.append(f"{q['id']}: check type {c['type']!r} should expect "
                                    f"{CHECK_TYPES.get(c['type'])!r}, not {c['expected']!r}")
        days = [q["when"] for q in sc["questions"]]
        if days != sorted(days):
            problems.append(f"{sc['id']}: questions are not in time order")
    if problems:
        raise ValueError("evals file problems:\n  " + "\n  ".join(problems))
    return data["scenarios"]


def user_turns(scenario: dict, after: datetime | None = None, until: datetime | None = None,
               context_chars: int | None = None) -> list[tuple[datetime, str]]:
    """The user's messages with after < when <= until, as [(when, text)]. Each starts with the assistant's previous
    reply as context (cut to context_chars, default config.MEMORA_ASSISTANT_CONTEXT_CHARS). Line breaks become
    spaces, so a long multi-paragraph message stays one message in the prompt."""
    context_chars = config.MEMORA_ASSISTANT_CONTEXT_CHARS if context_chars is None else context_chars
    out, last_reply = [], ""
    for m in scenario["messages"]:
        text = " ".join(m["text"].split())
        if m.get("speaker", "user") == "assistant":
            last_reply = text
            continue
        if last_reply and context_chars:
            cut = last_reply if len(last_reply) <= context_chars else \
                last_reply[:context_chars].rsplit(" ", 1)[0] + " ..."
            text = f"[the assistant had said: {cut}] {text}"
        last_reply = ""
        if (after is None or m["when"] > after) and (until is None or m["when"] <= until):
            out.append((m["when"], text))
    return out
