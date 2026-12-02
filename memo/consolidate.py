"""Summarize faded events, then delete them (Phase 5).

    result = consolidate(store, now, llm=make_llm())

1. store.sweep(now) flags every event that is forgotten at `now` (faded = true).
2. All faded events are grouped by entity: an event goes to EVERY person (or pet, place...) in it, so an evening
   with Kishan and Jay is remembered in both their summaries. Events with only the user go to "me".
3. One LLM call per entity merges its old summary + its faded events into a new short summary:
   (:Summary {text, updated, event_count})-[:ABOUT]->(:Entity), one per entity, rewritten each time.
4. The faded events are deleted. An event is only deleted when EVERY summary it belongs to was written, so an
   LLM failure never loses a memory: its events stay flagged and the next consolidate() tries again.

Like a human memory: the details of old small events are gone, the gist stays ("Kishan often helps me out").
"""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime

from memo import config, tracing
from memo.llm import LLMError
from memo.store import MemoryStore, make_key

SCHEMA = {"type": "object", "properties": {"summary": {"type": "string"}}, "required": ["summary"],
          "additionalProperties": False}

SYSTEM_PROMPT = f"""You keep the long-term memory of a personal assistant. Some old memories have faded: the
details are about to be deleted. Merge them with the EXISTING SUMMARY into one new short summary of what the
user should still remember.

Rules:
- At most {config.SUMMARY_MAX_WORDS} words. Plain sentences, no lists.
- Write from the user's point of view ("I", "me", "my"), past tense, with rough times ("in January 2026").
- Keep the gist, patterns and anything that says something about the relationship or the user
  ("Kishan often helped me with errands"). Drop trivial one-off details.
- Keep everything that matters from the EXISTING SUMMARY. Never invent anything that is not given."""


@dataclass
class ConsolidationResult:
    flagged: list[str] = field(default_factory=list)          # event ids newly flagged by sweep
    summaries: dict[str, str] = field(default_factory=dict)   # entity name -> its new summary
    deleted: list[str] = field(default_factory=list)          # event ids deleted
    kept: list[str] = field(default_factory=list)             # faded event ids kept because a summary failed
    errors: dict[str, str] = field(default_factory=dict)      # entity name -> LLM error


def group_by_entity(events: list[dict]) -> dict[str, list[dict]]:
    """{entity name: its events}. Every participant other than me gets the event; me-only events go to me."""
    groups = defaultdict(list)
    for ev in events:
        others = [p for p in ev["participants"] if make_key(p) != make_key(config.SELF_NAME)]
        for name in others or [config.SELF_NAME]:
            groups[name].append(ev)
    return dict(groups)


def build_user_prompt(name: str, old_summary: str | None, events: list[dict]) -> str:
    about = "the user's own life" if make_key(name) == make_key(config.SELF_NAME) else name
    lines = []
    for ev in sorted(events, key=lambda e: e["created"]):
        others = [p for p in ev["participants"] if make_key(p) not in (make_key(name), make_key(config.SELF_NAME))]
        with_others = f" (also with: {', '.join(others)})" if others else ""
        lines.append(f"- {ev['created']:%d %B %Y}, importance {ev['importance']}/10: {ev['text']}{with_others}")
    return (f"SUMMARY ABOUT: {about}\n\n"
            f"EXISTING SUMMARY: {old_summary or 'none'}\n\n"
            f"FADED MEMORIES:\n" + "\n".join(lines))


def consolidate(store: MemoryStore, now: datetime, llm) -> ConsolidationResult:
    """Sweep, summarize every faded event into its entities' summaries, then delete them. `llm` needs chat_json."""
    result = ConsolidationResult(flagged=store.sweep(now))
    faded = store.events(status="faded")
    if not faded:
        return result

    # Only traced when something faded (consolidate also runs before every chat message).
    with tracing.observe("consolidate-memories", as_type="chain",
                         input={"now": f"{now:%Y-%m-%d %H:%M}",
                                "faded_events": [f"{ev['text']} ({', '.join(ev['participants'])})" for ev in faded]}
                         ) as span:
        failed = set()
        for name, events in group_by_entity(faded).items():
            old = store.get_summary(name)
            try:
                raw = llm.chat_json(SYSTEM_PROMPT, build_user_prompt(name, old["text"] if old else None, events),
                                    SCHEMA, name="summarize-faded-events",
                                    metadata={"entity": name, "events": len(events), "had_summary": bool(old)})
                text = raw.get("summary") if isinstance(raw, dict) else None
                if not isinstance(text, str) or not text.strip():
                    raise LLMError(f"empty summary: {raw!r}")
            except LLMError as e:
                result.errors[name] = str(e)
                failed |= {ev["id"] for ev in events}
                continue
            store.set_summary(name, text, now, (old["event_count"] if old else 0) + len(events))
            result.summaries[name] = " ".join(text.split())

        to_delete = [ev["id"] for ev in faded if ev["id"] not in failed]
        store.delete_events(to_delete)
        result.deleted = to_delete
        result.kept = [ev["id"] for ev in faded if ev["id"] in failed]
        span.update(output={"summaries": result.summaries, "deleted": len(result.deleted),
                            "kept": len(result.kept), "errors": result.errors},
                    level="ERROR" if result.errors else None)
    return result
