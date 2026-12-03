"""Recall (Phase 6): turn a question into plain text from the graph, for an LLM to answer from.

    text = recall(store, "Where does Kishan live now?", now)     # what is relevant to a question
    text = about(store, "Kishan", now)                           # everything about one entity

recall():
1. Focus = the entities the question names (same name matching as extract.py), plus documents most of whose
   name words are in the question (document_matches). The user ("me") is added when
   the question says I / me / my, or when it names nobody.
2. Scope = the focus + their 1-hop neighbours (current links), e.g. Kishan -> his brother Jay, his dog Ruby.
   The user is never a neighbour (every event involves the user, so that would pull in every memory).
3. Memories = live events that involve anyone in scope, ranked by
       score = retention(now) x importance/10 x relevance
       relevance = 1.0 if the event involves a focus entity, else config.RECALL_NEIGHBOUR_WEIGHT,
                   + config.RECALL_WORD_BONUS for each content word it shares with the question,
                   + config.RECALL_VECTOR_WEIGHT x its closeness in meaning (vector search, Phase 13,
                     embed.closeness: 0 at the median similarity for this question, 1 for the best).
   Live events outside the scope that are close in meaning join too (at most config.RECALL_VECTOR_K), so a
   question that names nobody still finds "walked Bruno the dog" for "my pup". The top k are kept.
4. Facts about the focus: current links (with roles and since when), past links (history), attributes, and the
   summaries of their faded events.
   Facts of other entities that are close in meaning join the details (config.RECALL_VECTOR_FACTS).
5. Questions about money, steps or goals also get exact totals computed in code (memo/tally.py).
6. Questions asking for a document ("Write the meeting notes for ...") also get the original conversations about
   it, word for word (document_conversations), so a detail the extraction misfiled is still there.

Recall never revives a memory: only a real mention in the conversation does (extract.py). So asking about
something does not change what is remembered.
"""

import re
from datetime import datetime

from memo import config, embed, tally, tracing
from memo.conversation import split_sessions
from memo.extract import content_words, find_known_entities, name_parts, user_words
from memo.store import MemoryStore, make_key

SELF_WORDS = re.compile(r"\b(i|me|my|mine|myself)\b", re.IGNORECASE)
NOTHING = "No memories found for this question."


# --- small helpers ---

def _who(name: str) -> str:
    return "the user" if make_key(name) == make_key(config.SELF_NAME) else name


def feel(retention: float, permanent: bool = False) -> str:
    """How sure a memory feels: permanent / clear / fading / faint."""
    if permanent:
        return "permanent"
    if retention >= config.RECALL_CLEAR:
        return "clear"
    return "fading" if retention >= config.RECALL_FADING else "faint"


def describe_link(link: dict) -> str:
    """'Kishan works at Infosys (role: CTO) [since 2026-02-06]' or '... [2026-01-01 to 2026-01-21, no longer true]'"""
    text = f"{_who(link['subject'])} {link['type'].replace('_', ' ')} {_who(link['object'])}"
    if link["role"]:
        text += f" (role: {link['role']})"
    if link["current"]:
        return f"{text} [since {link['valid_from']:%Y-%m-%d}]"
    return f"{text} [{link['valid_from']:%Y-%m-%d} to {link['valid_to']:%Y-%m-%d}, no longer true]"


def describe_event(ev: dict, now: datetime) -> str:
    """'2026-01-04: I watched a horror movie with Kishan (with: Kishan; fading)'"""
    s = ev["strength"]
    others = [p for p in ev["participants"] if make_key(p) != make_key(config.SELF_NAME)]
    with_who = f"with: {', '.join(others)}; " if others else ""
    return f"{ev['created']:%Y-%m-%d}: {ev['text']} ({with_who}{feel(s.retention(now), s.permanent)})"


# --- what the question is about ---

DOCUMENT_WORDS = {"write", "email", "e-mail", "proposal", "project", "meeting", "notes", "note", "report",
                  "document", "draft", "post", "about", "titled"}


def document_matches(store: MemoryStore, question: str) -> list[dict]:
    """Documents (entities with attributes) the question is about, best first, at most 2. A document matches when
    most of its name words are in the question, or when most of the question's words are in what is stored on it
    (name, fields, the user's notes): "Write an email about: <purpose>" finds the email even under another name."""
    q = content_words(question) - DOCUMENT_WORDS
    scored = []
    for e in store.entities_with_attributes(limit=500):
        name = content_words(e["name"])
        stored = name | {w for a in store.attributes(e["name"]) for w in content_words(a["value"])}
        by_name = len(name & q) / len(name) if len(name) >= 2 else 0.0
        by_content = len(stored & q) / len(q) if len(q) >= 3 else 0.0
        score = max(by_name, by_content)
        if score >= config.RECALL_DOCUMENT_SHARE:
            scored.append((score, len(stored & q), e))
    return [e for *_, e in sorted(scored, key=lambda x: (-x[0], -x[1]))[:2]]


DOCUMENT_REQUEST = re.compile(r"\b(write|draft|compose|prepare|create|update|redo)\b.*\b(email|e-mail|proposal|"
                              r"notes|report|post|letter|document|memo|agenda|minutes|plan)\b", re.IGNORECASE)


def document_conversations(store: MemoryStore, question: str) -> list[str]:
    """For a question asking for a document: the original conversations about it, oldest first, word for word.
    A conversation is about it when one of its messages holds most of the question's title words (the sitting
    where it was dictated, and later ones that change it); the whole conversation is returned, because the
    messages after "The meeting was about X" ("The agenda was ...") do not repeat X. Never more than
    config.RECALL_CONVERSATION_MAX lines (the newest are kept: later changes matter)."""
    if not DOCUMENT_REQUEST.search(question):
        return []
    title = content_words(question) - DOCUMENT_WORDS
    if len(title) < 2:
        return []
    lines = []
    for session in split_sessions(store.messages(), when=lambda m: m["time"]):
        if any(len(content_words(user_words(m["text"])) & title) / len(title) >= config.RECALL_CONVERSATION_SHARE
               for m in session):
            lines += [f"{m['time']:%Y-%m-%d %H:%M}: {m['text']}" for m in session]
    return lines[-config.RECALL_CONVERSATION_MAX:]


def focus_entities(store: MemoryStore, question: str) -> list[dict]:
    """The entities the question names (and documents it describes), plus me when it says I/me/my or names
    nobody."""
    entities = store.entities()
    focus = find_known_entities(question, entities)
    focus += [d for d in document_matches(store, question) if d["key"] not in {e["key"] for e in focus}]
    if SELF_WORDS.search(question) or not focus:
        focus += [e for e in entities if e["kind"] == "self"]
    return focus


def without_words(text: str, words: set[str]) -> str:
    """The text with these words (any case, with a possessive 's) removed: names before embedding a question."""
    if not words:
        return text
    pattern = r"\b(" + "|".join(re.escape(w) for w in sorted(words, key=len, reverse=True)) + r")('s)?\b"
    return " ".join(re.sub(pattern, " ", text, flags=re.IGNORECASE).split())


def rank_events(events: list[dict], now: datetime, focus_keys: set[str], question_words: set[str],
                closeness: dict[str, float] | None = None, scope_keys: set[str] | None = None) -> list[tuple]:
    """[(score, event)], best first. See the module docstring for the score. closeness = {event id: 0..1} from
    vector search. An event outside scope_keys (it joined by meaning only) starts from relevance 0."""
    closeness = closeness or {}
    ranked = []
    for ev in events:
        keys = {make_key(p) for p in ev["participants"]}
        if keys & focus_keys:
            relevance = 1.0
        elif scope_keys is None or keys & scope_keys:
            relevance = config.RECALL_NEIGHBOUR_WEIGHT
        else:
            relevance = 0.0
        relevance += config.RECALL_WORD_BONUS * len(content_words(ev["text"]) & question_words)
        relevance += config.RECALL_VECTOR_WEIGHT * closeness.get(ev["id"], 0.0)
        score = ev["strength"].retention(now) * ev["importance"] / 10 * relevance
        ranked.append((score, ev))
    return sorted(ranked, key=lambda pair: (-pair[0], pair[1]["created"]))


# --- recall ---

def recall(store: MemoryStore, question: str, now: datetime, k: int | None = None) -> str:
    """Plain text with the facts and memories relevant to `question` at time `now`. Changes nothing.
    Traced as recall-memories (a retriever step)."""
    k = config.RECALL_K if k is None else k
    with tracing.observe("recall-memories", as_type="retriever", input=question,
                         metadata={"k": k, "now": f"{now:%Y-%m-%d %H:%M}", "graph_id": store.graph_id}) as span:
        text, info = _recall(store, question, now, k)
        span.update(output=text, metadata=info)
        return text


def _recall(store: MemoryStore, question: str, now: datetime, k: int) -> tuple[str, dict]:
    focus = focus_entities(store, question)
    focus_keys = {e["key"] for e in focus}

    # The user is never added as a neighbour: every event involves the user, so that would pull in everything.
    scope = {e["key"]: e["name"] for e in focus}
    for e in focus:
        for n in store.neighbours(e["name"]):
            if make_key(n["other"]) != make_key(config.SELF_NAME):
                scope.setdefault(make_key(n["other"]), n["other"])

    events = {}
    for name in scope.values():
        for ev in store.events(name, status="live"):
            events[ev["id"]] = ev

    name_words = {w for e in focus for part in name_parts(e["key"]) for w in part.split()}

    # Vector search (Phase 13): how close every live event is in meaning; close ones outside the scope join.
    # Names are taken out of the question first: the focus already handles them, and a shared name would make
    # every event about that person look close ("Kishan's brother ... college" ~ "Kishan ... package").
    other_names = {w for e in focus if e["kind"] != "self" for part in name_parts(e["key"]) for w in part.split()}
    vector = embed.query(without_words(question, other_names)) if config.VECTOR_SEARCH else None
    close, joined = {}, 0
    if vector is not None:
        close = embed.closeness(store.similar_events(vector))  # best first
        outside = [i for i, c in close.items() if i not in events and c >= config.RECALL_VECTOR_JOIN]
        for event_id in outside[:config.RECALL_VECTOR_K]:
            if (ev := store.get_event(event_id)) is not None:
                events[event_id] = ev
                joined += 1

    question_words = content_words(question) - name_words  # names already count through the focus
    top = [ev for _, ev in rank_events(list(events.values()), now, focus_keys, question_words,
                                       close, scope_keys=set(scope))[:k]]

    current, past, seen = [], [], set()
    for e in focus:
        for link in store.links(e["name"], include_past=True):
            sig = (link["subject"], link["type"], link["object"], link["valid_from"])
            if sig not in seen:
                seen.add(sig)
                (current if link["current"] else past).append(describe_link(link))
    attributes = [f"{_who(e['name'])} {a['key'].replace('_', ' ')}: {a['value']}"
                  for e in focus for a in store.attributes(e["name"])]
    related = []  # facts of other entities that are close in meaning (Phase 13)
    if vector is not None:
        facts = store.similar_attributes(vector)
        for a, c in zip(facts, embed.closeness([a["similarity"] for a in facts])):
            if c < config.RECALL_VECTOR_FACT_JOIN:
                break
            line = f"{_who(a['name'])} {a['key'].replace('_', ' ')}: {a['value']}"
            if make_key(a["name"]) not in focus_keys and line not in related:
                related.append(line)
        related = related[:config.RECALL_VECTOR_FACTS]
    summaries = [f"About {_who(e['name'])}: {s['text']}" for e in focus if (s := store.get_summary(e["name"]))]

    # Money and step counts: exact sums from code over every live memory of the user, not only the top k.
    counts = []
    if tally.wants_totals(question):
        goals = [a["value"] for a in store.attributes(config.SELF_NAME) if a["key"] == "goal"]
        counts = tally.totals(store.events(config.SELF_NAME, status="live"), now, goals)

    conversations = document_conversations(store, question)

    sections = [("Facts", current), ("Past facts (no longer true)", past), ("Details", attributes),
                ("Related details (close in meaning to the question)", related),
                ("Original conversations about this document (the user's own words, oldest first; later messages "
                 "change or remove what earlier ones said)", conversations),
                ("Totals (computed exactly from all memories: use these numbers, do not add up yourself)", counts),
                ("Memories (most relevant first)", [describe_event(ev, now) for ev in top]),
                ("Older memories (summaries of faded events)", summaries)]
    body = [f"{title}:\n" + "\n".join(f"- {line}" for line in lines) for title, lines in sections if lines]
    info = {"focus": [e["name"] for e in focus], "scope": len(scope), "live_events_in_scope": len(events),
            "memories_returned": len(top), "facts": len(current), "past_facts": len(past),
            "details": len(attributes), "summaries": len(summaries), "totals": len(counts),
            "conversation_lines": len(conversations), "vector_search": vector is not None,
            "events_joined_by_meaning": joined, "related_details": len(related)}
    if not body:
        return NOTHING, info
    header = (f"Memory for the question: {question}\nToday: {now:%Y-%m-%d}. "
              f'In memories, "I", "me" and "my" mean the user.')
    return header + "\n\n" + "\n\n".join(body), info


def about(store: MemoryStore, name: str, now: datetime) -> str:
    """Everything known about one entity: links, history, details, live memories with retention, summary."""
    entity = store.get_entity(name)
    if entity is None:
        return f"Nothing is known about {name}."
    links = store.links(entity["name"], include_past=True)
    current = [describe_link(link) for link in links if link["current"]]
    past = [describe_link(link) for link in links if not link["current"]]
    details = [f"{a['key'].replace('_', ' ')}: {a['value']}" for a in store.attributes(entity["name"])]
    memories = []
    for ev in sorted(store.events(entity["name"], status="live"), key=lambda e: e["created"], reverse=True):
        s = ev["strength"]
        strength = "never fades" if s.permanent else f"retention {s.retention(now):.2f}"
        memories.append(f"{ev['created']:%Y-%m-%d}: {ev['text']} (importance {ev['importance']}, {strength})")
    summary = store.get_summary(entity["name"])

    lines = [f"About {_who(entity['name'])} ({entity['kind']}). Today: {now:%Y-%m-%d}."]
    for title, items in [("Links", current), ("History", past), ("Details", details), ("Memories", memories)]:
        if items:
            lines.append(f"\n{title}:\n" + "\n".join(f"- {item}" for item in items))
    if summary:
        lines.append(f"\nOlder memories (summary of {summary['event_count']} faded events): {summary['text']}")
    if len(lines) == 1:
        lines.append("Nothing else is known yet.")
    return "\n".join(lines)
