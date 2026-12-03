"""Read free-text messages from the user and update the memory graph (Phase 4).

    results = process_messages(store, [(time1, "Kishan lives in Valasan."), (time2, "He has a dog.")], llm)
    result = process_message(store, "Kishan's dog Ruby got sick today", now, llm)   # a batch of one

Messages are sent in BATCHES (up to config.BATCH_SIZE per LLM call). The long instructions are then paid once per
batch instead of once per message, and the model can see who "he" or "she" is from earlier messages.

Steps for each batch:
1. Find known entity names in the messages with a cheap string match (no LLM).
2. Load the live events of those entities as candidates ("was one of these mentioned again?").
3. One LLM call with the numbered messages (with their dates) + known names + candidates + relation types.
   It returns one entry per message: entities[{name, kind}], relations[{subject, type, role, object}],
   attributes[{entity, key, value}], new_events[{text, participants, importance}], recalled_event_ids[].
4. For each message in order, at its own time, check the output (clean_output): drop unknown event ids, clamp importance to 1-10, tidy names, map
   "I"/"myself" to me, tidy relation types (new ones get custom = true), drop names and values that are
   not written in the message, and count a "new" event that repeats a known one as a mention. Then apply it:
   add entities, relations and attributes, add the events, revive recalled ones. Names are grounded in the
   message plus the earlier messages of the batch (so "He has a dog" may name Kishan from the message before).

Relations link two entities (Kishan lives_in Ahmedabad, Kishan works_at Infosys {role: CTO}). Relation types
are open: the prompt shows the core types and the types already used in the graph, and the LLM must reuse them. Attributes are plain values about one entity
(Kishan birthday = "12 March"). Events are things that happened, and they fade.
"""

import re
from dataclasses import dataclass, field
from datetime import datetime

from memo import config, tracing
from memo.conversation import new_session_starts, pack_sessions, split_sessions
from memo.llm import LLMError, LLMInvalidOutput
from memo.store import MemoryStore, make_key, make_type

KINDS_FOR_LLM = sorted(config.ENTITY_KINDS - {"self"})


def _obj(properties: dict) -> dict:
    """A JSON-schema object in the strict form Groq needs: every property required, nothing extra allowed."""
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _array(item: dict) -> dict:
    return {"type": "array", "items": item}


STRING = {"type": "string"}
MESSAGE_FIELDS = {
    # first, so the model decides it before the lists (last, it was sometimes written instead of ended_attributes)
    "document": STRING,  # the document this message dictates or changes, else "" (its words are kept verbatim)
    "entities": _array(_obj({"name": STRING, "kind": {"type": "string", "enum": KINDS_FOR_LLM}})),
    "relations": _array(_obj({"subject": STRING, "type": STRING, "role": STRING, "object": STRING})),
    "attributes": _array(_obj({"entity": STRING, "key": STRING, "value": STRING})),
    "new_events": _array(_obj({"text": STRING, "participants": _array(STRING), "importance": {"type": "integer"}})),
    "recalled_event_ids": _array(STRING),
    "ended_relations": _array(_obj({"subject": STRING, "type": STRING, "object": STRING})),
    "ended_attributes": _array(_obj({"entity": STRING, "key": STRING, "value": STRING})),
}
# One entry per message of the batch.
SCHEMA = _obj({"messages": _array(_obj({"message_number": {"type": "integer"}, **MESSAGE_FIELDS}))})

CORE_TYPE_LINES = "\n".join(f"   {t}: {meaning}" for t, meaning in config.CORE_RELATION_TYPES.items())

# The examples use made-up names (Sam, Lisa, Max, Riya), so the model does not copy names from the examples.
SYSTEM_PROMPT = f"""You update the long-term memory of a personal assistant. The USER writes MESSAGES about their
own life. You get one or more, numbered in time order with their dates. "I", "me" and "my" always mean the user,
who is called "me" in your answer.
Return JSON: "messages" has one entry per message (message_number = its number), each with the lists below.
In each entry only use what THAT message says; earlier messages in the list may only tell you who "he", "she",
"they" or "it" is. Describe each happening once, in the message where it first appears: if a later message
in the list talks about it again, do not add it again. Do not guess. Empty lists are fine.
A message may start with [the assistant had said: ...]. That is only context for the user's reply: take facts
from what the USER says, never from what the assistant said.
A line "--- new conversation ---" starts a new sitting. Within one conversation the user usually stays on one
topic: while they dictate or change a document, each message about it belongs to that document (document field
and its attributes), even when the message does not repeat the document's name.

1. entities: the people, places, pets, organisations and things this message names.
   kind is one of: {", ".join(KINDS_FOR_LLM)} (companies, schools, cars, objects = thing).
   Use the exact spelling from KNOWN ENTITIES when the message means one of them. Never list the user.
   Anyone or anything WITH a name is called just by that name: "my cousin Riya" -> Riya, "my dog Tom" -> Tom.
   Only something WITHOUT a name of its own is named after its owner, so different ones never merge:
   the user's -> "my dad", "my aunt", "my band", "my office"; someone else's -> "Sam's aunt", "Lisa's team".
   Use the same name every time: if KNOWN ENTITIES has "my band" and the message says "the band", use "my band".

2. relations: LASTING links between TWO entities: subject, type, role, object.
   type is a short snake_case name read from subject to object. REUSE an existing type whenever the meaning
   matches: first the core types below, then RELATION TYPES ALREADY USED (in the message). Never make a synonym
   of an existing type (no employed_by when works_at exists). Only if nothing fits, make a new short type
   (at most {config.MAX_RELATION_TYPE_WORDS} words, e.g. landlord_of, doctor_of, plays_in_band_with).
   Core types:
{CORE_TYPE_LINES}
   role is a TITLE or POSITION (a noun): CTO, intern, captain, guitarist, cousin, brother. Never a verb or an
   action from the message ("plays", "works", "joined"). If the message gives no title, role is "".
   Use role instead of making a new type: a cousin is relative_of with role "cousin", a CTO is works_at with
   role "CTO". Many people can work at the same organisation, each with their own role.
   "My friend Sam" -> Sam friend_of me. "Max is Sam's brother" -> Max sibling_of Sam, role "brother".
   "Sam lives in Pune" -> Sam lives_in Pune. "Sam is from Surat" -> Sam from Surat.
   "Sam has a cat called Tom" -> Sam has_pet Tom. "Sam owns a Honda" -> Sam owns Honda (a car is not a pet).
   "Lisa is my boss" -> Lisa manager_of me. "Lisa is the CEO of Acme" -> Lisa works_at Acme, role "CEO".
   Things that happened once (gave, met, watched, argued, helped) are NOT relations. They are events.
   Being given something is an event, not an owns relation.

3. attributes: LASTING plain values about one entity that are not another entity: entity, key, value.
   Only things that stay true for months or years: a birthday, a job, a hobby, a diet, an allergy.
   NEVER feelings, moods or short-term states ("upset", "tired", "really sick", "busy today"). Feelings are
   not lost: they raise the importance of the event that caused them (see 4).
   Use these keys when they fit: {", ".join(config.ATTRIBUTE_KEYS)}. Otherwise a short snake_case key.
   "Sam's birthday is 3 May" -> Sam birthday "3 May". "My mom is a teacher" -> mom job "teacher".
   "Lisa plays the violin" -> Lisa hobby "violin". "I'm allergic to nuts" -> me allergy "nuts".
   "Max loves cricket" -> Max likes "cricket". value is short and uses the message's words.
   TASKS: anything the user says they need to do, plan to do or must remember ("I need to plan the field work
   schedule", "I still have to review journal submissions") is me todo, in short imperative form ("Plan field
   work schedule"). When they say it is done, finished or no longer needed: ended_attributes me todo (and an
   event if something happened).
   DOCUMENTS: a project proposal, email, meeting, report or plan the user works on is ONE entity (kind thing)
   named by its title (an email or other document without a title: by its purpose, in the user's words; never a
   bare "email", "proposal" or "meeting notes", so two emails never merge), with
   attributes for its fields: title, subject, description, purpose, budget, timeline, status, call_to_action,
   and list fields that hold several values: objective, deliverable, stakeholder, key_point, attendee,
   recipient, agenda_item, milestone, risk, requirement, action_item. A list field gets ONE item per value:
   "The recipients are the design team and Ana" -> recipient "design team" and recipient "Ana" (two attributes,
   never one value with commas), so a later removal can end just that item. "Update the budget from $800,000 to $850,000"
   -> budget "$850,000" (the new value replaces the old). "Remove the EPA from the stakeholders" ->
   ended_attributes stakeholder "EPA". Use the exact title from KNOWN ENTITIES even when the message only says
   "the proposal" or "the meeting".
   "Lisa got the flu and I'm worried" -> no attributes (temporary), only the event.

4. new_events: things that HAPPENED. text is one short past-tense sentence from the user's point of view,
   using "I", "me", "my" for the user. Examples: "Sam helped me move my sofa", "I went hiking with Lisa",
   "My uncle passed away". participants: names from this message that took part (never "me").
   Do not put someone in an event unless the message says they were there.
   One outing or occasion is ONE event, even with several parts ("a movie, then dinner" is one event).
   Feelings the user shows about it ("so scared but fun", "I cried", "best day ever") make it more important.
   importance is 1 to 10:
   1-2  small everyday things: a small favour, a coffee, a quick chat, being given a pen, a package
   3-4  ordinary plans and outings, a normal day at work or college
   5-6  shared experiences with feelings: a movie night and dinner, an argument, a fun trip,
        a pet or friend getting sick and then getting better
   7-8  big changes: a new job, moving to a new city, a breakup, a pet dying, a serious accident
   9-10 life-defining: the user's own surgery or serious illness, a death in the family, a birth, a wedding
   If the user says "remember this", "never forget" or that it matters a lot, add 2 (at most 10).
   A lasting fact is not an event: "Sam has a cat" is only a relation, "Sam's birthday is 3 May" only an attribute.
   Moving to a new city is both a relation (lives_in) and an event.
   SPENDING AND COUNTS: every purchase and every daily count is its own event (importance 1-2), always written
   in this form with the exact number and what it was for: "I spent $3.41 on coffee", "I spent $28.50 on
   groceries", "I spent $9.84 on lunch", "I walked 14,096 steps". Say what it was for with one of these words when
   it fits: coffee, breakfast, lunch, dinner, groceries, snacks ("Speaking of breakfast, I picked up bagels for
   $5.40" -> "I spent $5.40 on breakfast bagels"). Never merge two purchases into one event, never leave out the
   amount. Goals and budgets ("keep coffee under $30 a week") are me goal attributes, not events.

5. recalled_event_ids: the ids of KNOWN EVENTS that this message talks about again OR continues: the same
   thing, trip, illness, plan or story (the package Sam helped carry has now arrived; the trip we planned
   happened). Sharing only a person is not enough: a new coffee with Sam does not recall an old coffee.
   If the message only mentions the known event again, put it ONLY here. If it also tells something NEW that
   happened (the package arrived), put the known id here AND add the new part to new_events.
   Most messages recall nothing: then the list is empty.

6. ended_relations and ended_attributes: facts that the user says are NO LONGER TRUE: they stopped liking
   something, finished or removed a to-do item, gave up a goal, left a job, moved out, broke up. Use the exact
   names, type, key and value from KNOWN FACTS when the fact is there. The fact is closed and kept as history.
   A changed preference is both: "I used to dislike jazz, now I love it" -> ended_attributes: me dislikes "jazz",
   and attributes: me likes "jazz". A single new value (a new budget, a new city) needs no ended entry: the new
   value replaces the old one by itself.

7. document: when the message dictates or changes the content of a document the user is working on (its purpose,
   recipients, points, budget, agenda, a change or a removal), the document's name, else "". Use the exact name
   from KNOWN ENTITIES when it is a known document. Every message that gives content gets it, even when it does
   not repeat the name ("The recipients are the design team and Ana" while writing an email). Such a message
   ALSO gets its fields as attributes of the document (title, agenda_item, decision, action_item, recipient, ...):
   the document field never replaces them. Small talk, thanks and questions to the assistant get "".

EXAMPLES
"My friend Sam lives in Pune and has a cat called Tom."
  -> relations: Sam friend_of me, Sam lives_in Pune, Sam has_pet Tom. new_events: none (only facts).
"My cousin Riya plays the guitar and her birthday is on 9 July."
  -> relations: Riya relative_of me, role "cousin". attributes: Riya hobby "guitar", Riya birthday "9 July".
     new_events: none.
"At Acme, Lisa is the CTO and Max is a project manager."
  -> relations: Lisa works_at Acme, role "CTO"; Max works_at Acme, role "project manager". new_events: none.
"Watched a film with Lisa, then we got pizza. It was so much fun!"
  -> new_events: "I watched a film with Lisa and then we had pizza", importance 5 (one event; fun = feelings).
"Sam helped me carry a package." -> new_events: "Sam helped me carry a package", importance 2.
"The package Sam helped me carry got delivered." (KNOWN EVENTS has [ab12cd34] Sam helped me carry a package)
  -> recalled_event_ids: ab12cd34. new_events: "The package got delivered", importance 2.
"Riya and I play in the same band." -> relations: Riya member_of my band, me member_of my band.
"Had coffee with Lisa." -> new_events: "I had coffee with Lisa", importance 2.
"Lisa and I argued about the rent, I'm annoyed." -> new_events: "I argued with Lisa about the rent", importance 5.
"Max moved to Delhi for a new job at Wipro."
  -> relations: Max lives_in Delhi, Max works_at Wipro. new_events: "Max moved to Delhi for a new job", importance 7.
"Add 'book flights' to my to-do list." -> attributes: me todo "book flights".
"I no longer need to track 'book flights', it's done." (KNOWN FACTS has me todo: book flights)
  -> ended_attributes: me todo "book flights". new_events: "I booked the flights", importance 2.
"I'm not keen on Paris anymore." (KNOWN FACTS has me likes: Paris) -> ended_attributes: me likes "Paris".
"I need to book the venue for the workshop." -> attributes: me todo "Book the venue for the workshop".
"Please add 'Annual report' to the deliverables." (KNOWN ENTITIES has Solar Grid Pilot (thing))
  -> attributes: Solar Grid Pilot deliverable "Annual report"."""

# Phase 12: the same rules in about half the tokens (fewer examples, shorter wording). Picked with
# config.EXTRACT_PROMPT = "compact"; compared to the full prompt on the test set before it becomes the default.
SYSTEM_PROMPT_COMPACT = f"""You update the long-term memory of a personal assistant from the USER's messages about
their own life (numbered, in time order, with dates). "I/me/my" = the user, called "me". Return one entry per
message (message_number). Use only what THAT message says (earlier ones only resolve he/she/they/it); describe a
happening once, where it first appears. Never guess; empty lists are fine. "[the assistant had said: ...]" is only
context: take facts from the USER's words.

entities: named people, places, pets, organisations, things; kind one of {", ".join(KINDS_FOR_LLM)}
(companies, schools, cars, objects = thing). Never the user. Exact spelling from KNOWN ENTITIES. Named -> just the
name ("my cousin Riya" -> Riya). Unnamed -> after the owner: "my dad", "my band", "Sam's aunt"; keep it the same
every time ("the band" -> "my band" if known).

relations: LASTING links between two entities: subject, type (snake_case, subject->object), role, object.
Reuse core types, then RELATION TYPES ALREADY USED; no synonyms; new type only if nothing fits (at most
{config.MAX_RELATION_TYPE_WORDS} words). Core: {", ".join(config.CORE_RELATION_TYPES)}.
role = a title noun (CTO, intern, cousin, brother) or "". Use role, not new types: cousin = relative_of role
"cousin"; "Lisa is the CEO of Acme" -> Lisa works_at Acme role "CEO"; "Lisa is my boss" -> Lisa manager_of me.
One-off actions (met, gave, watched, helped, was given) are events, not relations.

attributes: LASTING values (months/years) about one entity: entity, key, value (short, the message's words).
Keys when they fit: {", ".join(config.ATTRIBUTE_KEYS)}; else short snake_case. NEVER moods or short-term states
(they raise the event's importance instead). A long-term condition or diagnosis is an attribute (me
diagnosis "asthma"); getting sick, an injury, a surgery or a checkup is an EVENT, never an attribute.
value is the thing, not the verb: "Lisa plays the violin" -> Lisa hobby "violin"; "Max loves cricket" -> likes.
TASKS: anything the user needs/plans to do -> me todo "Short imperative" ("Plan field work schedule"); done or
dropped -> ended_attributes me todo.
DOCUMENTS (proposal, email, meeting, report, plan): one thing entity named by its title (exact KNOWN title even if
the message says "the proposal"); fields as attributes: title, description, purpose, budget, timeline, status, and
list fields objective, deliverable, stakeholder, key_point, attendee, agenda_item, milestone, risk, requirement,
action_item, recipient, call_to_action. A new value replaces the old; "remove X from stakeholders" ->
ended_attributes stakeholder "X". document = the name of the document this message dictates or changes (its
content, a change, a removal), even when the message does not repeat the name; else "".

new_events: things that HAPPENED: one short past-tense sentence with "I/my" for the user ("Sam helped me move my
sofa"); participants = names from this message who were there (never "me"). One outing = one event.
Every purchase and daily count is its own event in a fixed form with the exact number: "I spent $3.41 on coffee",
"I spent $9.84 on lunch", "I walked 14,096 steps"; name it with coffee/breakfast/lunch/dinner/groceries/snacks when it
fits ("I spent $5.40 on breakfast bagels"). Goals and budgets are me goal attributes, not events.
importance 1-10: 1-2 small everyday (coffee, small favour, package); 3-4 ordinary plans, outings, a work day;
5-6 shared experiences with feelings, an argument, a fun trip, an illness that got better; 7-8 big changes (new
job, moving city, breakup, pet dying, serious accident, a worrying diagnosis); 9-10 life-defining (the user's OWN surgery
or serious illness, even long ago; death in family, birth, wedding). Feelings raise it; "remember this" adds 2 (max 10). A lasting
fact alone is not an event; moving city is both a relation and an event.

recalled_event_ids: ids of KNOWN EVENTS this message talks about again or continues (the same trip, illness,
plan, package). Same person alone is not enough. Only a repeat -> only here; repeat + something new -> id here
AND the new part in new_events. Usually empty.

ended_relations / ended_attributes: facts the user says are NO LONGER TRUE (stopped liking, to-do done, left a
job, moved out, broke up), with exact names/type/key/value from KNOWN FACTS. Changed preference = end the old +
add the new ("used to dislike jazz, now love it" -> ended me dislikes "jazz", add me likes "jazz"). A single new
value (new budget, new city) needs no ended entry.

EXAMPLES
"My cousin Riya lives in Pune, her birthday is 9 July." -> Riya relative_of me role "cousin"; Riya lives_in Pune;
  attribute Riya birthday "9 July"; no events.
"Watched a film with Lisa, then pizza. So much fun!" -> event "I watched a film with Lisa and then we had pizza", 5.
"The package Sam helped me carry got delivered." (KNOWN EVENTS [ab12cd34] Sam helped me carry a package)
  -> recalled ab12cd34; event "The package got delivered", 2.
"Max moved to Delhi for a new job at Wipro." -> Max lives_in Delhi; Max works_at Wipro; event "Max moved to Delhi
  for a new job", 7.
"Done with 'book flights'." (KNOWN FACTS me todo: book flights) -> ended me todo "book flights"; event "I booked
  the flights", 2."""


# Plain JSON mode (fallback) does not get the schema, so the shape is spelled out.
LOOSE_HINT = ('\n\nAnswer with one JSON object: {"messages": [{"message_number": 1, "document": "", "entities": [], '
              '"relations": [], "attributes": [], "new_events": [], "recalled_event_ids": [], "ended_relations": [], '
              '"ended_attributes": []}]} with the items shaped as described above.')


def system_prompt() -> str:
    """The extraction instructions picked by config.EXTRACT_PROMPT ("full" or "compact")."""
    return SYSTEM_PROMPT_COMPACT if config.EXTRACT_PROMPT == "compact" else SYSTEM_PROMPT


@dataclass
class Extraction:
    """The LLM's answer after checking. `dropped` explains everything that was thrown away."""
    entities: list[dict] = field(default_factory=list)            # {name, kind}
    relations: list[dict] = field(default_factory=list)           # {subject, type, role, object, custom}
    attributes: list[dict] = field(default_factory=list)          # {entity, key, value}
    new_events: list[dict] = field(default_factory=list)          # {text, participants, importance}
    recalled_event_ids: list[str] = field(default_factory=list)
    ended_relations: list[dict] = field(default_factory=list)     # {subject, type, object}: no longer true
    ended_attributes: list[dict] = field(default_factory=list)    # {entity, key, value}: no longer true
    document: str | None = None  # the document this message dictates or changes (its words become a note)
    dropped: list[str] = field(default_factory=list)


@dataclass
class MessageResult:
    """What process_message did."""
    known_names: list[str]               # entity names found in the text before the LLM call
    candidate_event_ids: list[str]       # events shown to the LLM
    extraction: Extraction
    relation_results: list[tuple[dict, str]] = field(default_factory=list)   # (relation, "added"/"exists"/...)
    attribute_results: list[tuple[dict, str]] = field(default_factory=list)  # (attribute, "added"/"exists"/...)
    new_event_ids: list[str] = field(default_factory=list)
    revived_event_ids: list[str] = field(default_factory=list)
    ended_results: list[tuple[dict, int]] = field(default_factory=list)  # (ended fact, how many were closed)
    error: str | None = None             # set when the LLM failed; then nothing was changed


# --- step 1-2: what the store already knows about this message ---

def name_parts(key: str) -> list[str]:
    """The words that must be in a message for it to name this entity.

    Unnamed things are named after their owner ("my band", "kishan's aunt"), and a message usually says
    "the band" or "Kishan's aunt", so: "my band" -> ["band"]; "kishan's aunt" -> ["kishan", "aunt"];
    "my aunt's place" -> ["aunt", "place"]; anything else -> [key].
    """
    if key.startswith("my "):
        key = key[3:]
    return [part.strip() for part in key.split("'s ") if part.strip()] or [key]


def name_written(key: str, text: str) -> bool:
    """Are all parts of the name in the text as whole words ("Jay" matches "Jay's", not "Jayesh")?"""
    lowered = " ".join(text.split()).lower()
    return all(re.search(rf"(?<!\w){re.escape(part)}(?!\w)", lowered) for part in name_parts(key))


def find_known_entities(text: str, entities: list[dict]) -> list[dict]:
    """Entities named in the text (see name_written).

    The user ("me") is left out: every event involves me, so it would make every event a candidate.
    """
    return [e for e in entities if e["kind"] != "self" and name_written(e["key"], text)]


def candidate_events(store: MemoryStore, known: list[dict], limit: int | None = None) -> list[dict]:
    """Live events of the known entities, most recently recalled first, at most `limit`."""
    limit = config.MAX_CANDIDATE_EVENTS if limit is None else limit
    by_id = {}
    for e in known:
        for ev in store.events(e["name"], status="live"):
            by_id[ev["id"]] = ev
    ranked = sorted(by_id.values(), key=lambda ev: ev["strength"].last_recalled, reverse=True)
    return ranked[:limit]


def known_facts(store: MemoryStore, known: list[dict], limit: int | None = None) -> list[str]:
    """Current facts about the user and the known entities, so the LLM can end or update the exact stored fact.
    Lines like "me likes: Paris" and "Kishan works_at Infosys (role: CTO)"."""
    limit = config.MAX_KNOWN_FACTS if limit is None else limit
    lines = []
    for name in [config.SELF_NAME] + [e["name"] for e in known]:
        for a in store.attributes(name):
            lines.append(f"{name} {a['key']}: {a['value']}")
        for link in store.links(name):
            role = f" (role: {link['role']})" if link["role"] else ""
            lines.append(f"{link['subject']} {link['type']} {link['object']}{role}")
    return list(dict.fromkeys(lines))[:limit]  # no duplicates (a link between two known entities)


def build_user_prompt(messages, known: list[dict], candidates: list[dict], used_types: list[str] = (),
                      facts: list[str] = ()) -> str:
    """messages: [(time, text), ...] in time order (a plain string = one message without a date).
    used_types: relation types already in the graph that are not core types (the LLM must reuse them).
    facts: current facts (known_facts) the messages may end or update."""
    if isinstance(messages, str):
        messages = [(None, messages)]
    names = ", ".join(f"{e['name']} ({e['kind']})" for e in known) or "none"
    if candidates:
        events = "\n".join(f"[{ev['id']}] {ev['text']} (involves: {', '.join(ev['participants'])})"
                           for ev in candidates)
    else:
        events = "none"
    types = ", ".join(used_types) or "none"
    starts = new_session_starts([when for when, _ in messages])
    lines = "\n".join(("--- new conversation ---\n" if i - 1 in starts else "")
                      + f"[{i}]{f' ({when:%Y-%m-%d})' if when else ''} {text}"
                      for i, (when, text) in enumerate(messages, start=1))
    fact_lines = "\n".join(facts) or "none"
    return (f"KNOWN ENTITIES: {names}\n\nKNOWN FACTS:\n{fact_lines}\n\nKNOWN EVENTS:\n{events}\n\n"
            f"RELATION TYPES ALREADY USED: {types}\n\nMESSAGES FROM THE USER:\n{lines}")


# --- step 4a: check the LLM output ---

# "my cousin Riya", "Sam's dog Tom": an owner word + a lower-case noun + a Capitalised name -> just the name.
OWNED_NAME = re.compile(r"^(?:my|[A-Z][\w-]*'s)\s+[a-z][\w-]*\s+([A-Z].*)$")


def _clean_name(value) -> str | None:
    if not isinstance(value, str):
        return None
    name = " ".join(value.split())
    if not name:
        return None
    match = OWNED_NAME.match(name)
    if match:  # a named one: "my cousin Riya" is Riya, or she would become a second node
        name = match.group(1)
    return config.SELF_NAME if name.lower() in config.SELF_ALIASES else name


def _clean_importance(value) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    if not isinstance(value, (int, float)):
        return None
    return min(10, max(1, int(round(value))))


def _list(raw: dict, key: str, dropped: list[str]) -> list:
    value = raw.get(key, [])
    if not isinstance(value, list):
        dropped.append(f"{key}: not a list ({value!r})")
        return []
    return value


def in_message(name: str, message: str | None) -> bool:
    """Is this name written in the message (see name_written)? "me" always counts. No message = no check."""
    if message is None or name == config.SELF_NAME:
        return True
    return name_written(make_key(name), message)


def value_in_message(value: str, message: str | None) -> bool:
    """Does at least one content word of an attribute value appear in the message? No message = no check."""
    if message is None:
        return True
    words = content_words(value)
    return not words or bool(words & set(re.findall(r"\w+", message.lower())))


def content_words(text: str) -> set[str]:
    return {w for w in re.findall(r"\w+", text.lower()) if w not in config.STOPWORDS}


def overlap(a: str, b: str) -> float:
    """Jaccard overlap of the content words of two texts, 0 to 1."""
    wa, wb = content_words(a), content_words(b)
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def clean_output(raw: dict, candidates: dict[str, str], message: str | None = None,
                 known_keys: set[str] | None = None) -> Extraction:
    """Turn whatever the LLM returned into something safe to apply. Never raises on bad content.

    candidates: {event id: event text} of the events the LLM was shown.
    message: the user's message. When given, names that are not written in it are dropped (grounding).
    known_keys: entities shown to the LLM as KNOWN ENTITIES. An attribute (or ended attribute) of one of them is
        kept even if the message does not repeat the name ("update the budget" for a known project).
    """
    known_keys = known_keys or set()
    out = Extraction()
    if not isinstance(raw, dict):
        out.dropped.append(f"answer is not a JSON object: {raw!r}")
        return out

    seen_entities = set()
    for item in _list(raw, "entities", out.dropped):
        name = _clean_name(item.get("name")) if isinstance(item, dict) else None
        if name is None:
            out.dropped.append(f"entity without a name: {item!r}")
            continue
        if name == config.SELF_NAME or make_key(name) in seen_entities:
            continue  # the user is not an entity to add; duplicates are skipped
        if not in_message(name, message):
            out.dropped.append(f"entity {name!r} is not in the message")
            continue
        kind = item.get("kind")
        if kind not in KINDS_FOR_LLM:
            out.dropped.append(f"entity {name!r}: unknown kind {kind!r}, used 'thing'")
            kind = "thing"
        seen_entities.add(make_key(name))
        out.entities.append({"name": name, "kind": kind})

    seen_relations = set()
    for item in _list(raw, "relations", out.dropped):
        if not isinstance(item, dict):
            out.dropped.append(f"relation is not an object: {item!r}")
            continue
        subject, obj = _clean_name(item.get("subject")), _clean_name(item.get("object"))
        rel_type = item.get("type")
        if subject is None or obj is None or not isinstance(rel_type, str) or not rel_type.strip():
            out.dropped.append(f"incomplete relation: {item!r}")
            continue
        rel_type = make_type(rel_type)
        if len(rel_type.split("_")) > config.MAX_RELATION_TYPE_WORDS:
            out.dropped.append(f"relation type too long to be a lasting fact: {item!r}")
            continue
        custom = rel_type not in config.CORE_RELATION_TYPES
        role = item.get("role")
        role = " ".join(role.split()) if isinstance(role, str) else ""
        if len(role.split()) > config.MAX_ROLE_WORDS:
            out.dropped.append(f"role too long, left out: {role!r}")
            role = ""
        if make_key(subject) == make_key(obj):
            out.dropped.append(f"relation from {subject!r} to itself: {item!r}")
            continue
        if not (in_message(subject, message) and in_message(obj, message)):
            out.dropped.append(f"relation names someone not in the message: {item!r}")
            continue
        rel = {"subject": subject, "type": rel_type, "role": role, "object": obj, "custom": custom}
        sig = (make_key(subject), rel_type, make_key(obj), role.lower())
        if rel_type in config.SYMMETRIC:
            sig = (rel_type, *sorted([make_key(subject), make_key(obj)]), role.lower())
        if sig not in seen_relations:
            seen_relations.add(sig)
            out.relations.append(rel)

    seen_attributes = set()
    for item in _list(raw, "attributes", out.dropped):
        if not isinstance(item, dict):
            out.dropped.append(f"attribute is not an object: {item!r}")
            continue
        entity, key, value = _clean_name(item.get("entity")), item.get("key"), item.get("value")
        value = " ".join(value.split()) if isinstance(value, str) else ""
        if entity is None or not isinstance(key, str) or not key.strip() or not value:
            out.dropped.append(f"incomplete attribute: {item!r}")
            continue
        if not (in_message(entity, message) or make_key(entity) in known_keys):
            out.dropped.append(f"attribute of someone not in the message: {item!r}")
            continue
        if not value_in_message(value, message):
            out.dropped.append(f"attribute value not in the message: {item!r}")
            continue
        key = make_type(key)
        if key in config.TEMPORARY_ATTRIBUTE_KEYS:
            out.dropped.append(f"attribute {key!r} is a passing state, not a lasting fact: {item!r}")
            continue
        attr = {"entity": entity, "key": key, "value": value}
        sig = (make_key(entity), attr["key"], value.lower())
        if sig not in seen_attributes:
            seen_attributes.add(sig)
            out.attributes.append(attr)

    recalled = []
    for event_id in _list(raw, "recalled_event_ids", out.dropped):
        event_id = event_id.strip().strip("[]") if isinstance(event_id, str) else event_id
        if event_id not in candidates:
            out.dropped.append(f"recalled id not among the known events: {event_id!r}")
        elif event_id not in recalled:
            recalled.append(event_id)

    for item in _list(raw, "new_events", out.dropped):
        if not isinstance(item, dict):
            out.dropped.append(f"event is not an object: {item!r}")
            continue
        text = item.get("text")
        text = " ".join(text.split()) if isinstance(text, str) else ""
        importance = _clean_importance(item.get("importance"))
        if not text or importance is None:
            out.dropped.append(f"event without text or a numeric importance: {item!r}")
            continue
        if importance != item.get("importance"):
            out.dropped.append(f"event {text!r}: importance {item.get('importance')!r} -> {importance}")

        # Same happening as a known event? Then it is a mention of that event, not a new one.
        best = max(candidates, key=lambda i: overlap(text, candidates[i]), default=None)
        if best is not None and overlap(text, candidates[best]) >= config.DUPLICATE_OVERLAP:
            out.dropped.append(f"event {text!r} repeats known event [{best}]: counted as a mention")
            if best not in recalled:
                recalled.append(best)
            continue

        people = item.get("participants") if isinstance(item.get("participants"), list) else []
        participants = []
        for p in people:
            name = _clean_name(p)
            if not name or name == config.SELF_NAME or name in participants:
                continue
            if not in_message(name, message):
                out.dropped.append(f"event {text!r}: participant {name!r} is not in the message")
                continue
            participants.append(name)
        out.new_events.append({"text": text, "participants": participants, "importance": importance})

    out.recalled_event_ids = recalled

    for item in _list(raw, "ended_relations", out.dropped):
        subject = _clean_name(item.get("subject")) if isinstance(item, dict) else None
        obj = _clean_name(item.get("object")) if isinstance(item, dict) else None
        rel_type = item.get("type") if isinstance(item, dict) else None
        if subject is None or obj is None or not isinstance(rel_type, str) or not rel_type.strip():
            out.dropped.append(f"incomplete ended relation: {item!r}")
        elif not (in_message(subject, message) and in_message(obj, message)):
            out.dropped.append(f"ended relation names someone not in the message: {item!r}")
        else:
            out.ended_relations.append({"subject": subject, "type": make_type(rel_type), "object": obj})
    for item in _list(raw, "ended_attributes", out.dropped):
        entity = _clean_name(item.get("entity")) if isinstance(item, dict) else None
        key, value = (item.get("key"), item.get("value")) if isinstance(item, dict) else (None, None)
        value = " ".join(value.split()) if isinstance(value, str) else ""
        if entity is None or not isinstance(key, str) or not key.strip() or not value:
            out.dropped.append(f"incomplete ended attribute: {item!r}")
        elif not ((in_message(entity, message) or make_key(entity) in known_keys)
                  and value_in_message(value, message)):
            out.dropped.append(f"ended attribute not in the message: {item!r}")
        else:
            out.ended_attributes.append({"entity": entity, "key": make_type(key), "value": value})
    document = _clean_name(raw.get("document"))
    if document and make_key(document) != make_key(config.SELF_NAME):
        out.document = document  # not grounded: an untitled email is named by its purpose, in other words
    return out


ASSISTANT_PREFIX = re.compile(r"^\[the assistant had said: .*?\] ", re.DOTALL)


def user_words(text: str) -> str:
    """The user's own words: a replayed message without the "[the assistant had said: ...]" context."""
    return ASSISTANT_PREFIX.sub("", text, count=1).strip()


def match_document(store: MemoryStore, name: str) -> str:
    """The stored document `name` means: itself if it exists, else the stored thing whose name shares most of its
    words (the model may say "email on navigation latency" for a known email), else `name` (a new document)."""
    if store.get_entity(name):
        return name
    best = max(((overlap(name, e["name"]), e["name"]) for e in store.entities() if e["kind"] == "thing"),
               default=(0.0, name))
    return best[1] if best[0] >= config.DOCUMENT_MATCH_OVERLAP else name


# --- the whole thing ---

def process_message(store: MemoryStore, text: str, now: datetime, llm) -> MessageResult:
    """Read one user message and apply it (a batch of one). `llm` needs a chat_json method."""
    return process_messages(store, [(now, text)], llm)[0]


def process_messages(store: MemoryStore, messages: list[tuple[datetime, str]], llm,
                     batch_size: int | None = None) -> list[MessageResult]:
    """Read messages [(time, text), ...] in time order, at most config.BATCH_SIZE per LLM call, made of whole
    conversations (memo/conversation.py). One result per message. Every message is also kept word for word.

    Each batch sees what the earlier batches added to the store. If the model's answer for a batch does not fit
    the schema (even after asking twice), the batch is split in half and each half is sent on its own.
    """
    size = batch_size or config.BATCH_SIZE
    if config.KEEP_RAW_MESSAGES:
        for when, text in messages:
            store.add_message(text, when)
    results = []
    for batch in pack_sessions(split_sessions(messages), size):  # whole conversations, never two halves mixed
        results += _process_batch(store, batch, llm)
    return results


def _process_batch(store: MemoryStore, batch: list[tuple[datetime, str]], llm) -> list[MessageResult]:
    """One LLM call for `batch` (traced as read-message-batch; a split shows up as nested batches)."""
    with tracing.observe("read-message-batch", as_type="chain",
                         input=[{"time": f"{t:%Y-%m-%d %H:%M}", "text": text} for t, text in batch]) as span:
        results = _read_batch(store, batch, llm)
        span.update(output=[_traced_result(r) for r in results],
                    level="ERROR" if any(r.error for r in results) else None,
                    metadata={"messages": len(batch)})
        return results


def _traced_result(r: MessageResult) -> dict:
    """What one message changed, short enough to read in a trace."""
    ex = r.extraction
    out = {"relations": [f"{x['subject']} {x['type']} {x['object']} [{status}]" for x, status in r.relation_results],
           "attributes": [f"{a['entity']}.{a['key']} = {a['value']} [{status}]" for a, status in r.attribute_results],
           "new_events": [f"{e['text']} (importance {e['importance']})" for e in ex.new_events],
           "revived_events": r.revived_event_ids,
           "ended": [str(f) for f, _ in r.ended_results],
           "dropped": ex.dropped}
    if r.error:
        out["error"] = r.error
    return {k: v for k, v in out.items() if v}


def _read_batch(store: MemoryStore, batch: list[tuple[datetime, str]], llm) -> list[MessageResult]:
    all_entities = store.entities()
    known = find_known_entities(" \n ".join(text for _, text in batch), all_entities)
    # Documents being worked on, even if this batch does not repeat their names ("update the budget").
    for doc in store.entities_with_attributes(config.MAX_RECENT_DOCUMENTS):
        if doc["key"] not in {e["key"] for e in known}:
            known.append(doc)
    known_keys = {e["key"] for e in known}
    candidates = candidate_events(store, known)
    candidate_ids = [ev["id"] for ev in candidates]
    results = [MessageResult(known_names=[e["name"] for e in find_known_entities(text, all_entities)],
                             candidate_event_ids=candidate_ids, extraction=Extraction()) for _, text in batch]
    try:
        used_types = [t["type"] for t in store.relation_types() if t["type"] not in config.CORE_RELATION_TYPES]
        raw = llm.chat_json(system_prompt(), build_user_prompt(batch, known, candidates, used_types,
                                                             known_facts(store, known)), SCHEMA,
                            name="extract-memories",
                            metadata={"messages": len(batch), "known_entities": len(known),
                                      "candidate_events": len(candidates)})
    except LLMInvalidOutput:
        if len(batch) > 1:  # a shorter answer usually fits: do each half on its own
            half = len(batch) // 2
            return _process_batch(store, batch[:half], llm) + _process_batch(store, batch[half:], llm)
        # One message strict mode keeps rejecting: ask once in plain JSON mode; clean_output checks the shape.
        try:
            raw = llm.chat_json(system_prompt(), build_user_prompt(batch, known, candidates, used_types,
                                                                 known_facts(store, known)) + LOOSE_HINT,
                                SCHEMA, name="extract-memories", metadata={"messages": 1, "loose_json": True},
                                strict=False)
        except LLMError:
            for r in results:
                r.error = "the model's answer did not fit the schema, even for this message alone"
            return results
    except LLMError as e:
        for r in results:
            r.error = str(e)
        return results

    entries = {}
    for entry in raw.get("messages", []) if isinstance(raw, dict) else []:
        if isinstance(entry, dict) and isinstance(entry.get("message_number"), int):
            entries.setdefault(entry["message_number"], entry)

    # A cut-off answer (entries for messages 1-3 of 10, nothing after) must not silently drop the rest:
    # apply what came back, then send the unanswered messages again as their own batch (Phase 12).
    answered = max((n for n in entries if 1 <= n <= len(batch)), default=0)
    if answered < len(batch) and len(batch) > 1:
        if answered == 0:
            half = len(batch) // 2
            return _process_batch(store, batch[:half], llm) + _process_batch(store, batch[half:], llm)
        return (_apply_entries(store, batch[:answered], results[:answered], entries, candidates, known_keys)
                + _process_batch(store, batch[answered:], llm))
    return _apply_entries(store, batch, results, entries, candidates, known_keys)


def _apply_entries(store: MemoryStore, batch, results: list[MessageResult], entries: dict, candidates: list[dict],
                   known_keys: set) -> list[MessageResult]:
    """Check and apply the model's entry for each message of `batch`, in order."""
    known_texts = {ev["id"]: ev["text"] for ev in candidates}  # grows with events added in this batch
    aliases = {}  # generic document name -> its real name, within this batch ("email" -> "<the email's purpose>")
    for i, ((now, text), result) in enumerate(zip(batch, results), start=1):
        context = " \n ".join(t for _, t in batch[:i])  # this message and the earlier ones (for "he"/"she")
        ex = clean_output(entries.get(i, {}), known_texts, message=context, known_keys=known_keys)
        if i not in entries:
            ex.dropped.append(f"the model returned no entry for message {i}")
        _name_generic_document(ex, aliases)
        if not ex.document:
            # The model gave document fields (agenda_item, recipient, ...) but left `document` empty: the entity
            # those fields belong to is the document, so the user's words are still kept as a note.
            ex.document = next((a["entity"] for a in ex.attributes + ex.ended_attributes
                                if a["key"] in config.DOCUMENT_FIELDS
                                and make_key(a["entity"]) != make_key(config.SELF_NAME)), None)
        result.extraction = ex
        _apply(store, ex, now, result, text)
        for event_id, ev in zip(result.new_event_ids, ex.new_events):
            known_texts[event_id] = ev["text"]  # a later message repeating it counts as a mention
    return results


def _name_generic_document(ex: Extraction, aliases: dict) -> None:
    """A document called just "email" / "proposal" gets its title, subject or purpose as its name (from this
    message, or from an earlier message of the batch), so two different emails never merge into one."""
    def kind(n):  # "the email" / "my email" / "Email" -> "email"; None if the name is a real one
        if not n or not str(n).strip():
            return None
        k = make_key(n).removeprefix("the ").removeprefix("my ")
        return k if k in config.GENERIC_DOCUMENT_NAMES else None
    names = [ex.document] + [a["entity"] for a in ex.attributes + ex.ended_attributes]
    generic = next((kind(n) for n in names if kind(n)), None)
    if generic is None:
        return
    real = next((a["value"] for a in ex.attributes if kind(a["entity"]) == generic
                 and a["key"] in ("title", "subject", "purpose")), None) or aliases.get(generic)
    if not real:
        return
    aliases[generic] = real
    rename = lambda n: real if kind(n) == generic else n
    ex.document = rename(ex.document)
    for item in ex.attributes + ex.ended_attributes:
        item["entity"] = rename(item["entity"])
    for e in ex.entities:
        e["name"] = rename(e["name"])


def _apply(store: MemoryStore, ex: Extraction, now: datetime, result: MessageResult, text: str = "") -> None:
    # Ended facts first, so "I used to dislike jazz, now I love it" closes the old fact before adding the new one.
    for rel in ex.ended_relations:
        result.ended_results.append((rel, store.end_relation(rel["subject"], rel["type"], rel["object"], now)))
    for attr in ex.ended_attributes:
        result.ended_results.append((attr, store.end_attribute(attr["entity"], attr["key"], attr["value"], now)))
    kinds = {make_key(e["name"]): e["kind"] for e in ex.entities}
    for e in ex.entities:
        store.add_entity(e["name"], e["kind"])
    for rel in ex.relations:
        status = store.add_relation(rel["subject"], rel["type"], rel["object"], now,
                                    subject_kind=kinds.get(make_key(rel["subject"]), "thing"),
                                    object_kind=kinds.get(make_key(rel["object"]), "thing"),
                                    custom=rel["custom"], role=rel["role"] or None)
        result.relation_results.append((rel, status))
    for attr in ex.attributes:
        status = store.set_attribute(attr["entity"], attr["key"], attr["value"], now,
                                     kind=kinds.get(make_key(attr["entity"]), "thing"))
        result.attribute_results.append((attr, status))
    if ex.document and user_words(text):
        # The user's own words, dated, in order: nothing of a dictated document is lost to paraphrasing, and later
        # changes ("remove X from the recipients") stay after what they change.
        ex.document = match_document(store, ex.document)
        note = {"entity": ex.document, "key": "note", "value": f"{now:%Y-%m-%d %H:%M}: {user_words(text)}"}
        result.attribute_results.append((note, store.set_attribute(ex.document, "note", note["value"], now)))
    for ev in ex.new_events:
        for name in ev["participants"]:
            store.add_entity(name, kinds.get(make_key(name), "thing"))
        result.new_event_ids.append(store.add_event(ev["text"], ev["participants"], ev["importance"], now))
    for event_id in ex.recalled_event_ids:
        if store.mention_event(event_id, now) is not None:
            result.revived_event_ids.append(event_id)
