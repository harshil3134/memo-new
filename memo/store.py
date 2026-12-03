"""The memory graph in Neo4j: entities as nodes, relations and facts as edges with history (Phase 2),
attributes (plain values like a birthday or a job, with history), and events that fade on the forgetting
curve (Phase 3).

    (:Entity {graph_id, name, key, kind})
    (subject)-[:REL {type, role, custom, valid_from, valid_to, current}]->(object)
    (:Entity)-[:HAS_ATTR]->(:Attribute {graph_id, key, value, value_key, valid_from, valid_to, current})
    (:Summary {graph_id, about, text, updated, event_count})-[:ABOUT]->(:Entity)   one per entity (Phase 5)
    (:Event {graph_id, id, text, created, faded, faded_at,
             importance, stability, last_recalled, recall_count})-[:INVOLVES]->(:Entity)
    Event, Attribute and Summary also carry `embedding` (Phase 13, config.VECTOR_SEARCH): a normalised vector of
    their text (an attribute as "<entity> <key>: <value>"), searched with similar_events / similar_attributes.

- key = the name, lower-cased with spaces tidied. Matching uses key, so "Kishan" and "kishan" are one node.
- One edge label REL, with the relation in the `type` property, because Cypher can't take a relationship
  type as a query parameter (without the APOC plugin).
- A fact is never deleted when it changes: the old edge gets current = false and valid_to = the change date.
  Relation types are open: the LLM may name new ones. custom = true marks a type that is not one of
  config.CORE_RELATION_TYPES. role is an optional detail of the link (works_at {role: "CTO"}); a new role on
  the same link closes the old edge, so role changes have history too.
- Attributes work the same way: a new value for a single-valued key (e.g. job) closes the old one.
  Keys in config.MULTI_VALUED_ATTRIBUTES (e.g. hobby) can hold several current values.
- Every query filters on graph_id, so many conversations can share one database.
- Time (`now`) is always passed in by the caller. This file never reads the real clock.
- Events: the last four properties are a decay.Strength. A permanent event (stability = inf) is stored with no
  stability property (null), because "null = never fades" is easy to read and to query (`IS NULL`).
- Every event INVOLVES "me" plus its participants. sweep() only flags forgotten events (faded = true);
  memo/consolidate.py then folds them into each person's Summary and deletes them (Phase 5).
"""

import hashlib
import itertools
import math
import time
from datetime import datetime

from neo4j import GraphDatabase

from memo import config, embed
from memo.decay import Strength


def make_key(name: str) -> str:
    """'  Kishan  Patel ' -> 'kishan patel'"""
    key = " ".join(name.split()).lower()
    if not key:
        raise ValueError("entity name is empty")
    return key


def make_type(rel_type: str) -> str:
    """'Lives In' -> 'lives_in'"""
    t = "_".join(rel_type.split()).lower()
    if not t:
        raise ValueError("relation type is empty")
    return t


def _native(value):
    """Neo4j returns its own DateTime type; turn it back into a Python datetime."""
    return value.to_native() if hasattr(value, "to_native") else value


def _vector(text: str) -> list[float] | None:
    """The embedding stored with a new node, or None when vector search is off (Phase 13)."""
    return embed.passage(text) if config.VECTOR_SEARCH else None


def attribute_text(name: str, key: str, value: str) -> str:
    """What an attribute's embedding is made from: 'Kishan birthday: 12 March'."""
    return f"{name} {key.replace('_', ' ')}: {value}"


def strength_to_props(s: Strength) -> dict:
    """Strength -> node properties. inf is stored as null (no property)."""
    return {"importance": s.importance, "stability": None if s.permanent else s.stability,
            "last_recalled": s.last_recalled, "recall_count": s.recall_count}


def strength_from_props(p: dict) -> Strength:
    """Node properties -> Strength. A missing stability means permanent."""
    stability = p.get("stability")
    return Strength(importance=p["importance"], stability=math.inf if stability is None else float(stability),
                    last_recalled=_native(p["last_recalled"]), recall_count=p["recall_count"])


class MemoryStore:
    def __init__(self, graph_id: str = config.DEFAULT_GRAPH_ID):
        self.graph_id = graph_id
        self._driver = GraphDatabase.driver(config.NEO4J_URI, auth=(config.NEO4J_USER, config.NEO4J_PASSWORD))
        self._driver.verify_connectivity()
        # One node per (graph_id, key). This also creates an index, which makes the lookups fast.
        self._run("CREATE CONSTRAINT entity_key IF NOT EXISTS "
                  "FOR (e:Entity) REQUIRE (e.graph_id, e.key) IS UNIQUE")
        self._run("CREATE CONSTRAINT event_id IF NOT EXISTS "
                  "FOR (ev:Event) REQUIRE (ev.graph_id, ev.id) IS UNIQUE")
        self.add_entity(config.SELF_NAME)

    # --- housekeeping ---

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _run(self, cypher: str, **params) -> list:
        """Run one query with $graph_id always available. Returns the result rows."""
        records, _, _ = self._driver.execute_query(cypher, graph_id=self.graph_id, **params)
        return records

    def clear(self) -> None:
        """Delete every node (and its edges) of this graph_id. Other graphs are not touched."""
        self._run("MATCH (n {graph_id: $graph_id}) DETACH DELETE n")

    def stats(self) -> dict:
        rows = self._run("""
            MATCH (n {graph_id: $graph_id})
            OPTIONAL MATCH (n)-[r:REL]->()
            RETURN count(DISTINCT n) AS nodes, count(DISTINCT CASE WHEN n:Event THEN n END) AS events,
                   count(DISTINCT CASE WHEN n:Attribute THEN n END) AS attributes,
                   count(DISTINCT CASE WHEN n:Summary THEN n END) AS summaries,
                   count(r) AS edges, count(CASE WHEN r.current THEN 1 END) AS current_edges""")
        return dict(rows[0])

    # --- entities ---

    def add_entity(self, name: str, kind: str = "thing") -> dict:
        """Create the entity if it is new. A known entity of kind "thing" gets the more exact kind."""
        key = make_key(name)
        if key == make_key(config.SELF_NAME):
            kind = "self"
        elif kind == "self":
            raise ValueError(f"only {config.SELF_NAME!r} can have kind 'self'")
        if kind not in config.ENTITY_KINDS:
            raise ValueError(f"kind must be one of {sorted(config.ENTITY_KINDS)}, got {kind!r}")
        rows = self._run("""
            MERGE (e:Entity {graph_id: $graph_id, key: $key})
              ON CREATE SET e.name = $name, e.kind = $kind
              ON MATCH SET e.kind = CASE WHEN e.kind = 'thing' THEN $kind ELSE e.kind END
            RETURN e.name AS name, e.key AS key, e.kind AS kind""",
            key=key, name=" ".join(name.split()), kind=kind)
        return dict(rows[0])

    def get_entity(self, name: str) -> dict | None:
        rows = self._run("MATCH (e:Entity {graph_id: $graph_id, key: $key}) "
                         "RETURN e.name AS name, e.key AS key, e.kind AS kind", key=make_key(name))
        return dict(rows[0]) if rows else None

    def entities(self) -> list[dict]:
        rows = self._run("MATCH (e:Entity {graph_id: $graph_id}) "
                         "RETURN e.name AS name, e.key AS key, e.kind AS kind ORDER BY e.kind, e.key")
        return [dict(r) for r in rows]

    # --- relations and facts ---

    def add_relation(self, subject: str, rel_type: str, obj: str, now: datetime,
                     subject_kind: str = "thing", object_kind: str = "thing", custom: bool = False,
                     role: str | None = None) -> str:
        """Add the fact  subject -[rel_type {role}]-> obj  at time `now`. Missing entities are created.

        role is an optional detail of the link, e.g. Kishan -[works_at {role: "CTO"}]-> Infosys.
        Returns "exists" (the same fact is already current, nothing changed), "added", or "replaced": an old edge
        was closed (kept as history) because
          - a single-valued fact such as lives_in got a new object, or
          - the same link got a different role (a promotion: project manager -> director).
        Saying the link again without a role does not erase a known role ("exists").
        For config.SYMMETRIC types, "B friend_of A" counts as the same fact as "A friend_of B".
        custom = True marks a type that is not one of config.CORE_RELATION_TYPES.
        """
        t = make_type(rel_type)
        role = " ".join(role.split()) if isinstance(role, str) and role.strip() else None
        s = self.add_entity(subject, subject_kind)["key"]
        o = self.add_entity(obj, object_kind)["key"]

        # Current edges of this type between the two (either direction for symmetric types like friend_of).
        arrow = "-" if t in config.SYMMETRIC else "->"
        same_pair = self._run(f"""
            MATCH (:Entity {{graph_id: $graph_id, key: $s}})-[r:REL {{type: $t, current: true}}]{arrow}
                  (:Entity {{graph_id: $graph_id, key: $o}})
            RETURN elementId(r) AS id, r.role AS role""", s=s, o=o, t=t)
        if same_pair and (role is None or any((r["role"] or "").lower() == role.lower() for r in same_pair)):
            return "exists"

        to_close = [r["id"] for r in same_pair]  # same link, new role
        if t in config.SINGLE_VALUED:              # one current value: close the edges to other objects too
            rows = self._run("""
                MATCH (:Entity {graph_id: $graph_id, key: $s})-[r:REL {type: $t, current: true}]->()
                RETURN elementId(r) AS id""", s=s, t=t)
            to_close += [r["id"] for r in rows if r["id"] not in to_close]
        if to_close:
            self._run("""
                MATCH ()-[r:REL]->() WHERE elementId(r) IN $ids
                SET r.current = false, r.valid_to = $now""", ids=to_close, now=now)

        self._run("""
            MATCH (a:Entity {graph_id: $graph_id, key: $s}), (b:Entity {graph_id: $graph_id, key: $o})
            CREATE (a)-[:REL {type: $t, role: $role, custom: $custom,
                              valid_from: $now, valid_to: null, current: true}]->(b)""",
            s=s, o=o, t=t, role=role, now=now, custom=custom)
        return "replaced" if to_close else "added"

    def relation_types(self) -> list[dict]:
        """Relation types used in this graph (current or past), most used first: {type, count}."""
        rows = self._run("""
            MATCH (:Entity {graph_id: $graph_id})-[r:REL]->()
            RETURN r.type AS type, count(r) AS count ORDER BY count DESC, type""")
        return [dict(r) for r in rows]

    def relations(self) -> list[dict]:
        """Every current fact in this graph: {subject, type, role, object, custom}. role is None if not known."""
        rows = self._run("""
            MATCH (a:Entity {graph_id: $graph_id})-[r:REL {current: true}]->(b:Entity)
            RETURN a.name AS subject, r.type AS type, r.role AS role, b.name AS object,
                   coalesce(r.custom, false) AS custom
            ORDER BY a.key, r.type, b.key""")
        return [dict(r) for r in rows]

    def neighbours(self, name: str) -> list[dict]:
        """Current edges touching `name`, both directions.

        direction "out" means  name -[type]-> other ;  "in" means  other -[type]-> name.
        """
        rows = self._run("""
            MATCH (a:Entity {graph_id: $graph_id, key: $key})-[r:REL {current: true}]-(b:Entity)
            RETURN r.type AS type, r.role AS role, b.name AS other, b.kind AS kind,
                   CASE WHEN startNode(r) = a THEN 'out' ELSE 'in' END AS direction
            ORDER BY type, b.key""", key=make_key(name))
        return [dict(r) for r in rows]

    def links(self, name: str, include_past: bool = False) -> list[dict]:
        """Edges touching `name`, both directions, oldest first:
        {subject, type, role, object, valid_from, valid_to, current}. include_past adds closed edges (history)."""
        rows = self._run("""
            MATCH (x:Entity {graph_id: $graph_id, key: $key})-[r:REL]-(:Entity)
            WHERE $include_past OR r.current
            WITH r, startNode(r) AS a, endNode(r) AS b
            RETURN a.name AS subject, r.type AS type, r.role AS role, b.name AS object,
                   r.valid_from AS valid_from, r.valid_to AS valid_to, r.current AS current
            ORDER BY r.valid_from, r.type, b.key""", key=make_key(name), include_past=include_past)
        return [{**dict(r), "valid_from": _native(r["valid_from"]), "valid_to": _native(r["valid_to"])}
                for r in rows]

    def fact_history(self, name: str, rel_type: str) -> list[dict]:
        """All values a fact ever had, oldest first: {object, role, valid_from, valid_to, current}."""
        rows = self._run("""
            MATCH (:Entity {graph_id: $graph_id, key: $key})-[r:REL {type: $t}]->(b:Entity)
            RETURN b.name AS object, r.role AS role, r.valid_from AS valid_from, r.valid_to AS valid_to,
                   r.current AS current
            ORDER BY r.valid_from""", key=make_key(name), t=make_type(rel_type))
        return [{**dict(r), "valid_from": _native(r["valid_from"]), "valid_to": _native(r["valid_to"])}
                for r in rows]

    # --- attributes: plain values about one entity, with history ---

    def set_attribute(self, name: str, key: str, value: str, now: datetime, kind: str = "thing") -> str:
        """Set  name.key = value  at time `now` (e.g. Kishan.birthday = "12 March"). Missing entity is created.

        Returns "exists" (already current), "added", or "replaced" (a single-valued key got a new value; the
        old value is closed and kept as history).
        """
        k = make_type(key)
        v = " ".join(str(value).split())
        if not v:
            raise ValueError("attribute value is empty")
        entity = self.add_entity(name, kind)
        e = entity["key"]

        same = self._run("""
            MATCH (:Entity {graph_id: $graph_id, key: $e})-[:HAS_ATTR]->
                  (a:Attribute {key: $k, value_key: $vk, current: true})
            RETURN count(a) AS n""", e=e, k=k, vk=v.lower())
        if same[0]["n"]:
            return "exists"

        closed = 0
        if k not in config.MULTI_VALUED_ATTRIBUTES:
            rows = self._run("""
                MATCH (:Entity {graph_id: $graph_id, key: $e})-[:HAS_ATTR]->(a:Attribute {key: $k, current: true})
                SET a.current = false, a.valid_to = $now
                RETURN count(a) AS n""", e=e, k=k, now=now)
            closed = rows[0]["n"]

        self._run("""
            MATCH (ent:Entity {graph_id: $graph_id, key: $e})
            CREATE (ent)-[:HAS_ATTR]->(:Attribute {graph_id: $graph_id, key: $k, value: $v, value_key: $vk,
                                                  valid_from: $now, valid_to: null, current: true, seq: $seq,
                                                  embedding: $vec})""",
            e=e, k=k, v=v, vk=v.lower(), now=now, seq=time.time_ns(),  # seq: creation order within one time
            vec=_vector(attribute_text(entity["name"], k, v)))
        return "replaced" if closed else "added"

    def end_attribute(self, name: str, key: str, value: str | None, now: datetime) -> int:
        """The user said this is no longer true: close  name.key = value  (any value if value is None).
        The value is kept as history. Returns how many current values were closed (0 = nothing matched)."""
        rows = self._run("""
            MATCH (:Entity {graph_id: $graph_id, key: $e})-[:HAS_ATTR]->(a:Attribute {key: $k, current: true})
            WHERE $vk IS NULL OR a.value_key = $vk
            SET a.current = false, a.valid_to = $now
            RETURN count(a) AS n""",
            e=make_key(name), k=make_type(key), now=now,
            vk=" ".join(value.split()).lower() if isinstance(value, str) and value.strip() else None)
        return rows[0]["n"]

    def end_relation(self, subject: str, rel_type: str, obj: str, now: datetime) -> int:
        """The user said this link is no longer true (left a job, broke up, stopped being friends): close it.
        Kept as history. Either direction counts for config.SYMMETRIC types. Returns how many edges were closed."""
        t = make_type(rel_type)
        arrow = "-" if t in config.SYMMETRIC else "->"
        rows = self._run(f"""
            MATCH (:Entity {{graph_id: $graph_id, key: $s}})-[r:REL {{type: $t, current: true}}]{arrow}
                  (:Entity {{graph_id: $graph_id, key: $o}})
            SET r.current = false, r.valid_to = $now
            RETURN count(r) AS n""", s=make_key(subject), o=make_key(obj), t=t, now=now)
        return rows[0]["n"]

    def entities_with_attributes(self, limit: int = 10) -> list[dict]:
        """Entities other than the user that have current attributes (documents, projects, people with details),
        most recently updated first: {name, key, kind}."""
        rows = self._run("""
            MATCH (e:Entity {graph_id: $graph_id})-[:HAS_ATTR]->(a:Attribute {current: true})
            WHERE e.kind <> 'self'
            WITH e, max(a.valid_from) AS updated
            RETURN e.name AS name, e.key AS key, e.kind AS kind ORDER BY updated DESC, e.key LIMIT $limit""",
            limit=limit)
        return [dict(r) for r in rows]

    def attributes(self, name: str) -> list[dict]:
        """Current attributes of `name`: {key, value, valid_from}, sorted by key, then in the order they were set."""
        rows = self._run("""
            MATCH (:Entity {graph_id: $graph_id, key: $e})-[:HAS_ATTR]->(a:Attribute {current: true})
            RETURN a.key AS key, a.value AS value, a.valid_from AS valid_from
            ORDER BY a.key, a.valid_from, a.seq""", e=make_key(name))
        return [{**dict(r), "valid_from": _native(r["valid_from"])} for r in rows]

    def attribute_history(self, name: str, key: str) -> list[dict]:
        """All values `name.key` ever had, oldest first: {value, valid_from, valid_to, current}."""
        rows = self._run("""
            MATCH (:Entity {graph_id: $graph_id, key: $e})-[:HAS_ATTR]->(a:Attribute {key: $k})
            RETURN a.value AS value, a.valid_from AS valid_from, a.valid_to AS valid_to, a.current AS current
            ORDER BY a.valid_from""", e=make_key(name), k=make_type(key))
        return [{**dict(r), "valid_from": _native(r["valid_from"]), "valid_to": _native(r["valid_to"])}
                for r in rows]

    # --- events (Phase 3) ---

    def add_event(self, text: str, participants: list[str], importance: int, now: datetime) -> str:
        """Store an event that involves `participants` (and always me). Returns the new event id.

        Unknown participants are created as entities of kind "thing".
        """
        text = " ".join(text.split())
        if not text:
            raise ValueError("event text is empty")
        strength = Strength.new(importance, now)  # also checks that importance is 1..10

        keys = []
        for name in [config.SELF_NAME, *participants]:
            key = self.add_entity(name)["key"]
            if key not in keys:
                keys.append(key)

        event_id = self._new_event_id(text, now)
        self._run("""
            CREATE (ev:Event {graph_id: $graph_id, id: $id, text: $text, created: $now, faded: false,
                              embedding: $vec})
            SET ev += $strength
            WITH ev
            MATCH (e:Entity {graph_id: $graph_id}) WHERE e.key IN $keys
            CREATE (ev)-[:INVOLVES]->(e)""",
            id=event_id, text=text, now=now, strength=strength_to_props(strength), keys=keys, vec=_vector(text))
        return event_id

    def _new_event_id(self, text: str, now: datetime) -> str:
        """8 hex characters: short, so an LLM can quote it back (Phase 4).

        It is a hash of graph_id + time + text, not random, so replaying the same conversation gives the same ids.
        The ids appear in LLM prompts, so this keeps the prompts, and the LLM cache, the same between runs.
        """
        for n in itertools.count():
            event_id = hashlib.sha1(f"{self.graph_id}|{now.isoformat()}|{text}|{n}".encode()).hexdigest()[:8]
            if self.get_event(event_id) is None:
                return event_id

    def _load_events(self,key: str | None = None, status: str = "all", event_id: str | None = None) -> list[dict]:
        if status not in ("live", "faded", "all"):
            raise ValueError(f"status must be 'live', 'faded' or 'all', got {status!r}")
        rows = self._run("""
            MATCH (ev:Event {graph_id: $graph_id})
            WHERE ($status = 'all' OR ev.faded = ($status = 'faded'))
              AND ($event_id IS NULL OR ev.id = $event_id)
              AND ($key IS NULL OR EXISTS { (ev)-[:INVOLVES]->(:Entity {graph_id: $graph_id, key: $key}) })
            OPTIONAL MATCH (ev)-[:INVOLVES]->(p:Entity)
            WITH ev, p ORDER BY p.key
            RETURN ev, collect(p.name) AS participants
            ORDER BY ev.created, ev.id""", key=key, status=status, event_id=event_id)
        events = []
        for r in rows:
            p = dict(r["ev"])
            events.append({"id": p["id"], "text": p["text"], "importance": p["importance"],
                           "created": _native(p["created"]), "faded": p["faded"],
                           "faded_at": _native(p.get("faded_at")), "participants": r["participants"],
                           "strength": strength_from_props(p)})
        return events

    def events(self, name: str | None = None, status: str = "all") -> list[dict]:
        """Events, oldest first. name = only events involving that entity. status = "live", "faded" or "all".

        Each event is a dict: id, text, importance, created, faded, faded_at, participants, strength.
        Use event["strength"].retention(now) for how well it is remembered at time `now`.
        """
        return self._load_events(key=make_key(name) if name is not None else None, status=status)

    def get_event(self, event_id: str) -> dict | None:
        found = self._load_events(event_id=event_id)
        return found[0] if found else None

    def mention_event(self, event_id: str, now: datetime) -> dict | None:
        """The event came up again: reset its clock and make it fade more slowly (decay.Strength.revive).

        A faded (flagged, not yet deleted) event comes back to live. Returns the updated event, or None if the
        id is unknown.
        """
        event = self.get_event(event_id)
        if event is None:
            return None
        strength = event["strength"]
        strength.revive(now)
        self._run("""
            MATCH (ev:Event {graph_id: $graph_id, id: $id})
            SET ev += $strength, ev.faded = false, ev.faded_at = null""",
            id=event_id, strength=strength_to_props(strength))
        return self.get_event(event_id)

    def sweep(self, now: datetime) -> list[str]:
        """Flag every live event that is forgotten at `now` (faded = true). Returns the ids flagged this time.

        Nothing is flagged when config.FORGETTING_ENABLED is False.
        """
        ids = [e["id"] for e in self.events(status="live") if e["strength"].is_forgotten(now)]
        if ids:
            self._run("""
                MATCH (ev:Event {graph_id: $graph_id}) WHERE ev.id IN $ids
                SET ev.faded = true, ev.faded_at = $now""", ids=ids, now=now)
        return ids

    # --- summaries of faded events (Phase 5) ---

    def set_summary(self, name: str, text: str, now: datetime, event_count: int) -> None:
        """Write the one summary about `name` (replacing the old text). event_count = events folded in so far."""
        text = " ".join(text.split())
        if not text:
            raise ValueError("summary text is empty")
        self._run("""
            MATCH (e:Entity {graph_id: $graph_id, key: $key})
            MERGE (s:Summary {graph_id: $graph_id, about: $key})
            MERGE (s)-[:ABOUT]->(e)
            SET s.text = $text, s.updated = $now, s.event_count = $count, s.embedding = $vec""",
            key=make_key(name), text=text, now=now, count=event_count, vec=_vector(text))

    def get_summary(self, name: str) -> dict | None:
        """The summary about `name`: {text, updated, event_count}, or None."""
        rows = self._run("""
            MATCH (s:Summary {graph_id: $graph_id})-[:ABOUT]->(:Entity {graph_id: $graph_id, key: $key})
            RETURN s.text AS text, s.updated AS updated, s.event_count AS event_count""", key=make_key(name))
        return {**dict(rows[0]), "updated": _native(rows[0]["updated"])} if rows else None

    def summaries(self) -> list[dict]:
        """Every summary in this graph: {name, text, updated, event_count}."""
        rows = self._run("""
            MATCH (s:Summary {graph_id: $graph_id})-[:ABOUT]->(e:Entity)
            RETURN e.name AS name, s.text AS text, s.updated AS updated, s.event_count AS event_count
            ORDER BY e.key""")
        return [{**dict(r), "updated": _native(r["updated"])} for r in rows]

    # --- the raw conversation (Phase 12): every user message as it was written ---

    def add_message(self, text: str, when: datetime) -> None:
        """Keep one user message word for word (with the assistant context it was read with). No LLM involved.
        Used to give document questions the original conversation, so a fact the extraction misfiled is not lost."""
        text = " ".join(str(text).split())
        if text:
            self._run("""CREATE (:Message {graph_id: $graph_id, text: $text, time: $when, seq: $seq})""",
                      text=text, when=when, seq=time.time_ns())

    def messages(self) -> list[dict]:
        """Every kept message, oldest first: {text, time}."""
        rows = self._run("""
            MATCH (m:Message {graph_id: $graph_id})
            RETURN m.text AS text, m.time AS time ORDER BY m.time, m.seq""")
        return [{"text": r["text"], "time": _native(r["time"])} for r in rows]

    # --- vector search (Phase 13) ---

    def similar_events(self, vector: list[float]) -> dict[str, float]:
        """Cosine similarity of every live event of this graph to `vector`: {event id: cosine}, best first.
        Computed in Neo4j (vector.similarity.cosine gives (1 + cos) / 2, turned back into cos here)."""
        rows = self._run("""
            MATCH (ev:Event {graph_id: $graph_id, faded: false}) WHERE ev.embedding IS NOT NULL
            RETURN ev.id AS id, 2 * vector.similarity.cosine(ev.embedding, $v) - 1 AS sim
            ORDER BY sim DESC, ev.id""", v=vector)
        return {r["id"]: r["sim"] for r in rows}

    def similar_attributes(self, vector: list[float]) -> list[dict]:
        """Every current attribute with its similarity to `vector`, best first: {name, key, value, similarity}."""
        rows = self._run("""
            MATCH (e:Entity {graph_id: $graph_id})-[:HAS_ATTR]->(a:Attribute {current: true})
            WHERE a.embedding IS NOT NULL
            RETURN e.name AS name, a.key AS key, a.value AS value,
                   2 * vector.similarity.cosine(a.embedding, $v) - 1 AS similarity
            ORDER BY similarity DESC, e.key, a.key""", v=vector)
        return [dict(r) for r in rows]

    def backfill_embeddings(self, batch: int = 256) -> int:
        """Give every Event, Attribute and Summary of this graph that has no embedding one (e.g. a graph read before
        Phase 13). No LLM involved. Returns how many nodes got an embedding."""
        rows = self._run("""
            MATCH (n {graph_id: $graph_id}) WHERE (n:Event OR n:Summary) AND n.embedding IS NULL
            RETURN elementId(n) AS id, n.text AS text
            UNION ALL
            MATCH (e:Entity {graph_id: $graph_id})-[:HAS_ATTR]->(n:Attribute) WHERE n.embedding IS NULL
            RETURN elementId(n) AS id, e.name + ' ' + replace(n.key, '_', ' ') + ': ' + n.value AS text""")
        for i in range(0, len(rows), batch):
            part = rows[i:i + batch]
            vectors = embed.passages([r["text"] for r in part])
            self._run("""
                UNWIND $items AS item
                MATCH (n) WHERE elementId(n) = item.id
                SET n.embedding = item.vec""", items=[{"id": r["id"], "vec": v} for r, v in zip(part, vectors)])
        return len(rows)

    def delete_events(self, event_ids: list[str]) -> int:
        """Delete these events and their INVOLVES edges. Returns how many were deleted."""
        if not event_ids:
            return 0
        rows = self._run("""
            MATCH (ev:Event {graph_id: $graph_id}) WHERE ev.id IN $ids
            WITH ev, ev.id AS id DETACH DELETE ev
            RETURN count(id) AS n""", ids=list(event_ids))
        return rows[0]["n"]
