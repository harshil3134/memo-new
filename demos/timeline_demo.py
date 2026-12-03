"""Offline demo (no LLM): build the example graph, add events by hand, and watch them fade over simulated days.
Run: python demos/timeline_demo.py   (needs Neo4j only)

See it in the browser at http://localhost:7474 with:  MATCH (n {graph_id: 'demo_timeline'}) RETURN n
"""

from datetime import datetime, timedelta

from memo import config
from memo.clock import SimClock
from memo.decay import days_between
from memo.store import MemoryStore

GRAPH_ID = "demo_timeline"  # its own graph, so it never mixes with full_demo.py's
START = datetime(2026, 1, 1)
RESET_FIRST = True  # delete this graph_id's old data before building
CHECK_DAYS = [0, 3, 5, 7, 10, 12, 14, 21, 28, 30, 45, 47, 60, 90, 365]  # days to print the retention table


def print_graph(store: MemoryStore) -> None:
    print("Entities:")
    for e in store.entities():
        print(f"  {e['name']:<10} ({e['kind']})")
    print("Current facts:")
    for r in store.relations():
        print(f"  {r['subject']} -[{r['type']}]-> {r['object']}")


def build_people(store: MemoryStore, now: datetime) -> None:
    store.add_relation("Kishan", "friend_of", "me", now, subject_kind="person")
    store.add_relation("Kishan", "lives_in", "Valasan", now, object_kind="place")
    store.add_relation("Kishan", "has_pet", "Ruby", now, object_kind="pet")
    store.add_relation("Jay", "brother_of", "Kishan", now, subject_kind="person")
    store.add_relation("Jay", "friend_of", "me", now)


def add_events(store: MemoryStore, now: datetime) -> dict[str, str]:
    """Short label -> event id."""
    return {
        "package": store.add_event("Kishan helped me deliver a package", ["Kishan"], 2, now),
        "pen": store.add_event("Jay gave me a pen", ["Jay"], 2, now),
        "movie": store.add_event("Watched a horror movie with Kishan, then dinner", ["Kishan"], 5, now),
        "surgery": store.add_event("I had head surgery when I was 8", [], 10, now),
    }


def main() -> None:
    clock = SimClock(START)
    with MemoryStore(GRAPH_ID) as store:
        if RESET_FIRST:
            store.clear()

        build_people(store, clock.now)
        ids = add_events(store, clock.now)
        print(f"=== Day 0 (graph_id = {GRAPH_ID!r}) ===")
        print_graph(store)
        print("Events:")
        for e in store.events():
            s = e["strength"]
            lasts = "never fades" if s.permanent else f"forgotten on day {days_between(START, s.forget_date()):.1f}"
            print(f"  [{e['id']}] imp {e['importance']:>2}  {e['text']}  ({', '.join(e['participants'])}; {lasts})")

        labels = list(ids)
        print("\n=== Timeline: retention (1.0 = fresh, below "
              f"{config.FORGET_THRESHOLD} = forgotten and flagged by sweep) ===")
        print(f"{'day':>5}  " + "  ".join(f"{name:>8}" for name in labels) + "   what happened")
        for d in CHECK_DAYS:
            clock.move_to(START + timedelta(days=d))
            notes = []
            if d == 5:
                store.mention_event(ids["package"], clock.now)
                notes.append("package mentioned again")
            if d == 30:
                result = store.add_relation("Kishan", "lives_in", "Ahmedabad", clock.now, object_kind="place")
                notes.append(f"Kishan moves to Ahmedabad ({result})")
            flagged = store.sweep(clock.now)
            notes += [f"{label} faded" for label, i in ids.items() if i in flagged]

            cells = []
            for label in labels:
                ev = store.get_event(ids[label])
                cells.append(f"{'faded':>8}" if ev["faded"] else f"{ev['strength'].retention(clock.now):>8.2f}")
            print(f"{d:>5}  " + "  ".join(cells) + "   " + "; ".join(notes))

        print("\nWhere Kishan lived:")
        for h in store.fact_history("Kishan", "lives_in"):
            until = h["valid_to"].date() if h["valid_to"] else "now"
            print(f"  {h['object']:<10} {h['valid_from'].date()} -> {until}")

        print(f"\nStill remembered: {[e['text'] for e in store.events(status='live')]}")
        print(f"Faded (flagged; Phase 5 will summarize then delete them): "
              f"{[e['text'] for e in store.events(status='faded')]}")
        print(f"Stats: {store.stats()}")
        print(f"View it: http://localhost:7474  ->  MATCH (n {{graph_id: '{GRAPH_ID}'}}) RETURN n")


if __name__ == "__main__":
    main()
