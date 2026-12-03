"""Full demo (Phase 7): a free-text conversation over four simulated months, read by the LLM.
Run: python demos/full_demo.py   (needs Neo4j and the LLM from config.LLM_PROVIDER; answers are cached in cache/llm/)

What it shows:
- the LLM turning normal sentences into people, relations (with roles), details and events with an importance
- events fading on the forgetting curve, and a mention bringing one back
- faded events folded into a short summary on each person, then deleted
- the head-surgery memory staying (importance 10 = permanent)
- Kishan moving: the old place is kept as history
- recall() for a question, and about("Kishan") at the end

See the graph at http://localhost:7474 with:  MATCH (n {graph_id: 'demo'}) RETURN n
"""

from datetime import datetime, timedelta

from memo import config, tracing
from memo.clock import SimClock
from memo.consolidate import consolidate
from memo.extract import process_messages
from memo.llm import make_llm
from memo.recall import about, recall
from memo.store import MemoryStore

GRAPH_ID = config.DEFAULT_GRAPH_ID
START = datetime(2026, 1, 1)
RESET_FIRST = True

# (day, message) in time order: what the user tells the assistant.
CONVERSATION = [
    (0, "My friend Kishan lives in Valasan. He has a dog called Ruby."),
    (0, "Jay is Kishan's brother, and he's my friend too."),
    (0, "I had head surgery when I was 8. Please remember this."),
    (1, "Kishan helped me deliver a package today."),
    (2, "Jay gave me a pen at college."),
    (3, "Watched a horror movie with Kishan last night, then we had dinner. I was so scared but it was fun!"),
    (6, "That package Kishan helped me with finally arrived at my aunt's place."),
    (20, "Kishan moved to Ahmedabad for his new job at Infosys. He's the CTO there!"),
    (45, "Jay started working at TCS as a project manager."),
    (90, "Kishan's birthday is on 12 March."),
]
# Days on which the assistant "sleeps": faded events are summarized and deleted.
CHECKPOINTS = [5, 14, 35, 60, 120]  # day 6 comes after day 5, so the package is a known event by then
QUESTION = "Where does Kishan live and work, and what have we done together?"


def show_events(store: MemoryStore, now: datetime) -> None:
    for ev in store.events(status="live"):
        s = ev["strength"]
        strength = "permanent" if s.permanent else f"retention {s.retention(now):.2f}"
        print(f"    [{ev['importance']:>2}] {ev['text']}  ({strength})")


def main() -> None:
    llm = make_llm()
    clock = SimClock(START)
    print(f"LLM: {config.LLM_PROVIDER} / {llm.model}, batch size {config.BATCH_SIZE}\n")
    with MemoryStore(GRAPH_ID) as store:
        if RESET_FIRST:
            store.clear()
            store.add_entity("me")

        pending = list(CONVERSATION)
        for checkpoint in CHECKPOINTS:
            # 1. Read everything said up to this day (in batches, each message at its own time).
            todo = [(START + timedelta(days=d), text) for d, text in pending if d < checkpoint]
            pending = [(d, text) for d, text in pending if d >= checkpoint]
            if todo:
                results = process_messages(store, todo, llm)
                for (when, text), r in zip(todo, results):
                    print(f"day {(when - START).days:>3}  \"{text}\"")
                    if r.error:
                        print(f"         ERROR: {r.error}")
                        continue
                    for rel, status in r.relation_results:
                        role = f" {{{rel['role']}}}" if rel["role"] else ""
                        print(f"         fact   {rel['subject']} -[{rel['type']}{role}]-> {rel['object']}  ({status})")
                    for attr, _ in r.attribute_results:
                        print(f"         detail {attr['entity']}.{attr['key']} = {attr['value']}")
                    for ev in r.extraction.new_events:
                        print(f"         event  [{ev['importance']}] {ev['text']}")
                    for event_id in r.revived_event_ids:
                        print(f"         mention brings back: {store.get_event(event_id)['text']}")

            # 2. Sleep: forgotten events become summaries and are deleted.
            clock.move_to(START + timedelta(days=checkpoint))
            result = consolidate(store, clock.now, llm)
            print(f"\n=== day {checkpoint}: {len(result.deleted)} faded event(s) summarized and deleted ===")
            for name, text in result.summaries.items():
                print(f"    summary of {name}: {text}")
            for name, error in result.errors.items():
                print(f"    could not summarize {name} (events kept): {error}")
            print("  still remembered:")
            show_events(store, clock.now)
            print()

        print("=" * 100)
        print(f"recall(\"{QUESTION}\")\n")
        print(recall(store, QUESTION, clock.now))
        print("\n" + "=" * 100)
        print(about(store, "Kishan", clock.now))
        print(f"\nLLM calls: {llm.calls}, answered from cache: {llm.cache_hits}. Stats: {store.stats()}")


if __name__ == "__main__":
    try:
        main()
    finally:
        tracing.flush()  # send the last traces to Langfuse
