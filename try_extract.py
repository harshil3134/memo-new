"""Manual check for Phase 4: send real sentences through the real model and print what it extracts.
Run: python try_extract.py   (needs Neo4j, and GROQ_API_KEY or `ollama serve` depending on config.LLM_PROVIDER)

Use it to check the importance scores and fix the rubric in memo/extract.py if needed. Answers are cached in
cache/llm/, so re-runs are instant until the prompt changes.
"""

from datetime import datetime, timedelta

from memo import config, tracing
from memo.extract import process_messages
from memo.llm import make_llm
from memo.store import MemoryStore

GRAPH_ID = "try_extract"  # its own graph, cleared at the start
START = datetime(2026, 1, 1)

# (day, message, importance I expect)  -- the expectation is only printed next to the model's score
SENTENCES = [
    (0, "My friend Kishan lives in Valasan. He has a dog called Ruby.", None),
    (0, "Jay is Kishan's brother, and he's my friend too.", None),
    (1, "Kishan helped me deliver a package today.", 2),
    (2, "Jay gave me a pen at college.", 2),
    (3, "Watched a horror movie with Kishan last night, then we had dinner. I was so scared but it was fun!", 5),
    (4, "I had head surgery when I was 8. Please remember this.", 10),
    (5, "That package Kishan helped me with finally arrived at my aunt's place.", None),  # should revive, not add
    (8, "Grabbed a coffee with Jay.", 2),
    (20, "Kishan moved to Ahmedabad for his new job at Infosys.", 7),
    (25, "Ruby got really sick and we had to rush her to the vet. Kishan was crying.", 6),
    (30, "My grandmother passed away this morning.", 10),
    (31, "Had a big argument with Jay about money. I'm still upset.", 5),
    # facts that did not fit the old closed relation list
    (32, "My cousin Riya plays the guitar.", None),
    (32, "Kishan's birthday is on 12 March.", None),
    (33, "Jay is my boss at work.", None),
    (33, "My dad is a doctor.", None),
    (34, "Kishan owns a red Honda City.", None),
    (34, "Riya is from Surat but studies in Pune.", None),
    (35, "Riya and I play in the same band.", None),
    # roles in one organisation, a promotion, and reusing a type the graph already has
    (36, "At Infosys, Kishan is the CTO, Jay is a project manager and Riya is an intern.", None),
    (90, "Jay got promoted to director at Infosys!", None),
    (91, "Kishan also plays in the band with Riya and me now.", None),
]


def main() -> None:
    llm = make_llm()
    print(f"LLM: {config.LLM_PROVIDER} / {llm.model}")
    with MemoryStore(GRAPH_ID) as store:
        store.clear()
        store.add_entity("me")
        # All sentences in time order, config.BATCH_SIZE per LLM call (instead of one call per sentence).
        results = process_messages(store, [(START + timedelta(days=d), text) for d, text, _ in SENTENCES], llm)
        for (d, text, expected), r in zip(SENTENCES, results):
            print(f"\nday {d:>2}: {text}")
            if r.error:
                print(f"  ERROR: {r.error}")
                continue
            ex = r.extraction
            if r.known_names:
                print(f"  known before: {r.known_names}; candidate events: {r.candidate_event_ids}")
            for e in ex.entities:
                print(f"  entity   {e['name']} ({e['kind']})")
            for rel, status in r.relation_results:
                custom = " (custom)" if rel["custom"] else ""
                role = f" {{role: {rel['role']}}}" if rel["role"] else ""
                print(f"  relation {rel['subject']} -[{rel['type']}{role}]-> {rel['object']}{custom}  [{status}]")
            for attr, status in r.attribute_results:
                print(f"  attr     {attr['entity']}.{attr['key']} = {attr['value']!r}  [{status}]")
            for ev in ex.new_events:
                exp = "" if expected is None else f"   (expected ~{expected})"
                print(f"  EVENT    importance {ev['importance']:>2}: {ev['text']}  {ev['participants']}{exp}")
            for event_id in r.revived_event_ids:
                print(f"  REVIVED  [{event_id}] {store.get_event(event_id)['text']}")
            for note in ex.dropped:
                print(f"  dropped: {note}")

        print(f"\n{len(SENTENCES)} messages, batch size {config.BATCH_SIZE}: "
              f"model calls {llm.calls}, cache hits {llm.cache_hits}")
        print("Current facts:")
        for rel in store.relations():
            role = f" {{role: {rel['role']}}}" if rel["role"] else ""
            print(f"  {rel['subject']} -[{rel['type']}{role}]-> {rel['object']}{' (custom)' if rel['custom'] else ''}")
        print("Attributes:")
        for e in store.entities():
            for a in store.attributes(e["name"]):
                print(f"  {e['name']}.{a['key']} = {a['value']!r}")


if __name__ == "__main__":
    try:
        main()
    finally:
        tracing.flush()  # send the last traces to Langfuse
