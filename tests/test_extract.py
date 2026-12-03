"""Tests for memo/extract.py.

- Name matching and clean_output (the checker): plain Python, no database, no model. clean_output is given
  hand-written inputs, including broken ones a real model rarely produces, to prove the checker never crashes.
- process_message: the REAL Groq model and Neo4j (skipped if no GROQ_API_KEY in .env or Neo4j is down).
"""

import pytest

from conftest import day
from memo.extract import (build_user_prompt, clean_output, find_known_entities, in_message, name_parts, overlap,
                          process_message, process_messages)


def answer(entities=(), relations=(), new_events=(), recalled=(), attributes=()):
    return {"entities": list(entities), "relations": list(relations), "attributes": list(attributes),
            "new_events": list(new_events), "recalled_event_ids": list(recalled)}


# --- finding known names (no database) ---

ENTITIES = [{"name": "me", "key": "me", "kind": "self"}, {"name": "Jay", "key": "jay", "kind": "person"},
            {"name": "Kishan", "key": "kishan", "kind": "person"},
            {"name": "New York", "key": "new york", "kind": "place"}]


def test_finds_whole_word_names_ignoring_case():
    found = [e["name"] for e in find_known_entities("I met kishan's brother in NEW  YORK", ENTITIES)]
    assert found == ["Kishan", "New York"]


def test_does_not_match_inside_other_words_or_find_me():
    assert find_known_entities("Jayesh told me something", ENTITIES) == []


@pytest.mark.parametrize("key, parts", [("my band", ["band"]), ("kishan's aunt", ["kishan", "aunt"]),
                                        ("my aunt's place", ["aunt", "place"]), ("new york", ["new york"])])
def test_name_parts_of_owned_things(key, parts):
    assert name_parts(key) == parts


def test_owned_things_are_found_by_their_noun():
    ents = [{"name": "my band", "key": "my band", "kind": "thing"},
            {"name": "Kishan's aunt", "key": "kishan's aunt", "kind": "person"}]
    assert [e["name"] for e in find_known_entities("Kishan plays in the band now", ents)] == ["my band"]
    assert [e["name"] for e in find_known_entities("Kishan's aunt came by", ents)] == ["Kishan's aunt"]
    assert find_known_entities("my aunt came by", ents) == []  # not Kishan's aunt
    assert in_message("my band", "Riya and I play in the same band.")


def test_prompt_lists_known_names_and_events():
    prompt = build_user_prompt("hi", [ENTITIES[2]], [{"id": "ab12cd34", "text": "Kishan helped me",
                                                     "participants": ["Kishan", "me"]}])
    assert "Kishan (person)" in prompt and "[ab12cd34] Kishan helped me" in prompt
    assert build_user_prompt("hi", [], []).count("none") == 4  # entities, facts, events, relation types


# --- checking the LLM output (no database) ---

def test_clean_keeps_good_output():
    ex = clean_output(answer(entities=[{"name": "Kishan", "kind": "person"}],
                             relations=[{"subject": "Kishan", "type": "friend_of", "object": "me"}],
                             new_events=[{"text": "Kishan helped me", "participants": ["Kishan"], "importance": 2}],
                             recalled=["ab12cd34"]), {"ab12cd34": "Kishan gave me a lift"})
    assert ex.entities == [{"name": "Kishan", "kind": "person"}]
    assert ex.relations == [{"subject": "Kishan", "type": "friend_of", "role": "", "object": "me", "custom": False}]
    assert ex.new_events == [{"text": "Kishan helped me", "participants": ["Kishan"], "importance": 2}]
    assert ex.recalled_event_ids == ["ab12cd34"] and ex.dropped == []


def test_unknown_event_ids_are_dropped():
    ex = clean_output(answer(recalled=["ab12cd34", "madeup99", "[ab12cd34]"]), {"ab12cd34": "x"})
    assert ex.recalled_event_ids == ["ab12cd34"]
    assert any("madeup99" in d for d in ex.dropped)


@pytest.mark.parametrize("given, expected", [(0, 1), (15, 10), (6.6, 7), ("8", 8), (-3, 1)])
def test_importance_is_clamped_to_1_10(given, expected):
    ex = clean_output(answer(new_events=[{"text": "x", "participants": [], "importance": given}]), {})
    assert ex.new_events[0]["importance"] == expected


@pytest.mark.parametrize("bad", ["high", None, True, [5]])
def test_event_without_numeric_importance_is_dropped(bad):
    ex = clean_output(answer(new_events=[{"text": "x", "participants": [], "importance": bad}]), {})
    assert ex.new_events == [] and ex.dropped


def test_names_and_types_are_tidied_and_I_means_me():
    ex = clean_output(answer(
        entities=[{"name": "I", "kind": "person"}, {"name": " Ruby ", "kind": "dog"}],
        relations=[{"subject": "I", "type": "Lives In", "object": "Valasan"},
                   {"subject": "Myself", "type": "lives in", "object": "valasan"},  # duplicate
                   {"subject": "Kishan", "type": "friend_of", "object": "kishan"},  # to itself
                   {"subject": "", "type": "x", "object": "y"}],
        new_events=[{"text": "  went   out ", "participants": ["I", "Jay", "Jay"], "importance": 3}]), {})
    assert ex.entities == [{"name": "Ruby", "kind": "thing"}]  # I is not an entity; unknown kind -> thing
    assert ex.relations == [{"subject": "me", "type": "lives_in", "role": "", "object": "Valasan", "custom": False}]
    assert ex.new_events == [{"text": "went out", "participants": ["Jay"], "importance": 3}]


@pytest.mark.parametrize("raw", [{}, {"entities": "Kishan", "relations": None}, {"entities": [1, "x", None]},
                                 "just text"])
def test_garbage_never_raises(raw):
    ex = clean_output(raw, {})
    assert ex.entities == ex.relations == ex.new_events == ex.recalled_event_ids == []


def test_relation_types_are_tidied_and_new_ones_marked_custom():
    ex = clean_output(answer(relations=[
        {"subject": "Jay", "type": "Friend Of", "role": "", "object": "me"},
        {"subject": "Jay", "type": "plays in band with", "role": "", "object": "Riya"},
        {"subject": "Jay", "type": "went_to_the_cinema_with_on_friday", "role": "", "object": "me"}]), {})
    assert ex.relations == [
        {"subject": "Jay", "type": "friend_of", "role": "", "object": "me", "custom": False},
        {"subject": "Jay", "type": "plays_in_band_with", "role": "", "object": "Riya", "custom": True}]
    assert len(ex.dropped) == 1  # the long one is an event, not a fact


def test_roles_are_kept_and_tidied():
    ex = clean_output(answer(relations=[
        {"subject": "Lisa", "type": "works_at", "role": "  CTO ", "object": "Acme"},
        {"subject": "Max", "type": "works_at", "role": "project manager", "object": "Acme"},
        {"subject": "Sam", "type": "works_at", "role": "one two three four five six seven", "object": "Acme"}]), {})
    assert [(r["subject"], r["role"]) for r in ex.relations] == [("Lisa", "CTO"), ("Max", "project manager"),
                                                                 ("Sam", "")]


def test_prompt_numbers_batch_messages_with_dates():
    prompt = build_user_prompt([(day(0), "My friend Kishan lives in Valasan."), (day(1), "He has a dog.")], [], [])
    assert prompt.endswith("MESSAGES FROM THE USER:\n[1] (2026-01-01) My friend Kishan lives in Valasan.\n"
                           "--- new conversation ---\n[2] (2026-01-02) He has a dog.")  # a day apart: new sitting


def test_prompt_lists_relation_types_already_used():
    prompt = build_user_prompt("hi", [], [], ["plays_in_band_with", "landlord_of"])
    assert "RELATION TYPES ALREADY USED: plays_in_band_with, landlord_of" in prompt
    assert "RELATION TYPES ALREADY USED: none" in build_user_prompt("hi", [], [])


def test_attributes_are_cleaned_and_grounded():
    message = "My cousin Riya plays the guitar and her birthday is on 9 July. I'm allergic to nuts."
    ex = clean_output(answer(attributes=[
        {"entity": "Riya", "key": "Hobby", "value": " guitar "},
        {"entity": "Riya", "key": "birthday", "value": "9 July"},
        {"entity": "I", "key": "allergy", "value": "nuts"},
        {"entity": "Riya", "key": "hobby", "value": "Guitar"},          # duplicate
        {"entity": "Riya", "key": "job", "value": "engineer"},          # value not in the message
        {"entity": "Kishan", "key": "age", "value": "9"},               # entity not in the message
        {"entity": "Riya", "key": "", "value": "x"}]), {}, message=message)
    assert ex.attributes == [{"entity": "Riya", "key": "hobby", "value": "guitar"},
                             {"entity": "Riya", "key": "birthday", "value": "9 July"},
                             {"entity": "me", "key": "allergy", "value": "nuts"}]
    assert len(ex.dropped) == 3


@pytest.mark.parametrize("given, expected", [("my cousin Riya", "Riya"), ("Sam's dog Tom", "Tom"),
                                             ("my band", "my band"), ("Kishan's aunt", "Kishan's aunt"),
                                             ("my aunt's place", "my aunt's place"), ("Honda City", "Honda City")])
def test_named_ones_lose_the_owner_words(given, expected):
    ex = clean_output(answer(entities=[{"name": given, "kind": "person"}]), {})
    assert ex.entities[0]["name"] == expected


def test_passing_states_are_not_attributes():
    message = "Ruby got really sick and I'm still upset, but Ruby loves walks."
    ex = clean_output(answer(attributes=[
        {"entity": "I", "key": "emotion", "value": "upset"},
        {"entity": "Ruby", "key": "Current Condition", "value": "really sick"},
        {"entity": "Ruby", "key": "likes", "value": "walks"}]), {}, message=message)
    assert ex.attributes == [{"entity": "Ruby", "key": "likes", "value": "walks"}]


def test_ended_facts_are_cleaned_and_grounded():
    message = "I'm not keen on Australia anymore, and Kishan left Infosys."
    ex = clean_output(answer() | {
        "ended_attributes": [{"entity": "I", "key": "Likes", "value": "Australia"},
                             {"entity": "me", "key": "likes", "value": "Japan"},          # not in the message
                             {"entity": "me", "key": "todo", "value": ""}],               # no value
        "ended_relations": [{"subject": "Kishan", "type": "works at", "object": "Infosys"},
                            {"subject": "Jay", "type": "works_at", "object": "TCS"}]},    # not in the message
        {}, message=message)
    assert ex.ended_attributes == [{"entity": "me", "key": "likes", "value": "Australia"}]
    assert ex.ended_relations == [{"subject": "Kishan", "type": "works_at", "object": "Infosys"}]
    assert len(ex.dropped) == 3


def test_attribute_of_a_known_document_is_kept_without_its_name_in_the_message():
    message = "Actually, let's update the budget again from $850,000 to $1,200,000."
    raw = answer(attributes=[{"entity": "Energy Forecasting Project", "key": "budget", "value": "$1,200,000"},
                             {"entity": "Unknown Project", "key": "budget", "value": "$1,200,000"}])
    ex = clean_output(raw, {}, message=message, known_keys={"energy forecasting project"})
    assert ex.attributes == [{"entity": "Energy Forecasting Project", "key": "budget", "value": "$1,200,000"}]


def test_prompt_shows_known_facts():
    prompt = build_user_prompt("hi", [], [], facts=["me likes: Paris", "me todo: book flights"])
    assert "KNOWN FACTS:\nme likes: Paris\nme todo: book flights" in prompt


def test_symmetric_relation_given_both_ways_is_kept_once():
    ex = clean_output(answer(relations=[{"subject": "me", "type": "friend_of", "object": "Jay"},
                                        {"subject": "Jay", "type": "friend_of", "object": "me"}]), {})
    assert len(ex.relations) == 1


def test_names_not_in_the_message_are_dropped():
    message = "Grabbed a coffee with Jay."
    ex = clean_output(answer(
        entities=[{"name": "Jay", "kind": "person"}, {"name": "Ruby", "kind": "pet"}],
        relations=[{"subject": "Kishan", "type": "friend_of", "object": "me"},
                   {"subject": "Jay", "type": "friend_of", "object": "me"}],
        new_events=[{"text": "I grabbed a coffee with Jay", "participants": ["Kishan", "Jay"], "importance": 2}]),
        {}, message=message)
    assert ex.entities == [{"name": "Jay", "kind": "person"}]
    assert ex.relations == [{"subject": "Jay", "type": "friend_of", "role": "", "object": "me", "custom": False}]
    assert ex.new_events[0]["participants"] == ["Jay"]


def test_new_event_that_repeats_a_known_one_counts_as_a_mention():
    known = {"ab12cd34": "Kishan helped me deliver a package today.", "ffff0000": "Jay gave me a pen"}
    ex = clean_output(answer(new_events=[
        {"text": "Kishan helped me deliver a package", "participants": ["Kishan"], "importance": 3},
        {"text": "I watched a movie with Kishan", "participants": ["Kishan"], "importance": 5}]), known)
    assert ex.recalled_event_ids == ["ab12cd34"]
    assert [e["text"] for e in ex.new_events] == ["I watched a movie with Kishan"]


def test_overlap_ignores_small_words():
    assert overlap("I had dinner with the team", "I had a fight with my brother") == 0.0
    assert overlap("Kishan helped me deliver a package", "kishan helped deliver package") == 1.0


# --- process_message: the REAL Groq model + Neo4j (skipped if either is missing) ---
# The model's wording can vary, so these check the facts that must come out, not exact sentences.

def test_real_message_adds_facts(store, groq_llm):
    r = process_message(store, "My friend Kishan lives in Valasan. He has a dog called Ruby.", day(0), groq_llm)
    assert r.error is None
    facts = {(x["subject"], x["type"], x["object"]) for x in store.relations()}
    assert ("Kishan", "lives_in", "Valasan") in facts
    assert ("Kishan", "has_pet", "Ruby") in facts
    assert ("Kishan", "friend_of", "me") in facts or ("me", "friend_of", "Kishan") in facts
    assert store.get_entity("Ruby")["kind"] == "pet"
    assert r.new_event_ids == []  # only facts, nothing happened


def test_real_small_event_gets_low_importance(store, groq_llm):
    r = process_message(store, "Kishan helped me deliver a package today.", day(1), groq_llm)
    assert len(r.new_event_ids) == 1
    ev = store.get_event(r.new_event_ids[0])
    assert ev["importance"] <= 3 and "Kishan" in ev["participants"]


def test_real_life_event_is_permanent(store, groq_llm):
    r = process_message(store, "I had head surgery when I was 8. Please remember this.", day(0), groq_llm)
    assert len(r.new_event_ids) == 1
    assert store.get_event(r.new_event_ids[0])["strength"].permanent


def test_real_attributes_and_new_relation_types(store, groq_llm):
    process_message(store, "My cousin Riya plays the guitar and her birthday is on 9 July.", day(0), groq_llm)
    attrs = {a["key"]: a["value"].lower() for a in store.attributes("Riya")}
    assert "9 july" in attrs.get("birthday", "")
    assert "guitar" in attrs.get("hobby", "")
    rel = [x for x in store.relations() if x["type"] == "relative_of" and {x["subject"], x["object"]} == {"Riya", "me"}]
    assert rel and rel[0]["role"].lower() == "cousin"


def test_real_car_is_owned_not_a_pet(store, groq_llm):
    process_message(store, "Kishan owns a red Honda City.", day(0), groq_llm)
    types = {x["type"] for x in store.relations() if x["subject"] == "Kishan"}
    assert "owns" in types and "has_pet" not in types


def test_real_move_closes_the_old_place(store, groq_llm):
    store.add_relation("Kishan", "lives_in", "Valasan", day(0), subject_kind="person", object_kind="place")
    r = process_message(store, "Kishan moved to Ahmedabad for his new job at Infosys.", day(20), groq_llm)
    assert [h["object"] for h in store.fact_history("Kishan", "lives_in")] == ["Valasan", "Ahmedabad"]
    assert len(r.new_event_ids) == 1


def test_real_mention_revives_the_known_event(store, groq_llm):
    store.add_entity("Kishan", "person")
    package = store.add_event("Kishan helped me deliver a package", ["Kishan"], 2, day(0))
    r = process_message(store, "Remember that package Kishan helped me deliver? It finally arrived.", day(5),
                        groq_llm)
    assert r.candidate_event_ids == [package]
    assert r.revived_event_ids == [package]
    assert store.get_event(package)["strength"].recall_count == 1


def test_real_roles_in_one_organisation(store, groq_llm):
    process_message(store, "At Infosys, Kishan is the CTO and Jay is a project manager.", day(0), groq_llm)
    roles = {x["subject"]: (x["role"] or "").lower() for x in store.relations() if x["type"] == "works_at"}
    assert roles.get("Kishan") == "cto" and roles.get("Jay") == "project manager"


def test_real_promotion_keeps_the_old_role_in_history(store, groq_llm):
    store.add_relation("Jay", "works_at", "Infosys", day(0), role="project manager")
    r = process_message(store, "Jay got promoted to director at Infosys!", day(90), groq_llm)
    assert r.error is None, r.error
    # The old role is closed either by the new role replacing it or by the model also ending it: both keep history.
    history = [(h["role"].lower(), h["current"]) for h in store.fact_history("Jay", "works_at")]
    assert history == [("project manager", False), ("director", True)]


def test_real_existing_custom_type_is_reused(store, groq_llm):
    store.add_relation("Jay", "plays_in_band_with", "Kishan", day(0), custom=True)
    process_message(store, "Riya also plays in a band with Kishan now.", day(1), groq_llm)
    types = {x["type"] for x in store.relations() if x["subject"] == "Riya" or x["object"] == "Riya"}
    assert "plays_in_band_with" in types


# --- the four fixes (2026-11-30), checked against the real model ---

def test_real_feelings_and_illness_are_not_attributes(store, groq_llm):
    store.add_entity("Ruby", "pet")
    r = process_message(store, "Ruby got really sick and we had to rush her to the vet. I'm still upset.", day(0),
                        groq_llm)
    assert r.extraction.attributes == []
    assert len(r.new_event_ids) >= 1


def test_real_continuing_a_story_revives_the_event(store, groq_llm):
    store.add_entity("Kishan", "person")
    package = store.add_event("Kishan helped me deliver a package", ["Kishan"], 2, day(1))
    r = process_message(store, "That package Kishan helped me with finally arrived at my aunt's place.", day(5),
                        groq_llm)
    assert r.revived_event_ids == [package]


def test_real_unnamed_band_is_named_after_its_owner(store, groq_llm):
    store.add_entity("Riya", "person")
    process_message(store, "Riya and I play in the same band.", day(0), groq_llm)
    assert store.get_entity("my band") is not None and store.get_entity("band") is None
    members = {x["subject"] for x in store.relations() if x["object"] == "my band"}
    assert members == {"Riya", "me"}


def test_real_role_is_a_title_not_a_verb(store, groq_llm):
    store.add_relation("Riya", "member_of", "my band", day(0), subject_kind="person")
    store.add_relation("me", "member_of", "my band", day(0))
    r = process_message(store, "Kishan also plays in the band with Riya and me now.", day(1), groq_llm)
    assert r.error is None, r.error
    kishan = [x for x in store.relations() if x["subject"] == "Kishan" and x["object"] == "my band"]
    assert kishan, "Kishan should be linked to the existing band"
    assert (kishan[0]["role"] or "").lower() not in {"plays", "play", "playing", "member"}


def test_real_outing_with_feelings_is_one_mid_event(store, groq_llm):
    r = process_message(store, "Watched a horror movie with Kishan last night, then we had dinner. "
                               "I was so scared but it was fun!", day(3), groq_llm)
    assert len(r.new_event_ids) == 1
    assert 4 <= store.get_event(r.new_event_ids[0])["importance"] <= 7


def test_real_named_cousin_is_one_node(store, groq_llm):
    store.add_entity("Riya", "person")
    process_message(store, "My cousin Riya plays the guitar.", day(0), groq_llm)
    assert store.get_entity("my cousin Riya") is None
    assert [a["value"] for a in store.attributes("Riya")] == ["guitar"]


# --- batches: several messages in one LLM call (real model) ---

def test_real_batch_is_one_call_and_knows_who_he_is(store, groq_llm):
    before = groq_llm.calls + groq_llm.cache_hits
    results = process_messages(store, [
        (day(0), "My friend Kishan lives in Valasan."),
        (day(1), "He has a dog called Ruby."),
        (day(2), "Yesterday he helped me carry a heavy package home.")], groq_llm)
    assert groq_llm.calls + groq_llm.cache_hits == before + 1
    assert len(results) == 3 and all(r.error is None for r in results)
    facts = {(x["subject"], x["type"], x["object"]) for x in store.relations()}
    assert ("Kishan", "lives_in", "Valasan") in facts and ("Kishan", "has_pet", "Ruby") in facts  # "He" = Kishan
    assert results[0].new_event_ids == [] and len(results[2].new_event_ids) == 1
    ev = store.get_event(results[2].new_event_ids[0])
    assert ev["created"] == day(2) and "Kishan" in ev["participants"]  # each message keeps its own time


def test_real_same_happening_twice_in_a_batch_is_stored_once(store, groq_llm):
    store.add_entity("Jay", "person")
    results = process_messages(store, [
        (day(0), "Jay and I went bowling tonight, it was great fun!"),
        (day(1), "Still thinking about the bowling with Jay last night, so much fun.")], groq_llm)
    assert store.stats()["events"] == 1
    assert results[1].new_event_ids == []


def test_real_batches_are_split_by_size(store, groq_llm):
    before = groq_llm.calls + groq_llm.cache_hits
    results = process_messages(store, [(day(0), "Kishan lives in Valasan."), (day(0), "Jay lives in Surat."),
                                       (day(0), "Riya lives in Pune.")], groq_llm, batch_size=2)
    assert groq_llm.calls + groq_llm.cache_hits == before + 2 and len(results) == 3
    assert {x["subject"] for x in store.relations() if x["type"] == "lives_in"} == {"Kishan", "Jay", "Riya"}


# --- ending facts (Phase 8): the user says something is no longer true (real model) ---

def test_real_no_longer_liked_is_ended(store, groq_llm):
    store.set_attribute("me", "likes", "Australia", day(0))
    store.set_attribute("me", "likes", "jazz", day(0))
    r = process_message(store, "I used to really like the idea of traveling to Australia, but I'm not so keen on "
                               "it anymore.", day(5), groq_llm)
    assert [v for _, v in r.ended_results] == [1]
    assert [a["value"] for a in store.attributes("me") if a["key"] == "likes"] == ["jazz"]
    history = store.attribute_history("me", "likes")
    assert ("Australia", False, day(5)) in [(h["value"], h["current"], h["valid_to"]) for h in history]


def test_real_finished_todo_is_removed(store, groq_llm):
    store.set_attribute("me", "todo", "Visit university library", day(0))
    store.set_attribute("me", "todo", "Update research proposal", day(0))
    process_message(store, 'I no longer need to track "Visit university library" on my to-do list. '
                           "I've already taken care of it.", day(1), groq_llm)
    assert [a["value"] for a in store.attributes("me") if a["key"] == "todo"] == ["Update research proposal"]


def test_real_changed_preference_ends_old_and_adds_new(store, groq_llm):
    store.set_attribute("me", "dislikes", "books about social dynamics", day(0))
    process_message(store, "I used to dislike books about social dynamics, but lately I've found them "
                           "pretty fascinating!", day(1), groq_llm)
    attrs = {(a["key"], a["value"].lower()) for a in store.attributes("me")}
    assert not any(k == "dislikes" for k, _ in attrs)
    assert any(k == "likes" and "social dynamics" in v for k, v in attrs)


# --- Memora-style tasks and documents (real model) ---

def test_real_casual_task_becomes_a_todo(store, groq_llm):
    r = process_message(store, "Yes, and speaking of different, I need to plan the field work schedule.", day(0),
                        groq_llm)
    assert r.error is None, r.error
    todos = [a["value"].lower() for a in store.attributes("me") if a["key"] == "todo"]
    assert any("field work" in t for t in todos)


def test_real_document_update_without_its_title(store, groq_llm):
    store.set_attribute("Energy Forecasting Project", "budget", "$850,000", day(0))
    store.set_attribute("Energy Forecasting Project", "stakeholder", "EPA", day(0))
    store.set_attribute("Energy Forecasting Project", "stakeholder", "City Council", day(0))
    r = process_message(store, "Actually, let's update the budget again from $850,000 to $1,200,000. And please "
                               "remove the EPA from the stakeholders.", day(1), groq_llm)
    assert r.error is None, r.error
    attrs = {(a["key"], a["value"]) for a in store.attributes("Energy Forecasting Project")}
    assert any(k == "budget" and "1,200,000" in v for k, v in attrs)
    assert ("stakeholder", "City Council") in attrs and ("stakeholder", "EPA") not in attrs


def test_real_wrong_key_changes_nothing(store, tmp_path):
    """A real call with a key that does not exist: the error is reported and the store is untouched."""
    from memo.llm import GroqLLM
    before = store.stats()
    r = process_message(store, "Kishan helped me", day(0), GroqLLM(api_key="gsk_this_key_does_not_exist",
                                                                    cache_dir=tmp_path))
    assert r.error and "401" in r.error
    assert store.stats() == before


# --- documents: the user's own words are kept as dated notes (Phase 12) ---

def test_user_words_drop_the_assistant_context():
    from memo.extract import user_words
    assert user_words("[the assistant had said: Who gets it?] The recipients are the design team.") == \
        "The recipients are the design team."
    assert user_words("No context here.") == "No context here."


def test_clean_output_reads_the_document_field():
    ex = clean_output({"document": "Email on onboarding  ", "attributes": []}, {}, message="Send it to Ana.")
    assert ex.document == "Email on onboarding"
    assert clean_output({"document": ""}, {}).document is None
    assert clean_output({"document": "me"}, {}).document is None


def test_document_notes_are_kept_in_order_under_one_name(store):
    from memo.extract import Extraction, MessageResult, _apply
    def apply(doc, text, when):
        r = MessageResult(known_names=[], candidate_event_ids=[], extraction=Extraction(document=doc))
        _apply(store, r.extraction, when, r, text)
        return r
    apply("Email on onboarding new hires", "[the assistant had said: Purpose?] It welcomes new hires.", day(0))
    apply("email onboarding new hires", "[the assistant had said: Recipients?] Send it to Ana and Raj.", day(0))
    apply("Email on onboarding new hires", "Please remove Raj from the recipients.", day(2))
    notes = [a["value"] for a in store.attributes("Email on onboarding new hires") if a["key"] == "note"]
    assert notes == ["2026-01-01 00:00: It welcomes new hires.", "2026-01-01 00:00: Send it to Ana and Raj.",
                     "2026-01-03 00:00: Please remove Raj from the recipients."]
    assert store.get_entity("email onboarding new hires") is None  # the second name was matched, not a new one


def test_generic_document_name_becomes_its_purpose():
    from memo.extract import Extraction, _name_generic_document
    aliases = {}
    first = Extraction(document="email", attributes=[{"entity": "email", "key": "purpose", "value": "Welcome new hires"}])
    _name_generic_document(first, aliases)
    assert first.document == "Welcome new hires" and first.attributes[0]["entity"] == "Welcome new hires"
    later = Extraction(document="the email", attributes=[])     # a later message in the batch says only "email"
    _name_generic_document(later, aliases)
    assert later.document == "Welcome new hires"                  # "the email" = the same email
    again = Extraction(document="email", attributes=[{"entity": "email", "key": "recipient", "value": "Ana"}])
    _name_generic_document(again, aliases)
    assert again.document == "Welcome new hires" and again.attributes[0]["entity"] == "Welcome new hires"
    empty = Extraction(document=None, attributes=[])                # no document at all: nothing happens
    _name_generic_document(empty, aliases)
    assert empty.document is None
    named = Extraction(document="Quarterly report", attributes=[])
    _name_generic_document(named, aliases)
    assert named.document == "Quarterly report"


def test_document_fields_without_the_document_field_still_keep_a_note(store):
    from memo.extract import Extraction, MessageResult, _apply_entries
    batch = [(day(0), "The agenda covered the budget review."), (day(0), "Hey, how are you?")]
    results = [MessageResult(known_names=[], candidate_event_ids=[], extraction=Extraction()) for _ in batch]
    entries = {1: {"document": "", "attributes": [{"entity": "Budget review meeting", "key": "agenda_item",
                                                   "value": "budget review"}]},
               2: {"document": ""}}
    _apply_entries(store, batch, results, entries, [], {"budget review meeting"})
    notes = [a["value"] for a in store.attributes("Budget review meeting") if a["key"] == "note"]
    assert notes == ["2026-01-01 00:00: The agenda covered the budget review."]   # small talk is not a note
