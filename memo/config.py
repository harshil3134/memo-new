"""All settings for memo-new. Edit the values here; scripts take no command-line arguments.

Later phases add their settings to this file (forgetting curve, LLM prompts, benchmarks).
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"  # secrets live here (gitignored), one KEY=value per line


def _read_env_file(path: Path) -> dict:
    """Read KEY=value lines from the .env file. Blank lines and # comments are skipped."""
    values = {}
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip().strip('"').strip("'")
    return values


_env = _read_env_file(ENV_FILE)

# --- Neo4j (a local instance created and started in Neo4j Desktop) ---
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = _env.get("NEO4J_PASSWORD", "")  # set in .env (not committed): NEO4J_PASSWORD=...

# Every node carries a graph_id, so many conversations can share one Neo4j database
# (Neo4j Community has only one). The demo uses this id; benchmarks use one id per conversation.
DEFAULT_GRAPH_ID = "demo"

# --- Forgetting curve (Phase 1, memo/decay.py) ---
# retention = exp(-days_since_last_mention / S). A memory is forgotten when retention < FORGET_THRESHOLD,
# i.e. after S * ln(1 / FORGET_THRESHOLD) days, which is about 2.3 * S days for a threshold of 0.1.
# Starting stability S (days) for each importance score:
STABILITY_BY_IMPORTANCE = {
    1: 4,    # forgotten after ~9 days    (e.g. "Kishan helped me deliver a package")
    2: 5,    # ~12 days
    3: 6,    # ~14 days
    4: 10,   # ~23 days
    5: 20,   # ~46 days                   (e.g. "watched a horror movie with Kishan, then dinner")
    6: 30,   # ~69 days
    7: 60,   # ~4.5 months
    8: 180,  # ~14 months
}
PERMANENT_IMPORTANCE = 9   # importance >= this never fades (e.g. "I had head surgery when I was 8")
FORGET_THRESHOLD = 0.1     # retention below this = forgotten
RECALL_GROWTH = 2.0        # each mention multiplies S by this (spaced repetition)
FORGETTING_ENABLED = True  # False = nothing is ever forgotten (to measure what forgetting costs in benchmarks)

# --- Graph (Phase 2, memo/store.py) ---
SELF_NAME = "me"  # the user's own node; it always has kind "self"
ENTITY_KINDS = {"self", "person", "place", "pet", "thing"}  # "thing" = not known yet
# Relations = links between two entities (people, places, pets, organisations, owned things).
# Facts that can only have one current value. Adding a new value closes the old edge (kept as history).
SINGLE_VALUED = {"lives_in", "born_in", "from"}  # works_at is not: people can have two jobs
# Relations that mean the same both ways: "A friend_of B" = "B friend_of A", so only one edge is kept.
SYMMETRIC = {"friend_of", "partner_of", "married_to", "sibling_of", "relative_of", "colleague_of",
             "neighbour_of"}
# Relation types are OPEN: the LLM may name a new one when nothing fits. To stop duplicates, every prompt lists
# these core types plus all types already used in the graph, and the LLM must reuse one when the meaning matches.
# Types not in this dict are stored with custom = true. A relation can carry a role (works_at {role: "CTO"}).
CORE_RELATION_TYPES = {
    # people
    "friend_of": "friends", "partner_of": "romantic partner / dating", "married_to": "spouse",
    "parent_of": "subject is the parent of object", "child_of": "subject is the child of object",
    "sibling_of": "brother or sister (role = brother / sister / twin)",
    "relative_of": "any other family (role = cousin / uncle / aunt / grandparent / in-law ...)",
    "colleague_of": "work together (role = how, e.g. teammate)",
    "manager_of": "subject manages / is the boss of object", "mentor_of": "subject teaches or mentors object",
    "neighbour_of": "live next to each other",
    # organisations and places
    "works_at": "employed by an organisation (role = job title: CEO, CTO, director, project manager...)",
    "studies_at": "school / college / university (role = course or year)",
    "member_of": "club, team, band, group (role = position in it)",
    "lives_in": "current home city or place", "from": "hometown / where they come from",
    "born_in": "place of birth",
    # things
    "has_pet": "owns an animal", "owns": "owns a thing (car, house, company...)",
}
MAX_RELATION_TYPE_WORDS = 4  # a longer type name is more likely an event ("went_to_cinema_with_on_friday")
MAX_ROLE_WORDS = 6

# Attributes = plain values about one entity (birthday, job, hobby...). Stored as (:Attribute) nodes with history.
# Keys are free snake_case words; these are suggested to the LLM so the same thing gets the same key.
ATTRIBUTE_KEYS = ["birthday", "age", "job", "hobby", "likes", "dislikes", "allergy", "diet", "nickname",
                  "language", "appearance", "todo", "goal"]  # no "health"/"mood": they invite short-term states ("really sick")
# Keys for passing states. They are dropped even if the LLM uses them: a mood is not a lasting fact, and
# attributes never fade. Feelings belong in the event that caused them.
TEMPORARY_ATTRIBUTE_KEYS = {"emotion", "emotions", "mood", "feeling", "feelings", "state", "current_state",
                            "status", "condition", "current_condition"}
# Keys that can hold several values at once. Every other key has one current value: a new one closes the old.
MULTI_VALUED_ATTRIBUTES = {"hobby", "likes", "dislikes", "allergy", "language", "nickname", "personality",
                           "todo", "goal",
                           # list fields of documents (project proposals, emails, meeting notes...)
                           "objective", "deliverable", "stakeholder", "key_point", "attendee", "agenda_item",
                           "milestone", "risk", "requirement", "action_item", "recipient",
                           # the user's own words dictating or changing a document, kept verbatim with their date
                           "note"}
# Documents the user keeps working on (entities with attributes) shown to the LLM even when a message does not
# repeat their name ("update the budget to $1.2M"), most recently updated first.
MAX_RECENT_DOCUMENTS = 8
# Names that say only what kind of document it is; such a document is renamed to its title/subject/purpose.
GENERIC_DOCUMENT_NAMES = {"email", "my email", "the email", "e-mail", "proposal", "project proposal",
                          "my proposal", "the proposal", "meeting notes", "my meeting notes", "meeting", "notes",
                          "report", "document", "post", "social media post", "presentation", "plan"}
# Attribute keys that only documents have: a message setting one of them works on that document (its words are
# kept as a note even when the model leaves the `document` field empty).
DOCUMENT_FIELDS = {"title", "subject", "purpose", "description", "budget", "timeline", "call_to_action",
                   "objective", "deliverable", "stakeholder", "key_point", "attendee", "recipient", "agenda_item",
                   "milestone", "risk", "requirement", "action_item", "decision", "key_decision"}
# A document name the model gives is matched to a stored one when their content words overlap this much (Jaccard).
DOCUMENT_MATCH_OVERLAP = 0.5
# Recall: a question that shares this share of a stored document's name words gets that document in focus
# ("Write an email about: <purpose>" finds the email named by its purpose, even in slightly other words).
RECALL_DOCUMENT_SHARE = 0.6
MAX_KNOWN_FACTS = 60  # current facts shown to the LLM so it can end or update the exact stored fact (Phase 8)

# --- Summaries of faded events (Phase 5, memo/consolidate.py) ---
SUMMARY_MAX_WORDS = 80  # one summary per entity; old summary + newly faded events are merged into it

# --- Recall (Phase 6, memo/recall.py) ---
RECALL_K = 10            # how many memories (events) recall() returns at most
# How sure a memory "feels", from its retention: >= CLEAR is "clear", >= FADING is "fading", else "faint".
RECALL_CLEAR = 0.6
RECALL_FADING = 0.3
# Relevance of an event to the question: it involves someone the question names -> 1.0, only a neighbour of
# them (e.g. Kishan's brother) -> NEIGHBOUR_WEIGHT; each content word shared with the question adds WORD_BONUS.
RECALL_NEIGHBOUR_WEIGHT = 0.5
RECALL_WORD_BONUS = 0.5

# --- Vector search (Phase 13, memo/embed.py): find memories by meaning, not only by shared words ---
VECTOR_SEARCH = True     # False = recall exactly as before (no embeddings written or used)
EMBED_MODEL = "BAAI/bge-small-en-v1.5"   # local (fastembed, ONNX), 384 numbers per text, free
EMBED_CACHE_DIR = PROJECT_ROOT / "cache" / "fastembed"  # downloaded model files (gitignored)
RECALL_VECTOR_MIN = 0.5     # cosine below this is never related (bge-small with its query instruction)
# Closeness = where a memory sits between the median and the best similarity for this question (0..1, embed.py).
RECALL_VECTOR_WEIGHT = 2.0  # relevance += WEIGHT x closeness
RECALL_VECTOR_JOIN = 0.5    # an event outside the focus scope joins when its closeness is at least this
RECALL_VECTOR_K = 20        # ... at most this many such events
RECALL_VECTOR_FACT_JOIN = 0.7  # a fact of an entity outside the focus joins "Related details" from this closeness
RECALL_VECTOR_FACTS = 8     # ... at most this many such facts

# --- LLM (Phase 4, memo/llm.py) ---
LLM_PROVIDER = "groq"   # "groq" (cloud API) or "ollama" (local, start with: ollama serve)
LLM_TEMPERATURE = 0     # 0 = (almost) the same answer for the same prompt
LLM_SEED = 42
LLM_TIMEOUT = 300       # seconds per call
LLM_MAX_RETRIES = 4     # retries when the API says "too many requests" (HTTP 429) or has a server error
LLM_MAX_WAIT = 30       # seconds; if the API asks us to wait longer (e.g. the daily token limit), stop with an error
LLM_FALLBACK_PAUSE = 600  # seconds the chat app stays on the fallback model before trying the main one again
LLM_MAX_WAIT_PER_MINUTE = 65  # seconds; a per-minute limit (Groq free tier: 8,000 tokens/min) is always waited out
LLM_CACHE_ENABLED = True  # same provider + model + prompt -> answer read from disk, no API call
LLM_CACHE_DIR = Path(__file__).resolve().parent.parent / "cache" / "llm"

# Groq (https://console.groq.com). Put the key in .env in the project root:  GROQ_API_KEY=gsk_...
# It is read from there (or from the environment), never written in this file, so it can't end up in git.
# More keys: add more lines whose name starts with GROQ (e.g. GROQ_API_KEY_2=gsk_...). They are used in file
# order: when one key hits its daily limit or is rejected, the client switches to the next one.
# Which .env keys to use (names, in order). None = every GROQ* key. The paid Dev Tier keys (GROQ_API_KEY, groq_2)
# are for benchmark runs; fixing and testing uses the free keys (user, 2026-12-02).
GROQ_FREE_KEYS = ["GROQ_API_KEY_3", "GROQ_API_KEY_4", "GROQ_API_KEY_5", "GROQ_API_KEY_6"]
GROQ_DEV_TIER_KEYS = ["GROQ_API_KEY", "groq_2"]
GROQ_USE_KEYS = GROQ_FREE_KEYS
GROQ_API_KEYS = [v for k, v in _env.items() if k.upper().startswith("GROQ") and v
                 and (GROQ_USE_KEYS is None or k in GROQ_USE_KEYS)] or \
                ([os.environ["GROQ_API_KEY"]] if os.environ.get("GROQ_API_KEY") and GROQ_USE_KEYS is None else [])
GROQ_API_KEY = GROQ_API_KEYS[0] if GROQ_API_KEYS else ""
GROQ_URL = "https://api.groq.com/openai/v1"
# gpt-oss models support strict JSON schemas (the answer always matches). 20b is cheaper and faster.
GROQ_MODEL = "openai/gpt-oss-120b"
GROQ_FALLBACK_MODEL = "openai/gpt-oss-20b"  # chat app: used when every key hits the 120b daily limit (own quota)
GROQ_REASONING_EFFORT = "medium"  # gpt-oss "thinks" before answering: "low", "medium" or "high"
# Per step (the name of the LLM call), overriding GROQ_REASONING_EFFORT. Reasoning is ~half of all extraction
# tokens (Phase 12). Steps: extract-memories, generate-reply, summarize-faded-events, answer-question, judge-answer.
# Phase 12: replies and summaries lose nothing on "low"; extraction must stay "medium" (low drops facts).
REASONING_EFFORT_BY_STEP = {"generate-reply": "low", "answer-question": "low", "summarize-faded-events": "low"}

# Ollama (local)
OLLAMA_URL = "http://localhost:11434"
OLLAMA_MODEL = "qwen2.5:7b-instruct-q4_K_M"
OLLAMA_NUM_CTX = 8192   # context window in tokens (Ollama's default is smaller)

# --- Reading messages (Phase 4, memo/extract.py) ---
SELF_ALIASES = {"me", "i", "myself", "user", "the user"}  # names the LLM may use for the user -> SELF_NAME
# Messages per LLM call. The ~2,300 tokens of instructions are paid once per batch, not once per message.
# Keep a batch well under Groq's free-tier 8,000 tokens per minute (instructions + messages + answer).
BATCH_SIZE = 10
# Messages less than this many minutes apart are one conversation (a sitting). Batches are made of whole
# conversations, and document questions get the original conversations about the document (memo/conversation.py).
SESSION_GAP_MINUTES = 30
# Keep every user message word for word (Message nodes; no LLM). Raw messages do not fade: they are only read back
# for questions that ask for a document (write the email / meeting notes / proposal ...).
KEEP_RAW_MESSAGES = True
RECALL_CONVERSATION_SHARE = 0.6   # a message about the document holds this share of the question's title words
RECALL_CONVERSATION_MAX = 80      # at most this many original messages in one answer prompt
EXTRACT_PROMPT = "full"  # "full" or "compact" (compact: -26% tokens but 67/75 vs 74/75 on the real extraction tests)
MAX_CANDIDATE_EVENTS = 20  # how many known events the LLM is shown to spot "this was mentioned again"
# A "new" event whose words overlap a known event at least this much (Jaccard, 0-1) is treated as a mention
# of that event instead, because small models often re-add an event instead of recalling it.
DUPLICATE_OVERLAP = 0.6
# Small words left out of that overlap, so "I ... the ... my" doesn't make different events look the same.
STOPWORDS = {"i", "me", "my", "a", "an", "the", "and", "with", "to", "of", "at", "in", "on", "for", "we", "our",
             "was", "were", "had", "it", "is", "that", "then", "today", "yesterday", "last", "night"}

# --- Benchmarks (Phase 8, memo/bench/, scripts/run_memora.py) ---
RESULTS_DIR = PROJECT_ROOT / "results"            # reports are written here (gitignored)
MEMORA_DIR = PROJECT_ROOT / "third_party" / "Memora"  # copy of the Memora repo (commit a6493188), gitignored
MEMORA_PERIOD = "weekly"                          # "weekly" (~150 sessions), "monthly" (~600), "quarterly" (~2000)
MEMORA_PERSONAS = ["academic_researcher", "software_engineer", "startup_founder"]         # any of the 10 persona folder names in data/<period>/
MEMORA_MAX_SESSIONS = None   # None = every session; a number = only the first N (a cheap smoke test)
MEMORA_QUESTION_LIMIT = None  # None = every question; a number = only the first N
MEMORA_FORGETTING_MODES = [True]  # [True, False] = also a forgetting-off graph (no difference over one week)
MEMORA_ASSISTANT_CONTEXT_CHARS = 300     # how much of the assistant's previous turn is shown with a user turn
# Messages per LLM call while replaying Memora (BATCH_SIZE stays for the demo/tests). 20 halves the instructions
# overhead and still fits Groq's free-tier 8,000 tokens/minute; a batch that does not fit is split automatically.
MEMORA_BATCH_SIZE = 20
MEMORA_RECALL_K = 100  # memories per answer; "total spending this week" needs every small event, not the top 10


# --- Chat app (Phase 9, chat_app.py) ---
CHAT_GRAPH_ID = "chat"        # the chat app's own graph (separate from "demo" and the benchmarks)
CHAT_CONTEXT_TURNS = 6        # recent chat turns shown to the answering LLM besides the recalled memory
CHAT_STATE_FILE = PROJECT_ROOT / "cache" / "chat_state.json"  # chat history + simulated clock (gitignored)
CHAT_GRAPH_MAX_EVENTS = 30    # most recent live events drawn in the graph picture

# --- Tracing (Phase 10, memo/tracing.py) ---
# Langfuse keys go in .env: LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, LANGFUSE_BASE_URL. Without keys: no tracing.
TRACING_ENABLED = True
LANGFUSE_PUBLIC_KEY = _env.get("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_SECRET_KEY = _env.get("LANGFUSE_SECRET_KEY", "")
LANGFUSE_BASE_URL = _env.get("LANGFUSE_BASE_URL") or _env.get("LANGFUSE_HOST") or "https://cloud.langfuse.com"
TRACING_ENVIRONMENT = "development"  # Langfuse environment, keeps these traces apart from any later "production"
# USD per 1 million tokens: (input, cached input, output); reasoning tokens are billed as output. Used for the cost
# shown on each traced LLM call. A model missing here shows tokens without cost. Check https://groq.com/pricing:
# 0.15 / 0.075 / 0.60 is the widely cited gpt-oss-120b price; a Dec 2026 report says it rose to 0.33 / ? / 0.71.
LLM_PRICES = {
    "openai/gpt-oss-120b": (0.15, 0.075, 0.60),
}

# --- Our own test set (Phase 11, memo/bench/golden.py, evals/golden/) ---
EVAL_SET = PROJECT_ROOT / "evals" / "golden" / "v0.json"
EVAL_DATASET_PREFIX = "memo-golden"   # Langfuse dataset name = <prefix>-<version>, e.g. memo-golden-v0
EVAL_BATCH_SIZE = 10                  # user messages per extraction call while replaying a scenario
EVAL_JUDGE_MODEL = "openai/gpt-oss-120b"  # same judge for every run so scores compare (20b misjudged "Meera" and
                                         # failed to produce JSON in the first run, 2026-12-02)
EVAL_KEEP_GRAPHS = False              # True = keep the eval_* graphs after a run, to look at them in Neo4j
