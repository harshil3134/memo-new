"""Chat with the memory and watch it work (Phase 9). Run: streamlit run chat_app.py   (needs Neo4j and the LLM)

Left: the chat. Under each of your messages, "saved" shows what went into the graph (and what was thrown away,
with the reason). Under each reply, "recalled" shows the exact memory text the reply was written from.
Right: the graph picture, live memories with their retention, details and summaries.
Sidebar: move the simulated clock forward (+1 day / week / month) to watch memories fade, get summarized and
deleted; mention one again in the chat to revive it.

Uses its own graph (config.CHAT_GRAPH_ID = "chat"). The chat history and the clock offset are kept in
config.CHAT_STATE_FILE, so a restart continues where you left off. Each message costs ~2 LLM calls.
"""

import json
import uuid
from datetime import datetime, timedelta

import streamlit as st

from memo import config, tracing
from memo.chat import advance, chat_turn, detail_rows, graph_dot, memory_rows, summary_rows
from memo.llm import FallbackLLM, GroqLLM, make_llm
from memo.store import MemoryStore

st.set_page_config(page_title="memo-new chat", layout="wide")


# --- state: chat turns + clock offset, kept in a JSON file ---

def new_state() -> dict:
    """A fresh chat. session_id groups its turns in Langfuse (Sessions view)."""
    return {"offset_days": 0.0, "turns": [], "session_id": f"chat-{uuid.uuid4().hex[:8]}"}


def load_state() -> dict:
    if config.CHAT_STATE_FILE.exists():
        state = json.loads(config.CHAT_STATE_FILE.read_text())
        state.setdefault("session_id", new_state()["session_id"])  # chats saved before tracing existed
        return state
    return new_state()


def save_state(state: dict) -> None:
    config.CHAT_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    config.CHAT_STATE_FILE.write_text(json.dumps(state, ensure_ascii=False, indent=1))


def sim_now(state: dict) -> datetime:
    """Real time + the days the user skipped ahead."""
    return datetime.now() + timedelta(days=state["offset_days"])


@st.cache_resource
def get_store() -> MemoryStore:
    return MemoryStore(config.CHAT_GRAPH_ID)


@st.cache_resource
def get_llm():
    """The main model; when its daily limit is used up on every key, the smaller fallback model (own quota)."""
    llm = make_llm()
    if config.LLM_PROVIDER == "groq" and config.GROQ_FALLBACK_MODEL:
        return FallbackLLM(llm, GroqLLM(model=config.GROQ_FALLBACK_MODEL))
    return llm


def show_lines(report: dict[str, list[str]]) -> None:
    for kind, lines in report.items():
        st.markdown(f"**{kind}**")
        st.markdown("\n".join(f"- {line}" for line in lines))


try:
    store = get_store()
    store.stats()
except Exception as e:  # Neo4j not running or wrong password
    st.error(f"Neo4j is not reachable: {e}\n\nStart your instance in Neo4j Desktop, then reload this page.")
    st.stop()
llm = get_llm()
state = load_state()


def add_clock_turn(label: str, report: dict) -> None:
    state["turns"].append({"role": "clock", "text": label, "time": f"{sim_now(state):%Y-%m-%d %H:%M}",
                           "report": report})


# --- sidebar: clock and controls ---

with st.sidebar:
    st.header("Clock")
    now = sim_now(state)
    st.metric("Simulated now", f"{now:%a %d %b %Y}", f"+{state['offset_days']:.0f} days" if state["offset_days"]
              else "real time")
    cols = st.columns(3)
    for col, (label, days) in zip(cols, [("+1 day", 1), ("+1 week", 7), ("+1 month", 30)]):
        if col.button(label, width="stretch"):
            state["offset_days"] += days
            with st.spinner("Forgetting..."):
                add_clock_turn(f"skipped ahead {label[1:]}",
                               advance(store, sim_now(state), llm, days, state["session_id"]))
                tracing.flush()
            save_state(state)
            st.rerun()
    st.caption("Skipping ahead runs forgetting: faded memories are summarized into the people's summaries "
               "(LLM) and deleted.")

    st.header("Memory")
    stats = store.stats()
    st.write(f"{stats['nodes']} entities, {stats['current_edges']} relations, {stats['attributes']} details, "
             f"{stats['events']} memories, {stats['summaries']} summaries")
    if getattr(llm, "on_backup", False):
        st.warning(f"Daily limit reached for {llm.primary.model}: using {llm.backup.model} for now "
                   "(weaker at reading messages).")
    st.caption(f"Graph `{config.CHAT_GRAPH_ID}`, LLM {config.LLM_PROVIDER}/{llm.model}. "
               f"This session: {llm.calls} LLM calls, {llm.cache_hits} from cache, {llm.tokens:,} tokens.")

    if tracing.enabled():
        st.caption(f"Tracing to Langfuse ({config.LANGFUSE_BASE_URL}), session `{state['session_id']}`.")
    with st.expander("Start over"):
        sure = st.checkbox("Yes, delete this chat and its memory graph")
        if st.button("Clear everything", disabled=not sure):
            store.clear()
            save_state(new_state())
            st.rerun()


# --- main: chat on the left, memory on the right ---

chat_col, memory_col = st.columns([3, 2], gap="large")

with chat_col:
    st.subheader("Chat")
    if not state["turns"]:
        st.info("Tell me about yourself, the people in your life, what happened today... then ask about it later, "
                "skip ahead in time, and ask again.")
    for turn in state["turns"]:
        if turn["role"] == "clock":
            with st.container(border=True):
                st.caption(f"🕒 {turn['time']}: {turn['text']}")
                if turn["report"]:
                    show_lines(turn["report"])
                else:
                    st.caption("nothing faded")
            continue
        with st.chat_message(turn["role"]):
            st.markdown(turn["text"])
            if turn["role"] == "user":
                with st.expander(f"saved ({turn['time']})"):
                    show_lines(turn["saved"]) if turn["saved"] else st.caption("nothing saved")
            elif turn.get("memory"):
                with st.expander(f"recalled{' (answered by ' + turn['model'] + ')' if turn.get('model') else ''}"):
                    st.code(turn["memory"], language=None, wrap_lines=True)

message = st.chat_input("Say something, or ask about something you said before")
if message:
    history = [t for t in state["turns"] if t["role"] in ("user", "assistant")]
    with chat_col, st.chat_message("user"):
        st.markdown(message)
    with chat_col, st.spinner("Saving and recalling..."):
        turn = chat_turn(store, message, sim_now(state), llm, history, state["session_id"])
        tracing.flush()  # show the trace in Langfuse right away
    if turn["forgotten"]:
        add_clock_turn("time passed", turn["forgotten"])
    stamp = f"{sim_now(state):%Y-%m-%d %H:%M}"
    state["turns"].append({"role": "user", "text": message, "time": stamp, "saved": turn["saved"]})
    state["turns"].append({"role": "assistant", "text": turn["reply"], "time": stamp, "memory": turn["memory"],
                           "model": getattr(llm, "last_model", llm.model)})
    save_state(state)
    st.rerun()

with memory_col:
    st.subheader("Memory")
    now = sim_now(state)
    graph_tab, events_tab, details_tab, summaries_tab = st.tabs(["Graph", "Memories", "Details", "Summaries"])
    with graph_tab:
        if stats["nodes"]:
            st.graphviz_chart(graph_dot(store, now), width="stretch")
            st.caption("Boxes = entities (first details inside). Notes = memories, green = clear, grey = faint.")
        else:
            st.caption("Empty: say something first.")
    with events_tab:
        rows = memory_rows(store, now)
        if rows:
            st.dataframe(rows, hide_index=True, width="stretch", column_config={
                "retention": st.column_config.ProgressColumn("retention", min_value=0, max_value=1, format="%.2f"),
                "text": st.column_config.TextColumn("memory", width="large")})
        else:
            st.caption("No live memories.")
    with details_tab:
        rows = detail_rows(store)
        st.dataframe(rows, hide_index=True, width="stretch") if rows else st.caption("No details yet.")
    with summaries_tab:
        rows = summary_rows(store)
        if rows:
            for r in rows:
                st.markdown(f"**{r['about']}** ({r['events']} faded memories, updated {r['updated']})")
                st.write(r["summary"])
        else:
            st.caption("No summaries yet: skip ahead until memories fade.")
