"""Conversations (Phase 12): messages close together in time belong to one sitting.

Used two ways (the way Supermemory keeps related messages together):
- B, reading: process_messages sends whole conversations to the model (pack_sessions), never the end of one chat
  mixed with the start of another, so "The agenda was ..." is read together with "The meeting was about ...".
- A, recall: the raw messages are kept (store.add_message); a question asking for a document gets the original
  conversations about it (recall.document_conversations), so a detail the extraction misfiled is not lost.

    sessions = split_sessions(messages, when=lambda m: m[0])     # [[m, m, m], [m, m], ...]
    batches = pack_sessions(sessions, size=20)                    # whole sessions per batch, at most 20 messages
"""

from datetime import timedelta

from memo import config


def split_sessions(items: list, when=lambda item: item[0], gap_minutes: int | None = None) -> list[list]:
    """Items in time order -> conversations: a new one starts after a gap longer than gap_minutes."""
    gap = timedelta(minutes=config.SESSION_GAP_MINUTES if gap_minutes is None else gap_minutes)
    sessions = []
    for item in items:
        if sessions and when(item) is not None and when(sessions[-1][-1]) is not None \
                and when(item) - when(sessions[-1][-1]) <= gap:
            sessions[-1].append(item)
        else:
            sessions.append([item])
    return sessions


def pack_sessions(sessions: list[list], size: int) -> list[list]:
    """Batches of at most `size` items made of whole sessions, in order. A session longer than `size` is cut into
    pieces of `size` (it cannot fit one call); a session is never split to fill up a batch."""
    batches, current = [], []
    for session in sessions:
        if len(session) > size:
            if current:
                batches.append(current)
                current = []
            batches += [session[i:i + size] for i in range(0, len(session), size)]
            continue
        if len(current) + len(session) > size:
            batches.append(current)
            current = []
        current += session
    if current:
        batches.append(current)
    return batches


def new_session_starts(times: list) -> set[int]:
    """Indexes (0-based) of the items that start a new conversation after the first one."""
    gap = timedelta(minutes=config.SESSION_GAP_MINUTES)
    return {i for i in range(1, len(times))
            if times[i] is not None and times[i - 1] is not None and times[i] - times[i - 1] > gap}
