"""
memory.py - conversation history, one list of messages per session_id.

In-memory for Day 1 (a plain dict). Kept behind this class on purpose:
if you ever need history to survive a server restart, you swap the
dict inside this class for Redis/a database and nothing outside this
file has to change - app.py just keeps calling get_history()/append().
"""

import config


class ConversationStore:
    def __init__(self):
        self._sessions = {}  # session_id -> list of {"role", "content"}

    def get_history(self, session_id):
        return self._sessions.get(session_id, [])

    def append(self, session_id, role, content):
        history = self._sessions.setdefault(session_id, [])
        history.append({"role": role, "content": content})

        # Keep only the last N turns (a "turn" = one user + one assistant
        # message, so 2 * MAX_HISTORY_TURNS entries) so the prompt sent to
        # the LLM doesn't grow unbounded as a session gets long.
        max_entries = config.MAX_HISTORY_TURNS * 2
        if len(history) > max_entries:
            self._sessions[session_id] = history[-max_entries:]

    def clear(self, session_id):
        self._sessions.pop(session_id, None)


# One shared instance for the whole app - imported wherever history is needed.
store = ConversationStore()