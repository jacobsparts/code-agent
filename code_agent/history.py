"""Read-only, unabridged exploration of persisted conversation history.

Use from the REPL (nothing is printed or attached automatically)::

    from code_agent.history import History
    h = History(db_path, conversation_id, high_water_mark)
    for ex in h.exchanges:
        print(ex.id, ex.user.text[:120], len(ex.steps))
    ex = h.exchange(6)                 # existing # Turn ID, not position
    for step in ex.steps:
        print(step.id, step.summary)
    s = ex.steps[0]                    # positional indexing/slicing
    s = ex.step(s.id)                  # stable assistant event sequence
    print(s.code)                      # full assistant text blocks
    print(s.outputs[0].text)           # full stdout, if persisted
    s.assistant.blocks                # all original typed blocks
    s.observations                    # recorded observations
    s.messages                        # underlying message handles
    h.message(s.id).raw               # detached original message dictionary
    h.events[0].payload               # detached original event payload
    h.preview("session://preview/key") # explicit blob lookup; raises if missing

Constructor arguments are the sessions.db path, sessions.session_id, and an
inclusive session_events.seq upper bound. Omit high_water_mark (or pass None)
to capture the current maximum once. To locate the DB, check
CODE_AGENT_SESSION_DB, otherwise ~/.code-agent/sessions.db; pass that path
explicitly. This module never initializes a database.
Use a known conversation ID, not the unrelated process-local turn counter.

Exchanges group genuine human input with the following assistant steps. Each
step contains one persisted assistant invocation and its following REPL/tool
output messages, ignoring intervening bookkeeping. Synthetic boundaries are
not real assistant invocations. Unassociated messages are exposed through
h.unassociated and exchange.unassociated rather than silently discarded.
Step.status is "recorded", "released", or "incomplete"; lack of output does
not prove an execution failed. Only persisted attempts can be recovered.

Exchanges/messages honor rewind and exec, but never apply rollup/coalescing
summaries. Events include the entire audit log up to the upper bound, including
abandoned branches. IDs are event sequences and need not be contiguous.
Collections are tuples of lightweight handles with compact reprs. Indexing
loads metadata, not full bodies; .raw/.payload/.blocks/.text explicitly load
content. Returned dictionaries/lists are detached and cannot mutate storage.
Attachments remain references in .raw; preview() explicitly loads associated
blobs, which are not event-versioned (the high-water mark bounds events only).
No missing, redacted, unpersisted, or provider-internal content is fabricated.
Connections are short-lived and opened with SQLite mode=ro; no transactions
are held across interactive exploration. Create a new History for new events.
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path


class Event:
    def __init__(self, history, seq, kind, created_at):
        self._history = history
        self.id = seq
        self.kind = kind
        self.created_at = created_at

    @property
    def payload(self):
        return self._history._payload(self.id)

    def __repr__(self):
        return f"<Event {self.id} {self.kind}>"


class Message:
    def __init__(self, history, row):
        self._history = history
        self.id = row["seq"]
        self.role = row["role"]
        self._preview = row["preview"] or ""
        self.chars = row["chars"] or 0
        self._input = bool(row["human_input"])
        self._output = (self.role == "user" and bool(row["repl_output"])) or self.role == "tool"
        self._synthetic = bool(row["synthetic"])
        self._released = bool(row["released"])

    @property
    def raw(self):
        return self._history._payload(self.id)["message"]

    @property
    def blocks(self):
        return self.raw.get("content", [])

    @property
    def text(self):
        raw = self.raw
        if self._input and raw.get("_user_content") is not None:
            return raw["_user_content"]
        if raw.get("_stdout") is not None:
            return raw["_stdout"]
        return "\n".join(b.get("text", "") for b in raw.get("content", [])
                         if b.get("type") == "text")

    def __repr__(self):
        return f"<Message {self.id} {self.role} chars={self.chars}>"


class Step:
    def __init__(self, assistant, outputs):
        self.id = assistant.id
        self.assistant = assistant
        self.outputs = tuple(outputs)
        self.messages = (assistant, *self.outputs)

    @property
    def code(self):
        return self.assistant.text

    @property
    def observations(self):
        return self.assistant.raw.get("_observations", [])

    @property
    def released(self):
        return self.assistant._released

    @property
    def status(self):
        if self.released:
            return "released"
        return "recorded" if self.outputs else "incomplete"

    @property
    def output_chars(self):
        return sum(m.chars for m in self.outputs)

    @property
    def summary(self):
        excerpt = " ".join(self.assistant._preview.split())
        return (f"{excerpt} | {len(self.outputs)} outputs, "
                f"{self.output_chars} chars, {self.status}")

    def __repr__(self):
        return f"<Step {self.id}: {self.summary}>"


class Exchange:
    def __init__(self, user, messages):
        self.id = user.id
        self.user = user
        self.messages = tuple(messages)
        steps = []
        unassociated = []
        assistant = None
        outputs = []
        for message in messages[1:]:
            if message.role == "assistant" and not message._synthetic:
                if assistant is not None:
                    steps.append(Step(assistant, outputs))
                assistant, outputs = message, []
            elif message._output and not message._synthetic and assistant is not None:
                outputs.append(message)
            else:
                unassociated.append(message)
                if message._synthetic and message.role == "assistant":
                    if assistant is not None:
                        steps.append(Step(assistant, outputs))
                    assistant, outputs = None, []
        if assistant is not None:
            steps.append(Step(assistant, outputs))
        self.steps = tuple(steps)
        self.unassociated = tuple(unassociated)

    def step(self, step_id):
        return next((s for s in self.steps if s.id == step_id), None) or _missing(step_id)

    def __repr__(self):
        return f"<Exchange {self.id} steps={len(self.steps)}>"


def _missing(identity):
    raise KeyError(identity)


class History:
    def __init__(self, db_path, conversation_id, high_water_mark=None):
        if high_water_mark is not None and (type(high_water_mark) is not int or high_water_mark < 0):
            raise ValueError("high_water_mark must be a nonnegative integer")
        self.db_path = str(Path(db_path).expanduser().resolve())
        self.conversation_id = conversation_id
        with closing(self._connect()) as conn:
            if conn.execute("SELECT 1 FROM sessions WHERE session_id = ?", (conversation_id,)).fetchone() is None:
                raise KeyError(conversation_id)
            maximum = conn.execute(
                "SELECT COALESCE(MAX(seq), 0) FROM session_events WHERE session_id = ?",
                (conversation_id,),
            ).fetchone()[0]
        self.high_water_mark = maximum if high_water_mark is None else min(maximum, high_water_mark)
        self._index()

    def _connect(self):
        conn = sqlite3.connect(Path(self.db_path).as_uri() + "?mode=ro", uri=True)
        conn.row_factory = sqlite3.Row
        return conn

    def _index(self):
        # Extract only bounded previews and grouping metadata, never full bodies.
        with closing(self._connect()) as conn:
            rows = conn.execute("""
                SELECT seq, created_at, event_type,
                    json_extract(payload_json, '$.target_seq') AS target,
                    json_extract(payload_json, '$.message.role') AS role,
                    json_extract(payload_json, '$.message._synthetic') AS synthetic,
                    json_type(payload_json, '$.message._final_result') IS NOT NULL AS released,
                    (json_type(payload_json, '$.message._user_content') NOT IN ('null')
                     OR EXISTS (SELECT 1 FROM json_each(payload_json, '$.message._render_segments')
                                WHERE json_extract(value, '$.type') = 'input')
                     OR (json_type(payload_json, '$.message._render_segments') IS NULL
                         AND json_type(payload_json, '$.message._stdout') IS NULL
                         AND COALESCE(ltrim(json_extract(payload_json, '$.message.content[0].text')), '') NOT LIKE '>>>%')) AS human_input,
                    (EXISTS (SELECT 1 FROM json_each(payload_json, '$.message._render_segments')
                             WHERE json_extract(value, '$.type') = 'stdout')
                     OR json_type(payload_json, '$.message._stdout') IS NOT NULL
                     OR (json_type(payload_json, '$.message._render_segments') IS NULL
                         AND ltrim(json_extract(payload_json, '$.message.content[0].text')) LIKE '>>>%')) AS repl_output,
                    (SELECT substr(json_extract(value, '$.text'), 1, 100)
                     FROM json_each(payload_json, '$.message.content')
                     WHERE json_extract(value, '$.type') = 'text' LIMIT 1) AS preview,
                    COALESCE(length(json_extract(payload_json, '$.message._stdout')),
                        (SELECT SUM(length(json_extract(value, '$.text')))
                         FROM json_each(payload_json, '$.message.content'))) AS chars
                FROM session_events WHERE session_id = ? AND seq <= ? ORDER BY seq
            """, (self.conversation_id, self.high_water_mark)).fetchall()
        self.events = tuple(Event(self, r["seq"], r["event_type"], r["created_at"]) for r in rows)
        self._messages = {r["seq"]: Message(self, r) for r in rows if r["role"] is not None}
        targets = {r["target"] for r in rows if r["event_type"] == "rewind"}
        snapshots = {0: ()}
        active = []
        for row in rows:
            seq, kind = row["seq"], row["event_type"]
            if kind == "message_added" and seq in self._messages:
                active.append(self._messages[seq])
            elif kind == "rewind" and type(row["target"]) is int:
                active = list(snapshots.get(row["target"], ()))
            elif kind == "exec":
                active = []
            if seq in targets:
                snapshots[seq] = tuple(active)
        self.messages = tuple(active)
        exchanges = []
        unassociated = []
        current = []
        for message in active:
            if message.role == "user" and message._input and not message._synthetic:
                if current:
                    exchanges.append(Exchange(current[0], current))
                current = [message]
            elif current:
                current.append(message)
            else:
                unassociated.append(message)
        if current:
            exchanges.append(Exchange(current[0], current))
        self.exchanges = tuple(exchanges)
        self.unassociated = tuple(unassociated)

    def _payload(self, seq):
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT payload_json FROM session_events WHERE session_id = ? AND seq = ? AND seq <= ?",
                (self.conversation_id, seq, self.high_water_mark),
            ).fetchone()
        if row is None:
            raise KeyError(seq)
        return json.loads(row[0])

    def exchange(self, exchange_id):
        return next((ex for ex in self.exchanges if ex.id == exchange_id), None) or _missing(exchange_id)

    def message(self, seq):
        return self._messages[seq]

    def preview(self, uri):
        key = uri.removeprefix("session://preview/")
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT b.content FROM preview_blobs b JOIN session_preview_blobs s ON s.key = b.key "
                "WHERE s.session_id = ? AND b.key = ?", (self.conversation_id, key),
            ).fetchone()
        if row is None:
            raise FileNotFoundError(uri)
        return row[0]

    def __repr__(self):
        return (f"<History {self.conversation_id!r} through={self.high_water_mark} "
                f"exchanges={len(self.exchanges)} events={len(self.events)}>")
