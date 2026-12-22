import warnings
from pathlib import Path

import pytest

from code_agent.cli.rewind import (
    _extract_released_assistant_text,
    _find_last_assistant_text,
    build_exchanges_from_events,
)
from code_agent.convo import Convo
from code_agent.repl_agent import REPLMixin, ToolREPL
from code_agent.repl_events import (
    ReplEvent,
    direct_call_name,
    events_output_text,
    normalize_worker_message,
)


def test_rewind_extracts_released_text_from_canonical_blocks():
    message = {
        "role": "assistant",
        "content": [
            {"type": "reasoning", "text": "private"},
            {"type": "text", "text": "emit('done', release=True)"},
        ],
    }

    assert _extract_released_assistant_text(message) == "done"
    assert _find_last_assistant_text([message]) == "emit('done', release=True)"


def test_rewind_builds_exchange_from_canonical_assistant_blocks():
    events = [
        {
            "seq": 1,
            "event_type": "message_added",
            "payload": {
                "message": {
                    "role": "user",
                    "content": [{"type": "text", "text": "request"}],
                    "_render_segments": [{"type": "input", "content": "request"}],
                }
            },
        },
        {
            "seq": 2,
            "event_type": "message_added",
            "payload": {
                "message": {
                    "role": "assistant",
                    "content": [
                        {"type": "text", "text": "emit('finished', release=True)"}
                    ],
                }
            },
        },
    ]

    exchanges = build_exchanges_from_events(events)

    assert len(exchanges) == 1
    assert exchanges[0].assistant_preview == "finished"


def test_normalize_worker_message_maps_known_and_unknown_types():
    assert normalize_worker_message("output", "value\n") == ReplEvent(
        kind="output",
        text="value\n",
    )
    assert normalize_worker_message("emit", "done\n") == ReplEvent(
        kind="final_emit",
        text="done\n",
    )
    assert normalize_worker_message("custom", "text\n") == ReplEvent(
        kind="worker_output",
        text="text\n",
        data={"message_type": "custom"},
    )


def test_direct_call_name_is_structural_and_does_not_leak_warnings():
    source = 'edit("path", "bad' + chr(92) + 'q", "new")'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert direct_call_name(source) == "edit"

    assert caught == []
    assert direct_call_name("result = edit('a', 'b', 'c')") is None
    assert direct_call_name("print(edit('a', 'b', 'c'))") == "print"
    assert direct_call_name("obj.method()") is None


def test_events_output_text_uses_statement_echo_and_omits_metadata():
    events = [
        ReplEvent(
            kind="statement_started",
            data={"echo": ">>> value\n"},
        ),
        ReplEvent(kind="output", text="1\n"),
        ReplEvent(kind="tool_called", data={"name": "demo", "args": {}}),
        ReplEvent(kind="tool_returned", data={"name": "demo", "result": None}),
        ReplEvent(kind="statement_finished", data={"had_error": False}),
    ]

    assert events_output_text(events) == ">>> value\n1\n"


def test_execute_publishes_statement_boundaries_in_order():
    agent = REPLMixin()
    agent.complete = False
    streamed = []
    completed_statements = []
    agent.on_repl_event = streamed.append
    agent.on_statement_events = lambda events: completed_statements.append(list(events))
    repl = ToolREPL(echo=False)
    repl.inject_builtins()
    try:
        output, pure_syntax_error, events, corrected_code = agent._execute_with_tool_handling(
            repl,
            "value = 1\nprint(value)",
        )
    finally:
        repl.close()

    assert pure_syntax_error is False
    assert corrected_code == "value = 1\nprint(value)"
    assert output.endswith("1\n")
    assert [event for event in streamed if event.kind != "display"] == events
    assert [event.kind for event in streamed if event.kind == "display"] == ["display"]
    assert [event.kind for event in events] == [
        "statement_started",
        "statement_finished",
        "statement_started",
        "print",
        "statement_finished",
    ]
    assert len(completed_statements) == 2
    assert completed_statements[0][0].data["direct_call"] is None
    assert completed_statements[1][0].data["direct_call"] == "print"


class _CanonicalClient:
    def call(self, messages, **kwargs):
        raise AssertionError("not called")


class _CanonicalAgent(REPLMixin):
    system = "system"

    def __init__(self):
        self._llm_client = _CanonicalClient()

    @property
    def llm_client(self):
        return self._llm_client

    def _build_system_prompt(self):
        return self.system


def test_repl_conversation_is_canonical_and_user_messages_are_append_only():
    agent = _CanonicalAgent()

    assert isinstance(agent.conversation, Convo)
    first = agent.usermsg("REPL output", _repl_output=True)
    second = agent.usermsg("human input", _user_content="human input")

    assert agent.conversation.stored_messages()[1:] == [first, second]
    assert first["content"] == [{"type": "text", "text": "REPL output"}]
    assert first["_render_segments"] == [
        {"type": "stdout", "content": "REPL output"}
    ]
    assert second["content"] == [{"type": "text", "text": "human input"}]
    assert second["_render_segments"] == [
        {"type": "input", "content": "human input"}
    ]


def test_assistant_code_preserves_block_order_and_ignores_reasoning():
    message = {
        "role": "assistant",
        "content": [
            {"type": "reasoning", "text": "private"},
            {"type": "commentary", "text": "first\nsecond"},
            {"type": "text", "text": "emit('done', release=True)"},
        ],
    }

    assert REPLMixin._assistant_code(message) == (
        "# first\n# second\nemit('done', release=True)"
    )


def test_normalize_recovers_python_calls_encoded_as_native_tool_names():
    edit_source = (
        'edit(file_path="code_agent/transports/cursor.py", '
        'old_string="before", new_string="after")'
    )
    bash_source = 'bash("pytest -q tests/test_cursor.py", timeout=60, bg=False)'
    message = {
        "role": "assistant",
        "content": [
            {"type": "reasoning", "text": "private"},
            {
                "type": "tool_call",
                "id": "call-17",
                "name": edit_source,
                "args": {},
            },
            {
                "type": "tool_call",
                "id": "call-18",
                "name": bash_source,
                "args": {},
            },
        ],
    }

    normalized = REPLMixin._normalize_malformed_native_tool_calls(message)

    assert normalized == {
        "role": "assistant",
        "content": [
            {"type": "reasoning", "text": "private"},
            {"type": "text", "text": edit_source},
            {"type": "text", "text": bash_source},
        ],
    }
    assert REPLMixin._assistant_code(normalized) == f"{edit_source}\n{bash_source}"
    assert message["content"][1]["type"] == "tool_call"
    assert message["content"][2]["type"] == "tool_call"


def test_run_loop_executes_and_commits_recovered_native_tool_name():
    source = "edit(file_path='a.py', old_string='before', new_string='after')"

    class Agent(REPLMixin):
        def __init__(self):
            self._conversation = Convo(_CanonicalClient(), "system")
            self.executed = []

        def _ensure_setup(self):
            pass

        def _get_tool_repl(self):
            return object()

        def _projected_messages(self):
            return []

        def _conversation_call_with_context_recovery(self, messages):
            return {
                "role": "assistant",
                "content": [{
                    "type": "tool_call",
                    "id": "call-17",
                    "name": source,
                    "args": {},
                }],
            }

        def _execute_with_tool_handling(self, repl, code):
            self.executed.append(code)
            self.complete = True
            self._final_result = "done"
            return "", False, [], code

        def build_output_for_llm(self, events):
            return ""

    agent = Agent()

    assert agent.run_loop(max_turns=1) == "done"
    assert agent.executed == [source]
    messages = agent.conversation.stored_messages()
    assert messages[-2]["role"] == "assistant"
    assert messages[-2]["content"] == [{"type": "text", "text": source}]
    assert messages[-1]["content"] == [{"type": "text", "text": "# [no output]"}]


def test_assistant_code_reports_unsupported_native_tool_call_as_syntax_error():
    with pytest.raises(
        SyntaxError,
        match=(
            r"unsupported native tool call.*"
            r"name='search'.*id='call-17'.*args=\{'query': 'coins'\}"
        ),
    ):
        REPLMixin._assistant_code({
            "role": "assistant",
            "content": [{
                "type": "tool_call",
                "id": "call-17",
                "name": "search",
                "args": {"query": "coins"},
            }],
        })


def test_run_loop_retries_unsupported_native_tool_call_as_syntax_error():
    malformed = {
        "role": "assistant",
        "content": [{
            "type": "tool_call",
            "id": "call-17",
            "name": "edit(...)</think:id><tool_call:id>bash(...)",
            "args": {},
        }],
    }
    corrected = {
        "role": "assistant",
        "content": [{"type": "text", "text": "emit('done', release=True)"}],
    }

    class Agent(REPLMixin):
        def __init__(self):
            self.llm_client = _CanonicalClient()
            self._conversation = Convo(self.llm_client, "system")
            self.responses = iter([malformed, corrected])
            self.call_messages = []
            self.retries = []
            self.phases = []

        def _ensure_setup(self):
            pass

        def _get_tool_repl(self):
            return object()

        def _projected_messages(self):
            return []

        def _conversation_call_with_context_recovery(self, messages):
            self.call_messages.append(messages)
            self.phases.append("model")
            return next(self.responses)

        def on_llm_call_complete(self):
            self.phases.append("model complete")

        def on_repl_execution_start(self):
            self.phases.append("execution start")

        def _execute_with_tool_handling(self, repl, code):
            self.phases.append("execute")
            self.complete = True
            self._final_result = "done"
            return "", False, [], code

        def on_retry(self, kind, attempt):
            self.retries.append((kind, attempt))

    agent = Agent()

    assert agent.run_loop(max_turns=1) == "done"
    assert agent.retries == [("syntax", 1)]
    assert agent.phases == [
        "model", "model complete",
        "model", "model complete", "execution start", "execute",
    ]
    assert agent.call_messages[0] == []
    assert agent.call_messages[1][0] == malformed
    assert "SyntaxError: Model returned an unsupported native tool call" in (
        agent.call_messages[1][1]["content"][0]["text"]
    )
    assert malformed not in agent.conversation.stored_messages()
    assert corrected in agent.conversation.stored_messages()




def test_dead_tool_repl_worker_restart_is_normal_repl_output():
    agent = REPLMixin()
    streamed = []
    agent.on_repl_event = streamed.append
    repl = ToolREPL(echo=False)
    repl.inject_builtins()
    old_transport = repl._transport
    try:
        old_transport.kill()
        old_transport.join(timeout=1)

        output, pure_syntax_error, events, _ = agent._execute_with_tool_handling(repl, "1")

        notice = (
            "REPL worker exited unexpectedly; started a new worker. "
            "In-memory Python variables were lost.\n"
        )
        assert repl._transport is not old_transport
        assert pure_syntax_error is False
        assert output == notice + ">>> 1\n1\n"
        assert events[0] == ReplEvent(kind="output", text=notice)
        assert [event for event in streamed if event.kind != "display"] == events
    finally:
        repl.close()

@pytest.mark.parametrize("before_model", [False, True])
def test_idle_thread_output_delivered_once(tmp_path, before_model):
    import time

    agent = _CanonicalAgent()
    agent.complete = False
    agent.usermsg("start")
    done = tmp_path / "done"
    with ToolREPL(echo=False) as repl:
        repl.inject_builtins()
        agent._execute_with_tool_handling(repl, f"""
import sys, threading
from pathlib import Path
saved = sys.stderr
def notify():
    print("new page")
    print("warning", file=saved)
    Path({str(done)!r}).touch()
threading.Timer(0.1, notify).start()
""")
        deadline = time.monotonic() + 5
        while not done.exists():
            assert time.monotonic() < deadline
            time.sleep(0.01)

        repl._inject_code("pass")
        pending = "[Asynchronous REPL output]\nnew page\nwarning\n"
        if before_model:
            messages = agent._messages_for_turn(repl)
            assert pending == messages[-1]["content"][0]["text"]
        output, _, events, _ = agent._execute_with_tool_handling(repl, "42")
        assert output == ("" if before_model else pending) + ">>> 42\n42\n"
        assert events_output_text(events) == output
        assert repl._drain_idle() == ""


def test_thread_output_during_statement_stays_in_statement():
    agent = REPLMixin()
    agent.complete = False
    with ToolREPL(echo=False) as repl:
        repl.inject_builtins()
        output, _, _, _ = agent._execute_with_tool_handling(repl, """
import threading
def run():
    worker = threading.Thread(target=print, args=("foreground",))
    worker.start()
    worker.join()
run()
""")
        assert output.endswith(">>> run()\nforeground\n")
        assert "[Asynchronous REPL output]" not in output
        assert repl._drain_idle() == ""


def test_worker_interrupt_is_reported_in_statement_event():
    import threading

    agent = REPLMixin()
    repl = ToolREPL(echo=False)
    repl.inject_builtins()
    timer = threading.Timer(0.1, repl._transport.interrupt)
    try:
        timer.start()
        output, pure_syntax_error, events, _ = agent._execute_with_tool_handling(
            repl,
            "while True:\n    pass",
        )
    finally:
        timer.cancel()
        repl.close()

    assert pure_syntax_error is False
    assert output.endswith("\nKeyboardInterrupt\n")
    assert events[-1] == ReplEvent(
        kind="statement_finished",
        data={"had_error": True, "interrupted": True},
    )


def test_statement_output_spills_over_limit(monkeypatch):
    monkeypatch.setattr("code_agent.repl_agent._MAX_REPL_OUTPUT_CHARS", 10)
    agent = REPLMixin()
    repl = ToolREPL(echo=False)
    repl.inject_builtins()
    try:
        agent._execute_with_tool_handling(
            repl,
            "import code_agent.repl_agent as _repl_agent\n"
            "_repl_agent._MAX_REPL_OUTPUT_CHARS = 10",
        )
        output, _, events, _ = agent._execute_with_tool_handling(repl, "print('x' * 11)")
        path = output.split("written to ", 1)[1].split(" (", 1)[0]
        assert output == f">>> print('x' * 11)\n[large output written to {path} (0.0MB)]\n"
        assert Path(path).read_text() == "x" * 11 + "\n"
        assert "x" * 11 not in output
        assert [event.kind for event in events] == [
            "statement_started",
            "output",
            "statement_finished",
        ]
    finally:
        repl.close()
        if "path" in locals():
            Path(path).unlink()


class _ReplyRecorder:
    def __init__(self):
        self.replies = []
        self.acks = []

    def send_reply(self, request_id, result=None, error=None):
        self.replies.append((request_id, result, error))

    def send_ack(self, request_id):
        self.acks.append(request_id)


def test_relay_tool_lifecycle_events_wrap_authoritative_return_value():
    agent = REPLMixin()
    events = []
    agent._active_repl_event_publisher = events.append
    agent.toolcall = lambda name, args: args["value"] + 1
    repl = _ReplyRecorder()

    agent._handle_tool_request(
        repl,
        {"tool": "demo", "request_id": None, "args": {"value": 2}},
    )

    assert events == [
        ReplEvent(
            kind="tool_called",
            data={"name": "demo", "args": {"value": 2}},
        ),
        ReplEvent(
            kind="tool_returned",
            data={"name": "demo", "result": 3},
        ),
    ]
    assert repl.replies == [(None, 3, None)]
    assert repl.acks == []


def test_relay_tool_failure_publishes_error_metadata():
    agent = REPLMixin()
    events = []
    agent._active_repl_event_publisher = events.append

    def fail(name, args):
        raise ValueError("bad tool")

    agent.toolcall = fail
    repl = _ReplyRecorder()

    agent._handle_tool_request(
        repl,
        {"tool": "demo", "request_id": None, "args": {}},
    )

    assert events == [
        ReplEvent(
            kind="tool_called",
            data={"name": "demo", "args": {}},
        ),
        ReplEvent(
            kind="tool_failed",
            data={"name": "demo", "error": "bad tool"},
        ),
    ]
    assert repl.replies == [(None, None, "bad tool")]
    assert repl.acks == []
