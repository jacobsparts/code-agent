import sqlite3
from contextlib import closing

import pytest

from code_agent.history import History
from code_agent.session_store import SessionStore


@pytest.fixture
def conversation(tmp_path):
    path = tmp_path / "history ?#.db"
    store = SessionStore(str(path))
    session = store.create_session("/repo")

    def event(seq, kind, **payload):
        store.append_event(session, seq, kind, payload)

    def message(seq, role, text, **fields):
        event(seq, "message_added", message={
            "role": role, "content": [{"type": "text", "text": text}], **fields,
        })

    return path, store, session, event, message


def test_exchanges_steps_and_full_content(conversation):
    path, store, session, event, message = conversation
    message(1, "user", "orphan", _render_segments=[{"type": "stdout"}])
    message(2, "user", "wrapped input", _user_content="human input")
    message(3, "assistant", "print('hello')", _observations=["checked"],
            _observation_transition=True)
    event(4, "display", text="noise")
    message(5, "user", "shortened", _stdout="full output" * 10000,
            _render_segments=[{"type": "stdout"}])
    message(6, "tool", "second output")
    message(7, "assistant", "raise ValueError('oops')")
    message(8, "user", "ValueError: oops", _render_segments=[{"type": "stdout"}])
    message(9, "assistant", "emit('done', release=True)", _final_result="done")
    message(10, "user", "next", _render_segments=[{"type": "input"}])
    message(11, "assistant", "unfinished()")
    h = History(path, session, 11)
    assert [ex.id for ex in h.exchanges] == [2, 10]
    ex = h.exchange(2)
    assert ex.user.text == "human input"
    assert [s.id for s in ex.steps] == [3, 7, 9]
    s = ex.step(3)
    assert s.code == "print('hello')"
    assert s.observations == ["checked"]
    assert [m.id for m in s.outputs] == [5, 6]
    assert s.outputs[0].text == "full output" * 10000
    assert s.output_chars == len("full output" * 10000) + len("second output")
    assert s.status == "recorded"
    assert ex.step(9).released
    assert ex.step(9).status == "released"
    assert h.exchange(10).steps[0].status == "incomplete"
    assert [m.id for m in h.unassociated] == [1]
    assert h.events[3].payload == {"text": "noise"}
    raw = h.message(5).raw
    raw["content"].clear()
    assert h.message(5).blocks == [{"type": "text", "text": "shortened"}]
    with pytest.raises(KeyError):
        ex.step(999)
    with pytest.raises(KeyError):
        h.exchange(999)


def test_metadata_enumeration_does_not_load_payloads(conversation, monkeypatch):
    path, store, session, event, message = conversation
    message(1, "user", "question", _user_content="question")
    message(2, "assistant", "print('ok')")
    message(3, "user", "SECRET" * 10000, _render_segments=[{"type": "stdout"}])

    def forbidden(*args):
        raise AssertionError("payload loaded")

    monkeypatch.setattr(History, "_payload", forbidden)
    h = History(path, session)
    assert len(h.exchanges) == 1
    assert len(h.exchange(1).steps) == 1
    assert "SECRET" not in repr(h.exchanges)
    assert "SECRET" not in repr(h.exchange(1).steps)
    assert "print('ok')" in h.exchange(1).steps[0].summary
    assert "SECRET" not in repr(h.messages)
    assert "SECRET" not in repr(h.events)


def test_active_lineage_rollups_rewind_exec_and_snapshot(conversation):
    path, store, session, event, message = conversation
    message(1, "user", "first", _user_content="first")
    message(2, "assistant", "original code")
    message(3, "user", "original output", _render_segments=[{"type": "stdout"}])
    event(4, "preview_created", preview_key="abc", summary="summary")
    event(5, "preview_placed", preview_event_seq=4, source_start_seq=1, source_end_seq=3)
    message(6, "user", "abandoned", _user_content="abandoned")
    event(7, "rewind", target_seq=5)
    message(8, "assistant", "new code")
    h = History(path, session)
    assert h.high_water_mark == 8
    assert [m.id for m in h.messages] == [1, 2, 3, 8]
    assert [s.code for s in h.exchange(1).steps] == ["original code", "new code"]
    assert h.message(6).text == "abandoned"
    assert len(h.events) == 8
    assert len(History(path, session, 6).exchanges) == 2
    event(9, "exec")
    message(10, "user", "fresh", _user_content="fresh")
    assert [ex.id for ex in History(path, session).exchanges] == [10]
    assert [m.id for m in h.messages] == [1, 2, 3, 8]
    with pytest.raises(KeyError):
        h.message(10)
    event(11, "rewind", target_seq=8)
    assert [m.id for m in History(path, session).messages] == [1, 2, 3, 8]
    event(12, "rewind", target_seq=11)
    assert [m.id for m in History(path, session).messages] == [1, 2, 3, 8]


def test_readonly_missing_scope_and_validation(conversation, tmp_path):
    path, store, session, event, message = conversation
    other = store.create_session("/other")
    store.save_preview_blob(session, "visible", "full blob")
    store.save_preview_blob(other, "private", "private blob")
    h = History(path, session, 0)
    assert h.preview("session://preview/visible") == "full blob"
    with pytest.raises(FileNotFoundError):
        h.preview("session://preview/private")
    with closing(h._connect()) as conn:
        with pytest.raises(sqlite3.OperationalError, match="readonly"):
            conn.execute("DELETE FROM session_events")
    with pytest.raises(KeyError):
        History(path, "missing")
    for mark in (-1, True, 1.5):
        with pytest.raises(ValueError):
            History(path, session, mark)
    missing = tmp_path / "missing.db"
    with pytest.raises(sqlite3.OperationalError):
        History(missing, session)
    assert not missing.exists()


def test_synthetic_boundaries_and_legacy_messages(conversation):
    path, store, session, event, message = conversation
    message(1, "user", "plain human input")
    message(2, "assistant", "print(1)")
    message(3, "user", ">>> print(1)\n1")
    message(4, "assistant", "emit(None, release=True)", _synthetic=True,
            _virtual_interaction_boundary=True)
    message(5, "user", "unmatched", _render_segments=[{"type": "stdout"}])
    message(6, "user", "synthetic notice", _synthetic=True)
    message(7, "assistant", "print(2)")
    h = History(path, session)
    assert [ex.id for ex in h.exchanges] == [1]
    ex = h.exchange(1)
    assert [s.id for s in ex.steps] == [2, 7]
    assert [m.id for m in ex.steps[0].outputs] == [3]
    assert [m.id for m in ex.unassociated] == [4, 5, 6]


def test_original_blocks_and_snapshot_inside_step(conversation):
    path, store, session, event, message = conversation
    message(1, "user", "q", _user_content="q")
    blocks = [{"type": "reasoning", "text": "stored reasoning"},
              {"type": "text", "text": "print('result')"},
              {"type": "attachment", "data": "original media"}]
    event(2, "message_added", message={"role": "assistant", "content": blocks,
                                      "_attachment_refs": {"file": "session://preview/a"}})
    message(3, "user", "result", _render_segments=[{"type": "stdout"}])
    h = History(path, session, 2)
    s = h.exchange(1).steps[0]
    assert s.status == "incomplete"
    assert s.assistant.blocks == blocks
    assert s.code == "print('result')"
    assert "print('result')" in s.summary
    assert s.assistant.raw["_attachment_refs"] == {"file": "session://preview/a"}
    assert len(History(path, session, 3).exchange(1).steps[0].outputs) == 1
