"""messages_read read order + cursor pagination contract.

Spec: DC-MVP-SPEC.md "newest-first by default, cursor pagination for older messages,
stable ordering, no duplicates". Legacy oldest-first page stays reachable via order="asc".

Self-contained fixtures: ``test_bridge.py``'s fixtures are module-local, so this file
builds its own temp state.db and drives the handler registered as the MCP tool.
"""

from __future__ import annotations

import json
import sqlite3

import pytest

SESSION_KEY = "agent:main:telegram:dm:123456"
SESSION_ID = "20260329_120000_abc123"

# 10 user/assistant rows -> ids 1..10, contents m01..m10 (m10 is the newest).
ROWS = [("user" if i % 2 else "assistant", f"m{i:02d}") for i in range(1, 11)]


def _write_state_db(db_path, rows):
    conn = sqlite3.connect(str(db_path))
    conn.execute("""
        CREATE TABLE messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT,
            tool_call_id TEXT,
            tool_calls TEXT,
            tool_name TEXT,
            timestamp TEXT,
            token_count INTEGER DEFAULT 0
        )
    """)
    for n, (role, content) in enumerate(rows):
        conn.execute(
            "INSERT INTO messages (session_id, role, content, timestamp) VALUES (?, ?, ?, ?)",
            (SESSION_ID, role, content, f"2026-03-29T12:00:{n:02d}"),
        )
    conn.commit()
    conn.close()


class _SessionDB:
    """Minimal SessionDB stand-in: messages in insertion (id) order, like hermes_state."""

    def __init__(self, db_path):
        self._db_path = db_path

    def get_messages(self, session_id):
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        rows = [dict(r) for r in conn.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,))]
        conn.close()
        return rows


@pytest.fixture
def read_factory(tmp_path, monkeypatch):
    from mcp_serve_plugin import bridge as mcp_serve

    sessions = tmp_path / "sessions"
    sessions.mkdir()
    (sessions / "sessions.json").write_text(json.dumps({
        SESSION_KEY: {
            "session_key": SESSION_KEY, "session_id": SESSION_ID,
            "platform": "telegram", "chat_type": "dm", "display_name": "Alice",
            "created_at": "2026-03-29T12:00:00", "updated_at": "2026-03-29T14:30:00",
            "origin": {"platform": "telegram", "chat_id": "123456", "chat_type": "dm"},
        }
    }))
    monkeypatch.setattr(mcp_serve, "_get_sessions_dir", lambda: sessions)

    counter = iter(range(100))
    state = {}

    def build(rows):
        db_path = tmp_path / f"state{next(counter)}.db"
        _write_state_db(db_path, rows)
        state["db"] = _SessionDB(db_path)
        monkeypatch.setattr(mcp_serve, "_get_session_db", lambda: state["db"])
        handler = mcp_serve._ToolHandlers(mcp_serve.EventBridge())

        def call(**kwargs):
            return json.loads(handler.messages_read(session_key=SESSION_KEY, **kwargs))

        return call

    return build


def _ids(payload):
    return [m["id"] for m in payload["messages"]]


# 1. Default page is the newest messages, newest first.
def test_default_returns_newest_page(read_factory):
    result = read_factory(ROWS)(limit=3)
    assert _ids(result) == ["10", "9", "8"]
    assert result["messages"][0]["content"] == "m10"
    assert result["total_in_session"] == 10


# 2. order="asc" keeps the legacy chronological page reachable.
def test_order_asc_is_chronological(read_factory):
    result = read_factory(ROWS)(limit=3, order="asc")
    assert _ids(result) == ["8", "9", "10"]
    assert [m["content"] for m in result["messages"]] == ["m08", "m09", "m10"]


# 3. before_id pages strictly older: no duplicate, no skip across the boundary.
def test_before_id_pages_strictly_older_without_duplicate_or_skip(read_factory):
    call = read_factory(ROWS)
    first = call(limit=3)
    seen = _ids(first)
    anchor = seen[-1]  # oldest id of the page
    while anchor is not None:
        page = call(limit=3, before_id=anchor)
        seen.extend(_ids(page))
        assert len(seen) == len(set(seen)), "duplicate across page boundary"
        anchor = page.get("next_cursor") and _ids(page)[-1]
    assert seen == [str(i) for i in range(10, 0, -1)]  # every message exactly once, newest first


# 4. cursor round trip reproduces the before_id page exactly.
def test_cursor_round_trip_matches_before_id(read_factory):
    call = read_factory(ROWS)
    first = call(limit=3)
    cursor = first["next_cursor"]
    assert isinstance(cursor, str) and cursor
    via_cursor = call(limit=4, cursor=cursor)
    via_alias = call(limit=4, before_id="8")
    assert _ids(via_cursor) == _ids(via_alias) == ["7", "6", "5", "4"]


# 5. cursor together with an alias is rejected, never silently resolved.
def test_cursor_with_alias_is_an_explicit_error(read_factory):
    call = read_factory(ROWS)
    cursor = call(limit=2)["next_cursor"]
    for kwargs in ({"before_id": "9"}, {"after_id": "1"}):
        result = call(limit=2, cursor=cursor, **kwargs)
        assert "error" in result, kwargs
        assert "cursor" in result["error"].lower()
        assert list(kwargs)[0].split("_")[0] in result["error"].lower()


# 6a. Empty conversation.
def test_empty_conversation(read_factory):
    result = read_factory([])(limit=5, order="desc")
    assert result["count"] == 0
    assert result["messages"] == []
    assert result["total_in_session"] == 0
    assert result.get("next_cursor") is None


# 6b. Single message: no older page exists.
def test_single_message(read_factory):
    result = read_factory([("user", "only")])(limit=50, order="desc")
    assert _ids(result) == ["1"]
    assert result.get("next_cursor") is None


# 6c. limit larger than the row count returns everything, newest first.
def test_limit_larger_than_row_count(read_factory):
    result = read_factory(ROWS)(limit=50, order="desc")
    assert _ids(result) == [str(i) for i in range(10, 0, -1)]
    assert result["count"] == 10
    assert result.get("next_cursor") is None


# 6d. after_id alias: strictly newer than the given id.
def test_after_id_returns_strictly_newer(read_factory):
    result = read_factory(ROWS)(limit=50, after_id="7")
    assert _ids(result) == ["10", "9", "8"]


# 7. Stability: two identical calls return identical ids in identical order.
def test_identical_calls_are_stable(read_factory):
    call = read_factory(ROWS)
    assert _ids(call(limit=4, order="desc")) == _ids(call(limit=4, order="desc"))
