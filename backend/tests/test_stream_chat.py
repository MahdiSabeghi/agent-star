"""
Tests for POST /api/chat (stream_chat.py) and supporting endpoints.

All streaming tests use the `stream_client` fixture from conftest.py which
patches `get_tutor_graph` with _FakeGraph *and keeps the patch active*
for the full duration of each test via `yield`.

Covers:
• POST /api/chat — 200 with SSE stream, token events, done event
• POST /api/chat — tool_call + tool_result events
• POST /api/chat — 422 on missing/invalid fields (Farsi error message)
• POST /api/chat — Content-Type includes charset=utf-8
• POST /api/chat — X-Accel-Buffering: no header
• GET  /api/v1/health — 200 with correct payload
• GET  / — root endpoint
"""

import asyncio
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import _FakeGraph, parse_sse_response

VALID_BODY = {
    "message": "تابع در پایتون چیست؟",
    "student_level": "beginner",
    "thread_id": "test-thread-001",
}


# ── Health endpoint (session-scoped client) ───────────────────────────────────

class TestHealthEndpoint:
    def test_status_ok(self, client):
        assert client.get("/api/v1/health").status_code == 200

    def test_payload_structure(self, client):
        body = client.get("/api/v1/health").json()
        assert body["status"] == "ok"
        assert body["service"] == "tutor-backend"
        assert "version" in body
        assert isinstance(body["tools_loaded"], int)
        assert body["tools_loaded"] == 7

    def test_model_field_present(self, client):
        body = client.get("/api/v1/health").json()
        assert body.get("model"), "model field must be non-empty"
        assert "/" in body["model"], "model should be 'provider/model-name'"

    def test_root_endpoint(self, client):
        body = client.get("/").json()
        assert body["primary_endpoint"] == "POST /api/chat"


# ── Streaming endpoint: happy path ───────────────────────────────────────────

class TestStreamChatHappyPath:
    """
    All tests here use the `stream_client` fixture, which patches
    `get_tutor_graph` with `_FakeGraph` for the duration of each test.
    """

    def test_status_200(self, stream_client):
        resp = stream_client.post("/api/chat", json=VALID_BODY)
        assert resp.status_code == 200

    def test_content_type_sse(self, stream_client):
        ct = stream_client.post("/api/chat", json=VALID_BODY).headers.get("content-type", "")
        assert "text/event-stream" in ct

    def test_charset_utf8_in_content_type(self, stream_client):
        """Critical for Farsi: Content-Type must include charset=utf-8."""
        ct = stream_client.post("/api/chat", json=VALID_BODY).headers.get("content-type", "")
        assert "utf-8" in ct.lower()

    def test_x_accel_buffering_no(self, stream_client):
        """Nginx must not buffer the SSE stream."""
        val = stream_client.post("/api/chat", json=VALID_BODY).headers.get("x-accel-buffering", "")
        assert val.lower() == "no"

    def test_stream_contains_token_events(self, stream_client):
        resp = stream_client.post("/api/chat", json=VALID_BODY)
        events = parse_sse_response(resp.text)
        token_events = [e for e in events if e["type"] == "token"]
        assert len(token_events) >= 1

    def test_stream_ends_with_done_event(self, stream_client):
        resp = stream_client.post("/api/chat", json=VALID_BODY)
        events = parse_sse_response(resp.text)
        assert events[-1]["type"] == "done"

    def test_done_event_contains_thread_id(self, stream_client):
        resp = stream_client.post("/api/chat", json=VALID_BODY)
        events = parse_sse_response(resp.text)
        done = next(e for e in events if e["type"] == "done")
        assert done["thread_id"] == VALID_BODY["thread_id"]

    def test_token_content_is_farsi(self, stream_client):
        resp = stream_client.post("/api/chat", json=VALID_BODY)
        events = parse_sse_response(resp.text)
        all_tokens = "".join(e["content"] for e in events if e["type"] == "token")
        has_farsi = any("\u0600" <= ch <= "\u06ff" for ch in all_tokens)
        assert has_farsi

    def test_persian_not_unicode_escaped(self, stream_client):
        """Farsi chars must appear raw, not as \\u06xx escapes in the wire format."""
        resp = stream_client.post("/api/chat", json=VALID_BODY)
        assert r"\u06" not in resp.text

    def test_all_levels_accepted(self, stream_client):
        for level in ("beginner", "intermediate", "advanced"):
            body = {**VALID_BODY, "student_level": level, "thread_id": f"t-{level}"}
            resp = stream_client.post("/api/chat", json=body)
            assert resp.status_code == 200


# ── Streaming endpoint: tool events ──────────────────────────────────────────

class TestStreamChatToolEvents:
    @pytest.fixture
    def tool_stream_client(self):
        """A stream client whose graph emits tool_call + token + tool_result events."""

        class _ToolGraph(_FakeGraph):
            async def astream_events(self, input_data, config=None, version="v2"):
                yield {
                    "event": "on_tool_start",
                    "name": "quiz_generator_tool",
                    "data": {"input": {"topic": "Python", "student_level": "beginner"}},
                    "metadata": {},
                }
                await asyncio.sleep(0)
                chunk = MagicMock()
                chunk.content = "آزمون آماده است."
                yield {
                    "event": "on_chat_model_stream",
                    "metadata": {"langgraph_node": "call_model"},
                    "data": {"chunk": chunk},
                }
                yield {
                    "event": "on_tool_end",
                    "name": "quiz_generator_tool",
                    "data": {"error": None},
                    "metadata": {},
                }

        from app.main import app
        with patch("app.api.routes.stream_chat.get_tutor_graph", return_value=_ToolGraph()):
            from fastapi.testclient import TestClient
            with TestClient(app, raise_server_exceptions=False) as c:
                yield c

    def test_tool_call_event_emitted(self, tool_stream_client):
        resp = tool_stream_client.post("/api/chat", json=VALID_BODY)
        events = parse_sse_response(resp.text)
        event_types = [e["type"] for e in events]
        assert "tool_call" in event_types

    def test_tool_result_event_emitted(self, tool_stream_client):
        resp = tool_stream_client.post("/api/chat", json=VALID_BODY)
        events = parse_sse_response(resp.text)
        event_types = [e["type"] for e in events]
        assert "tool_result" in event_types

    def test_tool_call_has_correct_name(self, tool_stream_client):
        resp = tool_stream_client.post("/api/chat", json=VALID_BODY)
        events = parse_sse_response(resp.text)
        tc = next((e for e in events if e["type"] == "tool_call"), None)
        assert tc is not None
        assert tc["tool"] == "quiz_generator_tool"

    def test_token_after_tool_call(self, tool_stream_client):
        resp = tool_stream_client.post("/api/chat", json=VALID_BODY)
        events = parse_sse_response(resp.text)
        token_events = [e for e in events if e["type"] == "token"]
        assert len(token_events) >= 1


# ── Streaming endpoint: validation ───────────────────────────────────────────

class TestStreamChatValidation:
    def test_missing_message_returns_422(self, stream_client):
        assert stream_client.post("/api/chat", json={"thread_id": "t1"}).status_code == 422

    def test_missing_thread_id_returns_422(self, stream_client):
        assert stream_client.post("/api/chat", json={"message": "hello"}).status_code == 422

    def test_422_error_contains_farsi(self, stream_client):
        body = stream_client.post("/api/chat", json={}).json()
        has_farsi = any("\u0600" <= ch <= "\u06ff" for ch in body.get("error", ""))
        assert has_farsi

    def test_invalid_level_returns_422(self, stream_client):
        assert stream_client.post("/api/chat", json={**VALID_BODY, "student_level": "guru"}).status_code == 422

    def test_empty_message_returns_422(self, stream_client):
        assert stream_client.post("/api/chat", json={**VALID_BODY, "message": ""}).status_code == 422

    def test_message_too_long_returns_422(self, stream_client):
        assert stream_client.post("/api/chat", json={**VALID_BODY, "message": "x" * 4001}).status_code == 422


# ── Extra optional fields ─────────────────────────────────────────────────────

class TestStreamChatExtraFields:
    def test_favorite_tech_accepted(self, stream_client):
        resp = stream_client.post("/api/chat", json={**VALID_BODY, "favorite_tech": ["Python"]})
        assert resp.status_code == 200

    def test_empty_favorite_tech_accepted(self, stream_client):
        resp = stream_client.post("/api/chat", json={**VALID_BODY, "favorite_tech": []})
        assert resp.status_code == 200
