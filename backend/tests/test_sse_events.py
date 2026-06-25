"""
Tests for SSE encoding helpers in app/api/routes/stream_chat.py

Covers:
• _encode() produces valid `data: ...\\n\\n` lines
• ensure_ascii=False — Persian chars appear raw, not as \\uXXXX
• _ping() returns the correct SSE comment format
• parse_sse_response() helper (from conftest) correctly parses streams
"""

import json

import pytest

from app.api.routes.stream_chat import _encode, _ping
from app.schemas.chat import DoneEvent, ErrorEvent, TokenEvent, ToolCallEvent, ToolResultEvent


class TestEncodeHelper:
    """_encode(model) → 'data: {json}\\n\\n'"""

    def test_format_prefix(self):
        line = _encode(TokenEvent(content="test"))
        assert line.startswith("data: ")

    def test_format_suffix(self):
        line = _encode(TokenEvent(content="test"))
        assert line.endswith("\n\n")

    def test_single_newline_before_last(self):
        line = _encode(TokenEvent(content="x"))
        # Should be exactly "data: {...}\n\n" — two newlines at end
        assert line.count("\n") == 2

    def test_persian_token_unescaped(self):
        event = TokenEvent(content="سلام دنیا")
        line = _encode(event)
        assert "سلام دنیا" in line
        assert r"\u" not in line

    def test_json_parseable(self):
        event = TokenEvent(content="hello")
        line = _encode(event)
        payload = line.removeprefix("data: ").strip()
        parsed = json.loads(payload)
        assert parsed["type"] == "token"
        assert parsed["content"] == "hello"

    def test_tool_call_event(self):
        event = ToolCallEvent(tool="quiz_generator_tool", input={"topic": "Python"})
        line = _encode(event)
        parsed = json.loads(line.removeprefix("data: ").strip())
        assert parsed["type"] == "tool_call"
        assert parsed["tool"] == "quiz_generator_tool"

    def test_tool_result_event(self):
        event = ToolResultEvent(tool="learning_roadmap_tool", ok=True)
        line = _encode(event)
        parsed = json.loads(line.removeprefix("data: ").strip())
        assert parsed["ok"] is True

    def test_done_event(self):
        event = DoneEvent(thread_id="t123", model="openai/gpt-4o")
        line = _encode(event)
        parsed = json.loads(line.removeprefix("data: ").strip())
        assert parsed["type"] == "done"
        assert parsed["thread_id"] == "t123"

    def test_error_event_persian_message(self):
        event = ErrorEvent(message="خطای داخلی سرور: API timeout")
        line = _encode(event)
        assert "خطای داخلی سرور" in line
        assert r"\u" not in line
        parsed = json.loads(line.removeprefix("data: ").strip())
        assert parsed["type"] == "error"
        assert parsed["code"] == 500


class TestPingHelper:
    """_ping() → ': ping\\n\\n'"""

    def test_format(self):
        ping = _ping()
        assert ping == ": ping\n\n"

    def test_is_sse_comment(self):
        """SSE comments start with ':'"""
        ping = _ping()
        assert ping.startswith(":")

    def test_not_data_line(self):
        ping = _ping()
        assert not ping.startswith("data:")


class TestParseSSEHelper:
    """Test the conftest.parse_sse_response() utility itself."""

    def test_parses_token_events(self):
        from tests.conftest import parse_sse_response
        sse_body = (
            ": ping\n\n"
            'data: {"type": "token", "content": "سلام"}\n\n'
            'data: {"type": "token", "content": " دنیا"}\n\n'
            'data: {"type": "done", "thread_id": "t1", "model": ""}\n\n'
        )
        events = parse_sse_response(sse_body)
        assert len(events) == 3
        assert events[0]["type"] == "token"
        assert events[0]["content"] == "سلام"
        assert events[2]["type"] == "done"

    def test_skips_ping_lines(self):
        from tests.conftest import parse_sse_response
        sse_body = ": ping\n\n: ping\n\n"
        events = parse_sse_response(sse_body)
        assert events == []

    def test_skips_blank_lines(self):
        from tests.conftest import parse_sse_response
        sse_body = "\n\n\n\n"
        events = parse_sse_response(sse_body)
        assert events == []

    def test_persian_content_preserved(self):
        from tests.conftest import parse_sse_response
        persian = "برنامه‌نویسی پایتون"
        sse_body = f'data: {{"type": "token", "content": "{persian}"}}\n\n'
        events = parse_sse_response(sse_body)
        assert events[0]["content"] == persian
