"""
Tests for app/schemas/chat.py

Covers:
• StreamChatRequest — field validation (required, min/max length, literals)
• ChatResponse / HealthResponse — response model instantiation
• SSE event models — serialisation + ensure_ascii=False for Persian text
• DoneEvent / ErrorEvent — default values
"""

import json

import pytest
from pydantic import ValidationError

from app.schemas.chat import (
    ChatResponse,
    DoneEvent,
    ErrorEvent,
    HealthResponse,
    StreamChatRequest,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)


# ── StreamChatRequest ─────────────────────────────────────────────────────────

class TestStreamChatRequest:
    def test_valid_minimal(self):
        req = StreamChatRequest(message="سلام", thread_id="t1")
        assert req.message == "سلام"
        assert req.thread_id == "t1"
        assert req.student_level == "beginner"
        assert req.favorite_tech == []

    def test_valid_full(self):
        req = StreamChatRequest(
            message="React Hooks را توضیح بده",
            student_level="intermediate",
            thread_id="session-42",
            favorite_tech=["React", "TypeScript"],
        )
        assert req.student_level == "intermediate"
        assert "React" in req.favorite_tech

    def test_all_student_levels(self):
        for level in ("beginner", "intermediate", "advanced"):
            req = StreamChatRequest(message="x", thread_id="t", student_level=level)
            assert req.student_level == level

    def test_invalid_student_level(self):
        with pytest.raises(ValidationError) as exc_info:
            StreamChatRequest(message="x", thread_id="t", student_level="expert")
        assert "student_level" in str(exc_info.value)

    def test_message_empty_fails(self):
        with pytest.raises(ValidationError):
            StreamChatRequest(message="", thread_id="t")

    def test_message_too_long_fails(self):
        with pytest.raises(ValidationError):
            StreamChatRequest(message="a" * 4001, thread_id="t")

    def test_thread_id_empty_fails(self):
        with pytest.raises(ValidationError):
            StreamChatRequest(message="hello", thread_id="")

    def test_thread_id_too_long_fails(self):
        with pytest.raises(ValidationError):
            StreamChatRequest(message="hello", thread_id="x" * 129)

    def test_missing_message_raises(self):
        with pytest.raises(ValidationError):
            StreamChatRequest(thread_id="t")

    def test_missing_thread_id_raises(self):
        with pytest.raises(ValidationError):
            StreamChatRequest(message="hello")

    def test_farsi_message_accepted(self):
        farsi = "تابع lambda در پایتون چگونه کار می‌کند؟"
        req = StreamChatRequest(message=farsi, thread_id="fa-thread")
        assert req.message == farsi


# ── SSE event serialisation ───────────────────────────────────────────────────

class TestSSEEventSerialization:
    """All SSE events must serialise Persian text without \\uXXXX escaping."""

    def _dumps(self, model) -> str:
        return json.dumps(model.model_dump(), ensure_ascii=False)

    def test_token_event_persian(self):
        event = TokenEvent(content="سلام دنیا")
        raw = self._dumps(event)
        assert "سلام دنیا" in raw
        assert r"\u" not in raw
        assert '"type": "token"' in raw

    def test_token_event_type_literal(self):
        assert TokenEvent(content="x").type == "token"

    def test_tool_call_event(self):
        event = ToolCallEvent(tool="quiz_generator_tool", input={"topic": "Python"})
        raw = self._dumps(event)
        assert "quiz_generator_tool" in raw
        assert event.type == "tool_call"

    def test_tool_call_default_input(self):
        event = ToolCallEvent(tool="web_search_farsi_tool")
        assert event.input == {}

    def test_tool_result_event_ok(self):
        event = ToolResultEvent(tool="learning_roadmap_tool", ok=True)
        assert event.ok is True
        assert event.type == "tool_result"

    def test_tool_result_event_error(self):
        event = ToolResultEvent(tool="github_review_tool", ok=False)
        assert event.ok is False

    def test_done_event_defaults(self):
        event = DoneEvent(thread_id="t123")
        assert event.type == "done"
        assert event.thread_id == "t123"
        assert event.model == ""

    def test_done_event_with_model(self):
        event = DoneEvent(thread_id="t1", model="openai/gpt-4o")
        raw = self._dumps(event)
        assert "gpt-4o" in raw

    def test_error_event_persian(self):
        event = ErrorEvent(message="خطای داخلی سرور", code=500)
        raw = self._dumps(event)
        assert "خطای داخلی سرور" in raw
        assert r"\u" not in raw
        assert event.type == "error"

    def test_error_event_default_code(self):
        assert ErrorEvent(message="oops").code == 500


# ── Response models ───────────────────────────────────────────────────────────

class TestResponseModels:
    def test_chat_response(self):
        resp = ChatResponse(
            thread_id="t1",
            reply="پاسخ من",
            student_level="advanced",
            model="openai/gpt-4o",
        )
        assert resp.thread_id == "t1"
        assert resp.reply == "پاسخ من"

    def test_health_response_defaults(self):
        h = HealthResponse(version="0.1.0")
        assert h.status == "ok"
        assert h.service == "tutor-backend"
        assert h.tools_loaded == 0
        assert h.version == "0.1.0"

    def test_health_response_full(self):
        h = HealthResponse(
            version="0.2.0",
            model="anthropic/claude-3-5-sonnet-20241022",
            tools_loaded=7,
        )
        assert h.tools_loaded == 7
        assert "claude" in h.model
