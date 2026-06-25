"""
Pydantic request / response models for all chat endpoints.

SSE event protocol (`/api/chat`)
─────────────────────────────────
Every streamed line is a UTF-8 JSON payload in the SSE `data:` field:

  data: {"type": "token",       "content": "سلام"}
  data: {"type": "tool_call",   "tool": "quiz_generator_tool"}
  data: {"type": "tool_result", "tool": "quiz_generator_tool", "ok": true}
  data: {"type": "done",        "thread_id": "abc-123"}
  data: {"type": "error",       "message": "خطایی رخ داد", "code": 500}

  : ping                              ← SSE comment, keep-alive (no event)
"""

from typing import Any, Literal

from pydantic import BaseModel, Field


# ── Request models ────────────────────────────────────────────────────────────

class StreamChatRequest(BaseModel):
    """
    Body for `POST /api/chat` (primary streaming endpoint).

    Required fields match the task specification exactly:
      message, student_level, thread_id
    """
    message: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="User's message in Farsi or English.",
        examples=["تابع در پایتون چیست؟", "Explain React hooks"],
    )
    student_level: Literal["beginner", "intermediate", "advanced"] = Field(
        "beginner",
        description=(
            "Registered learner tier. Controls system-prompt depth, "
            "vocabulary, and tool invocation style."
        ),
    )
    thread_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description=(
            "Unique conversation session ID. Use the same value across "
            "requests to resume an existing thread (InMemorySaver)."
        ),
        examples=["user-42-session-001"],
    )
    favorite_tech: list[str] = Field(
        default_factory=list,
        description="Optional: technologies the student prefers (personalises roadmap/code).",
        examples=[["Python", "React", "FastAPI"]],
    )


class ChatRequest(StreamChatRequest):
    """Alias kept for the legacy synchronous endpoint `POST /api/v1/chat`."""


# ── Synchronous response model ────────────────────────────────────────────────

class ChatResponse(BaseModel):
    """Response body for the synchronous `POST /api/v1/chat` endpoint."""
    thread_id: str
    reply: str
    student_level: Literal["beginner", "intermediate", "advanced"]
    model: str = Field(default="", description="Model that produced the reply.")


# ── SSE event models ──────────────────────────────────────────────────────────

class TokenEvent(BaseModel):
    type: Literal["token"] = "token"
    content: str


class ToolCallEvent(BaseModel):
    type: Literal["tool_call"] = "tool_call"
    tool: str
    input: dict[str, Any] = Field(default_factory=dict)


class ToolResultEvent(BaseModel):
    type: Literal["tool_result"] = "tool_result"
    tool: str
    ok: bool = True


class DoneEvent(BaseModel):
    type: Literal["done"] = "done"
    thread_id: str
    model: str = ""


class ErrorEvent(BaseModel):
    type: Literal["error"] = "error"
    message: str
    code: int = 500


# ── Health response ───────────────────────────────────────────────────────────

class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"] = "ok"
    service: str = "tutor-backend"
    version: str
    model: str = ""
    tools_loaded: int = 0
