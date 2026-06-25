"""
Primary streaming chat endpoint: POST /api/chat

Design
──────
Every invocation opens a Server-Sent Events (SSE) stream that stays alive until
the LangGraph graph reaches END.  Tokens, tool events, and lifecycle signals are
all delivered as UTF-8 JSON payloads in the SSE `data:` field.

SSE protocol (each line ends with \\n\\n)
──────────────────────────────────────────
  data: {"type":"token",       "content":"سلام"}
  data: {"type":"tool_call",   "tool":"quiz_generator_tool", "input":{...}}
  data: {"type":"tool_result", "tool":"quiz_generator_tool", "ok":true}
  data: {"type":"done",        "thread_id":"abc-123", "model":"openai/gpt-4o"}
  data: {"type":"error",       "message":"...", "code":500}
  : ping                                          ← keep-alive comment

UTF-8
─────
• `json.dumps(..., ensure_ascii=False)` keeps Persian characters unescaped.
• `Content-Type: text/event-stream; charset=utf-8` is set explicitly on the
  response so both browsers and the Next.js frontend render Farsi correctly.
• `X-Accel-Buffering: no` prevents nginx from buffering the stream.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from typing import AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import StreamingResponse

from app.agent.agent import get_tutor_graph
from app.core.llm import get_model_display_name
from app.schemas.chat import (
    DoneEvent,
    ErrorEvent,
    StreamChatRequest,
    TokenEvent,
    ToolCallEvent,
    ToolResultEvent,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])

# ── SSE headers required for Persian streaming ────────────────────────────────

_SSE_HEADERS: dict[str, str] = {
    # Explicit charset so browsers decode Persian bytes correctly
    "Content-Type": "text/event-stream; charset=utf-8",
    # Prevent nginx / CloudFront from buffering the stream
    "X-Accel-Buffering": "no",
    # Each event must be flushed immediately
    "Cache-Control": "no-cache, no-transform",
    # Keep the TCP connection open between events
    "Connection": "keep-alive",
    # Allow cross-origin EventSource from the Next.js dev server
    "Access-Control-Allow-Origin": os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",")[0].strip(),
}

# Keep-alive ping interval (seconds) — prevents proxy/load-balancer timeout
_PING_INTERVAL: float = 20.0


# ── Helpers ───────────────────────────────────────────────────────────────────

def _encode(event_model) -> str:
    """
    Serialise a Pydantic SSE event model to a `data: ...\\n\\n` SSE line.

    Uses ensure_ascii=False so Persian text is embedded directly rather than
    being escaped to \\uXXXX sequences, which would triple the payload size and
    require extra client-side decoding.
    """
    payload = json.dumps(event_model.model_dump(), ensure_ascii=False)
    return f"data: {payload}\n\n"


def _ping() -> str:
    """Return an SSE comment line (invisible to EventSource listeners)."""
    return ": ping\n\n"


async def _event_stream(
    request: Request,
    body: StreamChatRequest,
) -> AsyncIterator[str]:
    """
    Core async generator.

    Iterates over LangGraph `astream_events` v2 and maps each relevant event
    to a typed SSE payload:

    LangGraph event                         → SSE event type
    ──────────────────────────────────────────────────────────
    on_chat_model_stream (node=call_model)  → token
    on_tool_start                           → tool_call
    on_tool_end                             → tool_result
    (graph reaches END)                     → done
    (any exception)                         → error
    """
    graph = get_tutor_graph()
    config = {"configurable": {"thread_id": body.thread_id}}
    display_model = get_model_display_name()

    input_data = {
        "messages": [{"role": "user", "content": body.message}],
        "student_level": body.student_level,
        "favorite_tech": body.favorite_tech,
    }

    # ── Ping task: sends keep-alive comments every _PING_INTERVAL seconds ────
    ping_queue: asyncio.Queue[str] = asyncio.Queue()

    async def _pinger():
        while True:
            await asyncio.sleep(_PING_INTERVAL)
            await ping_queue.put(_ping())

    pinger_task = asyncio.create_task(_pinger())

    try:
        async for lg_event in graph.astream_events(input_data, config=config, version="v2"):
            # ── Drain any pending pings first ─────────────────────────────────
            while not ping_queue.empty():
                yield await ping_queue.get()

            # ── Abort if the client disconnected ──────────────────────────────
            if await request.is_disconnected():
                logger.info("Client disconnected mid-stream (thread=%s)", body.thread_id)
                break

            event_type: str = lg_event.get("event", "")
            node: str = lg_event.get("metadata", {}).get("langgraph_node", "")

            # ── Token from the main call_model node ───────────────────────────
            if event_type == "on_chat_model_stream" and node == "call_model":
                chunk = lg_event["data"].get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    yield _encode(TokenEvent(content=str(chunk.content)))

            # ── Tool invocation started ───────────────────────────────────────
            elif event_type == "on_tool_start":
                tool_name = lg_event.get("name", "unknown_tool")
                tool_input = lg_event.get("data", {}).get("input", {})
                # Sanitise: keep only serialisable primitives for the client
                safe_input = {
                    k: v for k, v in (tool_input or {}).items()
                    if isinstance(v, (str, int, float, bool, list))
                }
                yield _encode(ToolCallEvent(tool=tool_name, input=safe_input))
                logger.debug("Tool started: %s (thread=%s)", tool_name, body.thread_id)

            # ── Tool execution finished ───────────────────────────────────────
            elif event_type == "on_tool_end":
                tool_name = lg_event.get("name", "unknown_tool")
                ok = lg_event.get("data", {}).get("error") is None
                yield _encode(ToolResultEvent(tool=tool_name, ok=ok))

        # ── Stream finished cleanly ───────────────────────────────────────────
        yield _encode(DoneEvent(thread_id=body.thread_id, model=display_model))
        logger.info(
            "Stream completed (thread=%s, model=%s, level=%s)",
            body.thread_id, display_model, body.student_level,
        )

    except asyncio.CancelledError:
        # Client closed the connection — normal, not an error
        logger.info("Stream cancelled by client (thread=%s)", body.thread_id)

    except Exception as exc:
        logger.exception("Stream error (thread=%s): %s", body.thread_id, exc)
        err_text = str(exc).lower()
        if "insufficient_quota" in err_text or "exceeded your current quota" in err_text:
            user_message = (
                "اعتبار API تمام شده است. "
                "در dashboard ارائه‌دهنده (OpenAI یا Anthropic) billing را بررسی کنید، "
                "یا در backend/.env مدل را عوض کنید (TUTOR_MODEL_PROVIDER)."
            )
        elif "rate limit" in err_text or type(exc).__name__ == "RateLimitError":
            user_message = "محدودیت درخواست API — چند ثانیه صبر کنید و دوباره تلاش کنید."
        else:
            user_message = f"خطای داخلی: {type(exc).__name__} — {exc}"
        yield _encode(ErrorEvent(message=user_message, code=500))

    finally:
        pinger_task.cancel()


# ── Route ─────────────────────────────────────────────────────────────────────

@router.post(
    "/chat",
    summary="Streaming chat with the Farsi programming tutor",
    description=(
        "Sends a user message to the LangGraph agent and streams the response "
        "as Server-Sent Events.  Each `data:` line is a UTF-8 JSON object with "
        "a `type` field (`token` | `tool_call` | `tool_result` | `done` | `error`). "
        "Tokens arrive incrementally as the LLM generates them."
    ),
    response_description="Server-Sent Event stream (text/event-stream; charset=utf-8)",
)
async def chat_stream(request: Request, body: StreamChatRequest) -> StreamingResponse:
    """
    POST /api/chat — primary streaming endpoint.

    Body fields
    ───────────
    message       : str   — user's question in Farsi or English (required)
    student_level : str   — "beginner" | "intermediate" | "advanced"
    thread_id     : str   — session ID; reuse across turns to maintain memory
    favorite_tech : list  — optional tech preferences (e.g. ["React", "FastAPI"])

    Stream events (each line: `data: <json>\\n\\n`)
    ───────────────────────────────────────────────
    {"type":"token",       "content":"سلام"}
    {"type":"tool_call",   "tool":"quiz_generator_tool", "input":{}}
    {"type":"tool_result", "tool":"quiz_generator_tool", "ok":true}
    {"type":"done",        "thread_id":"...", "model":"openai/gpt-4o"}
    {"type":"error",       "message":"...", "code":500}

    Persian text
    ────────────
    All JSON payloads use `ensure_ascii=False`.
    Response header: `Content-Type: text/event-stream; charset=utf-8`
    """
    return StreamingResponse(
        content=_event_stream(request, body),
        headers=_SSE_HEADERS,
        # media_type is overridden by the explicit Content-Type header above,
        # but we set it here too so FastAPI's OpenAPI schema is correct.
        media_type="text/event-stream",
    )
