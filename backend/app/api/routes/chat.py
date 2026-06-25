"""
Legacy versioned chat routes — kept for backward compatibility.

  POST /api/v1/chat         → synchronous, returns full reply at once
  POST /api/v1/chat/stream  → SSE stream (alias of /api/chat under v1 prefix)

New integrations should use `POST /api/chat` (stream_chat.py) instead.
"""

from fastapi import APIRouter
from fastapi.responses import StreamingResponse

from app.agent.agent import invoke_tutor, stream_tutor
from app.core.llm import get_model_display_name
from app.schemas.chat import ChatRequest, ChatResponse

router = APIRouter(prefix="/chat", tags=["chat-v1"])

_MODEL_DISPLAY = get_model_display_name()


@router.post("", response_model=ChatResponse, summary="Synchronous chat (v1)")
def chat(request: ChatRequest) -> ChatResponse:
    """
    Blocking endpoint — waits for the full response before returning.
    Suitable for testing; prefer `/api/chat` (streaming) for production UI.
    """
    reply = invoke_tutor(
        message=request.message,
        thread_id=request.thread_id,
        student_level=request.student_level,
        favorite_tech=request.favorite_tech,
    )
    return ChatResponse(
        thread_id=request.thread_id,
        reply=reply,
        student_level=request.student_level,
        model=_MODEL_DISPLAY,
    )


@router.post("/stream", summary="SSE stream (v1 alias)")
async def chat_stream(request: ChatRequest) -> StreamingResponse:
    """
    SSE stream alias under the /api/v1 prefix.
    Identical behaviour to `POST /api/chat`; provided for API versioning.
    """
    import json
    from app.schemas.chat import DoneEvent, ErrorEvent, TokenEvent, ToolCallEvent, ToolResultEvent

    async def generate():
        try:
            async for token in stream_tutor(
                message=request.message,
                thread_id=request.thread_id,
                student_level=request.student_level,
                favorite_tech=request.favorite_tech,
            ):
                payload = json.dumps(
                    TokenEvent(content=token).model_dump(), ensure_ascii=False
                )
                yield f"data: {payload}\n\n"

            done = json.dumps(
                DoneEvent(thread_id=request.thread_id, model=_MODEL_DISPLAY).model_dump(),
                ensure_ascii=False,
            )
            yield f"data: {done}\n\n"

        except Exception as exc:
            err = json.dumps(
                ErrorEvent(message=str(exc)).model_dump(), ensure_ascii=False
            )
            yield f"data: {err}\n\n"

    return StreamingResponse(
        content=generate(),
        media_type="text/event-stream",
        headers={
            "Content-Type": "text/event-stream; charset=utf-8",
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )
