"""
Shared pytest fixtures for the tutor-backend test suite.

Fixtures
────────
• env_loaded        — loads .env before any test imports app code
• mock_llm          — a synchronous MagicMock that returns a canned AI message
• mock_async_llm    — async variant for coroutine-based LLM calls
• mock_graph        — replaces get_tutor_graph() with a controllable stub
• client            — FastAPI TestClient with the mocked graph
• stream_client     — same client for streaming endpoint tests
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import AsyncIterator
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from dotenv import load_dotenv
from fastapi.testclient import TestClient

# ── ensure .env is loaded before any app module imports ───────────────────────

@pytest.fixture(scope="session", autouse=True)
def env_loaded():
    """Load .env once per test session before any module-level LLM init fires."""
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    load_dotenv(env_path, override=False)


# ── LLM helpers ───────────────────────────────────────────────────────────────

def _make_ai_message(content: str) -> MagicMock:
    """Return a MagicMock that looks like a LangChain AIMessage."""
    msg = MagicMock()
    msg.content = content
    return msg


@pytest.fixture
def mock_llm():
    """
    Synchronous mock LLM.

    Usage::

        def test_foo(mock_llm):
            mock_llm.invoke.return_value = _make_ai_message("مرحبا")
            with patch("app.agent.tools.tools_educational._get_edu_llm",
                       return_value=mock_llm):
                result = quiz_generator_tool.invoke({"topic": "Python"})
    """
    llm = MagicMock()
    llm.invoke.return_value = _make_ai_message("default mock response")
    llm.with_structured_output.return_value = llm  # noqa: fluent chain
    return llm


@pytest.fixture
def mock_async_llm(mock_llm):
    """Async variant — wraps mock_llm.invoke in a coroutine."""
    mock_llm.ainvoke = AsyncMock(return_value=_make_ai_message("async mock"))
    return mock_llm


# ── Graph stub ────────────────────────────────────────────────────────────────

class _FakeGraph:
    """
    Minimal stub for the compiled LangGraph graph.

    `astream_events` is an async generator that yields:
      1. A token event
      2. A done-signal  (graph reaching END is implicit in the stream end)
    """

    def __init__(self, tokens: list[str] | None = None):
        self._tokens = tokens or ["سلام! ", "چطور می‌توانم کمکتان کنم؟"]

    async def astream_events(
        self, input_data, config=None, version="v2"
    ) -> AsyncIterator[dict]:
        for tok in self._tokens:
            chunk = MagicMock()
            chunk.content = tok
            yield {
                "event": "on_chat_model_stream",
                "metadata": {"langgraph_node": "call_model"},
                "data": {"chunk": chunk},
            }
            await asyncio.sleep(0)  # yield control

    # Synchronous invoke (used by invoke_tutor)
    def invoke(self, input_data, config=None):
        return {"messages": [_make_ai_message("".join(self._tokens))]}

    @property
    def nodes(self):
        return ["level_middleware", "call_model", "__start__", "__end__"]


@pytest.fixture
def mock_graph():
    """Returns a _FakeGraph instance."""
    return _FakeGraph()


@pytest.fixture
def mock_graph_with_tool_events():
    """Graph that also emits tool_start / tool_end events."""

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
            chunk.content = "نتیجه آزمون آماده است."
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

    return _ToolGraph()


# ── FastAPI TestClient ─────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def client(env_loaded):  # noqa: ARG001 — env_loaded must run first
    """
    Session-scoped TestClient.

    The LangGraph graph is patched at import time so no real OpenAI calls
    are made during the test suite.
    """
    with patch("app.agent.agent.get_tutor_graph", return_value=_FakeGraph()):
        from app.main import app
        with TestClient(app, raise_server_exceptions=True) as c:
            yield c


@pytest.fixture
def stream_client(mock_graph):
    """
    Function-scoped TestClient allowing per-test graph injection.

    Usage::

        def test_with_tools(mock_graph_with_tool_events, stream_client):
            ...  # stream_client uses default mock_graph, override if needed
    """
    with patch("app.api.routes.stream_chat.get_tutor_graph", return_value=mock_graph):
        from app.main import app
        with TestClient(app, raise_server_exceptions=False) as c:
            yield c


# ── SSE helpers ───────────────────────────────────────────────────────────────

def parse_sse_response(text: str) -> list[dict]:
    """
    Parse all `data: {...}` lines from an SSE response body.

    Skips comment lines (`: ping`) and blank lines.
    Returns a list of parsed JSON objects in order.
    """
    events = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("data: "):
            try:
                events.append(json.loads(line[6:]))
            except json.JSONDecodeError:
                pass
    return events
