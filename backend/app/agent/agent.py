"""
Final stateful LangGraph agent — Intelligent Programming Tutor Assistant.

Public API
──────────
  create_agent(config?)  → CompiledGraph   factory; builds graph + checkpointer
  get_tutor_graph()      → CompiledGraph   singleton; lazy-compiled on first call
  invoke_tutor(...)      → str             synchronous chat turn
  stream_tutor(...)      → AsyncGenerator  SSE token stream

Model support
─────────────
  Provider   | Recommended model          | Env var values
  ───────────┼────────────────────────────┼───────────────────────────────────
  Google     | gemini-2.5-flash           | TUTOR_MODEL=gemini-2.5-flash
             |                              | TUTOR_MODEL_PROVIDER=google_genai
  Metis      | gpt-4o-mini (default)        | TUTOR_MODEL=gpt-4o-mini
             |                              | TUTOR_MODEL_PROVIDER=openai
             |                              | OPENAI_API_BASE=https://api.metisai.ir/openai/v1
  OpenAI     | gpt-4o                       | TUTOR_MODEL=gpt-4o
             | gpt-4o-mini (budget)         | TUTOR_MODEL=gpt-4o-mini
  Anthropic  | claude-3-5-sonnet-20241022   | TUTOR_MODEL=claude-3-5-sonnet-20241022
             |                              | TUTOR_MODEL_PROVIDER=anthropic

Graph topology
──────────────
  START
    │
    ▼
  [level_middleware]          Node 1 — builds 3-layer Farsi system prompt,
    │                                  writes it to state.system_prompt.
    │ conditional
    ├─ messages ≥ 14 → [summarize_history] ─┐
    └─ otherwise ───────────────────────────┤
                                            ▼
                                      [call_model]   Node 3 — LLM call with all
                                            │                  7 tools bound.
                                            │ conditional
                                            ├─ tool_calls → [tools] ─┐
                                            └─ no tool_calls ─► END  │
                                                    ▲                 │
                                                    └─────────────────┘
                                                   (tool results loop back)

Persistence
───────────
  InMemorySaver checkpoints TutorState after every node.
  Conversations are isolated by thread_id in the LangGraph config dict.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, trim_messages
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph as CompiledGraph
from langgraph.prebuilt import ToolNode

from app.agent.prompts import StudentLevel, build_system_prompt
from app.agent.state import TutorState
from app.agent.tools import TUTOR_TOOLS
from app.core.llm import create_chat_llm, get_tutor_model_name, get_tutor_model_provider
from app.middleware.level_middleware import level_middleware_node
from app.middleware.summary_middleware import needs_summary, summarize_history_node

# ── Model configuration ───────────────────────────────────────────────────────

@dataclass
class ModelConfig:
    """
    Encapsulates LLM provider + model selection for the tutor agent.

    Defaults map to Metis + gpt-4o-mini (OpenAI-compatible). Set env vars:

        TUTOR_MODEL=gpt-4o-mini
        TUTOR_MODEL_PROVIDER=openai
        OPENAI_API_BASE=https://api.metisai.ir/openai/v1
        OPENAI_API_KEY=<your-metis-key>

    Supported providers: "openai" (incl. Metis) | "google_genai" | "anthropic"
    """
    model: str = field(default_factory=get_tutor_model_name)
    provider: str = field(default_factory=get_tutor_model_provider)
    temperature: float = field(
        default_factory=lambda: float(os.getenv("TUTOR_TEMPERATURE", "0.4"))
    )
    streaming: bool = True

    # Context window budget for trim_messages (characters — proxy for tokens)
    context_window_chars: int = field(
        default_factory=lambda: int(os.getenv("TUTOR_CONTEXT_CHARS", "40000"))
    )

    @classmethod
    def from_env(cls) -> ModelConfig:
        """Construct from environment variables at call time."""
        return cls()

    def display_name(self) -> str:
        return f"{self.provider}/{self.model}"


# ── LLM factory ───────────────────────────────────────────────────────────────

def _build_llm(config: ModelConfig) -> BaseChatModel:
    """
    Initialise the chat model and bind all 7 tutor tools.

    Routes through Metis when OPENAI_API_BASE is set (OpenAI-compatible proxy).
    """
    llm = create_chat_llm(
        temperature=config.temperature,
        model=config.model,
        streaming=config.streaming,
    )
    return llm.bind_tools(TUTOR_TOOLS)


# ── Context-window trimmer ────────────────────────────────────────────────────

def _build_windowed_messages(
    messages: list,
    system_prompt: str,
    context_window_chars: int,
) -> list:
    """
    Prepend the assembled system prompt and trim the history to the configured
    context window.  Uses character count as a token proxy — swap for a real
    tiktoken counter when available.
    """
    system = SystemMessage(content=system_prompt)
    return trim_messages(
        [system, *messages],
        strategy="last",
        token_counter=len,
        max_tokens=context_window_chars,
        start_on="human",
        include_system=True,
        allow_partial=False,
    )


# ══════════════════════════════════════════════════════════════════════════════
# Graph nodes
# ══════════════════════════════════════════════════════════════════════════════

def _make_call_model_node(model_config: ModelConfig):
    """
    Closure that captures the compiled LLM for the call_model node.
    Avoids a global mutable, lets create_agent() be called with different configs.
    """
    llm_with_tools = _build_llm(model_config)

    def call_model(state: TutorState, config: RunnableConfig) -> dict:
        """
        Main LLM reasoning node.

        1. Reads state.system_prompt (written by level_middleware) — this is
           the 3-layer Farsi prompt assembled by build_system_prompt().
        2. Trims history to the configured context window.
        3. Invokes the LLM (GPT-4o or Claude 3.5 Sonnet) with all 7 tools.
        4. Updates explored_topics with the latest user turn.

        Note: the second parameter MUST be named ``config`` (RunnableConfig) so
        LangGraph injects the run configuration automatically.
        """
        windowed = _build_windowed_messages(
            state.messages,
            state.system_prompt,
            model_config.context_window_chars,
        )
        response: AIMessage = llm_with_tools.invoke(windowed, config)

        # Track user topics for session context
        explored = list(state.explored_topics)
        for msg in state.messages:
            if isinstance(msg, HumanMessage):
                text = str(msg.content).strip()
                if text and text not in explored and not text.startswith("[خلاصه"):
                    explored.append(text[:80])

        return {"messages": [response], "explored_topics": explored}

    call_model.__name__ = "call_model"
    return call_model


# ══════════════════════════════════════════════════════════════════════════════
# Routing functions (conditional edge targets)
# ══════════════════════════════════════════════════════════════════════════════

def _route_after_level(state: TutorState) -> Literal["summarize", "call_model"]:
    """After level_middleware: check whether history needs compression."""
    return needs_summary(state)  # type: ignore[return-value]


def _route_after_model(state: TutorState) -> Literal["tools", "__end__"]:
    """After call_model: go to tools if the model emitted tool_calls, else done."""
    last: AIMessage = state.messages[-1]  # type: ignore[assignment]
    if hasattr(last, "tool_calls") and last.tool_calls:
        return "tools"
    return END


# ══════════════════════════════════════════════════════════════════════════════
# create_agent — public factory function
# ══════════════════════════════════════════════════════════════════════════════

def create_agent(config: ModelConfig | None = None) -> CompiledGraph:
    """
    Assemble and compile the full TutorStateGraph.

    Parameters
    ──────────
    config : ModelConfig | None
        LLM provider + model settings.  If None, reads from environment variables:
          TUTOR_MODEL            (default: "gpt-4o")
          TUTOR_MODEL_PROVIDER   (default: "openai")
          TUTOR_TEMPERATURE      (default: "0.4")
          TUTOR_CONTEXT_CHARS    (default: "40000")

    Returns
    ───────
    CompiledGraph — ready for .invoke() or .astream_events()

    Graph nodes
    ───────────
    • level_middleware   — Student Level Middleware: injects 3-layer Farsi
                           system_prompt into state.system_prompt.
    • summarize_history  — Conversation Summary Middleware: fires when
                           non-system messages ≥ 14; compresses old history
                           into a Farsi summary via a lightweight LLM call;
                           removes old messages with RemoveMessage.
    • call_model         — Core LLM node: GPT-4o / Claude 3.5 Sonnet with
                           all 7 tools bound.
    • tools              — LangGraph ToolNode: executes the tool the model
                           requested and appends a ToolMessage to state.

    Example
    ───────
    # Default (GPT-4o via environment)
    graph = create_agent()

    # Explicit Claude 3.5 Sonnet
    graph = create_agent(ModelConfig(
        model="claude-3-5-sonnet-20241022",
        provider="anthropic",
    ))
    """
    cfg = config or ModelConfig.from_env()
    call_model_node = _make_call_model_node(cfg)
    tool_node = ToolNode(tools=TUTOR_TOOLS)

    graph = StateGraph(TutorState)

    # Register nodes
    graph.add_node("level_middleware", level_middleware_node)
    graph.add_node("summarize_history", summarize_history_node)
    graph.add_node("call_model", call_model_node)
    graph.add_node("tools", tool_node)

    # Wire edges
    graph.add_edge(START, "level_middleware")

    graph.add_conditional_edges(
        "level_middleware",
        _route_after_level,
        {"summarize": "summarize_history", "call_model": "call_model"},
    )

    graph.add_edge("summarize_history", "call_model")

    graph.add_conditional_edges(
        "call_model",
        _route_after_model,
        {"tools": "tools", END: END},
    )

    graph.add_edge("tools", "call_model")

    checkpointer = InMemorySaver()
    compiled = graph.compile(checkpointer=checkpointer)

    print(
        f"[TutorAgent] Compiled graph with model={cfg.display_name()} | "
        f"tools={len(TUTOR_TOOLS)} | nodes={list(compiled.nodes.keys())}"
    )
    return compiled


# ══════════════════════════════════════════════════════════════════════════════
# Singleton — lazily compiled on first use
# ══════════════════════════════════════════════════════════════════════════════

_tutor_graph: CompiledGraph | None = None


def get_tutor_graph() -> CompiledGraph:
    """
    Return the process-level singleton graph.

    The graph is compiled lazily on the first call so OPENAI_API_KEY (or
    ANTHROPIC_API_KEY) is guaranteed to be loaded from .env beforehand.
    Subsequent calls return the cached compiled graph without recompilation.
    """
    global _tutor_graph
    if _tutor_graph is None:
        _tutor_graph = create_agent()
    return _tutor_graph


# Shim for graph.py backward-compat import
build_tutor_graph = create_agent


# ══════════════════════════════════════════════════════════════════════════════
# Public invocation helpers
# ══════════════════════════════════════════════════════════════════════════════

def invoke_tutor(
    message: str,
    thread_id: str,
    student_level: StudentLevel = "beginner",
    favorite_tech: list[str] | None = None,
) -> str:
    """
    Send one user message through the compiled graph and return the complete
    assistant reply as a string.

    State is automatically checkpointed by InMemorySaver under `thread_id`.
    Subsequent calls with the same thread_id resume the existing conversation.

    Parameters
    ──────────
    message       : User's message in Farsi or English
    thread_id     : Unique session identifier (UUID recommended)
    student_level : "beginner" | "intermediate" | "advanced"
    favorite_tech : List of preferred technologies (personalises roadmap / code)
    """
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    result = get_tutor_graph().invoke(
        {
            "messages": [HumanMessage(content=message)],
            "student_level": student_level,
            "favorite_tech": favorite_tech or [],
        },
        config=config,
    )

    ai_messages = [m for m in result["messages"] if isinstance(m, AIMessage)]
    return str(ai_messages[-1].content) if ai_messages else "پاسخی دریافت نشد."


async def stream_tutor(
    message: str,
    thread_id: str,
    student_level: StudentLevel = "beginner",
    favorite_tech: list[str] | None = None,
):
    """
    Async generator that yields token strings as they stream from the LLM.

    Only emits tokens from the `call_model` node (not from the background
    summarisation LLM), keeping the SSE stream clean for the frontend.

    Usage
    ─────
    async for token in stream_tutor("سوال من", "thread-123"):
        print(token, end="", flush=True)
    """
    config: RunnableConfig = {"configurable": {"thread_id": thread_id}}

    async for event in get_tutor_graph().astream_events(
        {
            "messages": [HumanMessage(content=message)],
            "student_level": student_level,
            "favorite_tech": favorite_tech or [],
        },
        config=config,
        version="v2",
    ):
        if event.get("event") != "on_chat_model_stream":
            continue
        # Filter: only stream tokens from the main reasoning node
        if event.get("metadata", {}).get("langgraph_node") != "call_model":
            continue
        chunk = event["data"].get("chunk")
        if chunk and hasattr(chunk, "content") and chunk.content:
            yield str(chunk.content)
