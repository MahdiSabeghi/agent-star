"""
Conversation Summary Middleware — LangGraph node + routing guard.

When non-system message count >= SUMMARY_TRIGGER, the graph routes through
summarize_history_node before call_model. That node:
  1. Extracts the older message slice (everything except the last SUMMARY_KEEP).
  2. Calls a lightweight LLM to produce a concise Farsi summary.
  3. Uses RemoveMessage to delete old messages from state.
  4. Injects a single HumanMessage carrying the labelled summary block.
  5. Persists the raw summary in state.conversation_summary.

Thresholds
──────────
SUMMARY_TRIGGER = 14  → fire after 7 full user/assistant turn pairs
SUMMARY_KEEP    =  4  → keep 2 most recent turns verbatim
"""

from __future__ import annotations

from app.core.llm import create_chat_llm, get_summary_model_name
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    RemoveMessage,
    SystemMessage,
)
from langchain_core.runnables import RunnableConfig

from app.agent.prompts import build_summary_prompt, inject_summary_into_context
from app.agent.state import TutorState

SUMMARY_TRIGGER: int = 14
SUMMARY_KEEP: int = 4

_SUMMARY_LLM = None


def _get_summary_llm():
    global _SUMMARY_LLM
    if _SUMMARY_LLM is None:
        _SUMMARY_LLM = create_chat_llm(
            temperature=0.2,
            model=get_summary_model_name(),
        )
    return _SUMMARY_LLM


def _is_non_system(msg: BaseMessage) -> bool:
    return not isinstance(msg, SystemMessage)


def _count_non_system(messages: list[BaseMessage]) -> int:
    return sum(1 for m in messages if _is_non_system(m))


def _messages_to_text(messages: list[BaseMessage]) -> str:
    lines: list[str] = []
    for msg in messages:
        role = "کاربر" if isinstance(msg, HumanMessage) else "دستیار" if isinstance(msg, AIMessage) else None
        if role and str(msg.content).strip():
            lines.append(f"{role}: {str(msg.content).strip()}")
    return "\n\n".join(lines)


def needs_summary(state: TutorState) -> str:
    """Routing guard: returns 'summarize' or 'call_model'."""
    if _count_non_system(state.messages) >= SUMMARY_TRIGGER:
        return "summarize"
    return "call_model"


async def summarize_history_node(state: TutorState, config: RunnableConfig) -> dict:  # noqa: ARG001
    """Compress old messages into a Farsi summary, remove them, inject summary message."""
    non_system = [m for m in state.messages if _is_non_system(m)]
    to_compress = non_system[:-SUMMARY_KEEP] if len(non_system) > SUMMARY_KEEP else []

    if not to_compress:
        return {}

    conversation_text = _messages_to_text(to_compress)
    summary_prompt = build_summary_prompt(conversation_text)

    summary_response: AIMessage = await _get_summary_llm().ainvoke(
        [HumanMessage(content=summary_prompt)]
    )
    summary_text = str(summary_response.content).strip()

    removals = [RemoveMessage(id=m.id) for m in to_compress if m.id]  # type: ignore[arg-type]
    summary_msg = HumanMessage(content=inject_summary_into_context(summary_text))

    return {
        "messages": removals + [summary_msg],
        "conversation_summary": summary_text,
    }
