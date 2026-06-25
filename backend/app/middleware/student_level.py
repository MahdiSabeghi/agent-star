from typing import Literal

from app.agent.prompts import StudentLevel, build_system_prompt
from app.agent.state import TutorState

SUMMARY_THRESHOLD = 12


def apply_student_level_prompt(state: TutorState) -> dict:
    """Swap system guidance based on the learner tier stored in graph state."""
    level: StudentLevel = state.get("student_level", "beginner")
    return {"system_prompt": build_system_prompt(level)}


def should_summarize_history(message_count: int, threshold: int = SUMMARY_THRESHOLD) -> bool:
    """Trigger background summarization when conversations grow long."""
    return message_count >= threshold


def trim_messages_for_context(messages: list, keep: int = 8) -> list:
    """Keep the most recent turns while preserving conversational continuity."""
    if len(messages) <= keep:
        return messages
    return messages[-keep:]
