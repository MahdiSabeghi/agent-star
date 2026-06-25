from typing import Annotated, Any, Literal

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field


class TutorState(BaseModel):
    """
    Full session state persisted by InMemorySaver across every graph invocation.

    `messages` uses LangGraph's add_messages reducer — new messages are appended;
    passing RemoveMessage(id=…) deletes by ID. All other fields are last-write-wins.
    """

    messages: Annotated[list[BaseMessage], add_messages] = Field(default_factory=list)

    student_level: Literal["beginner", "intermediate", "advanced"] = "beginner"

    favorite_tech: list[str] = Field(
        default_factory=list,
        description="Technologies the student prefers (e.g. React, FastAPI).",
    )

    active_roadmap: str | dict[str, Any] | None = Field(
        default=None,
        description="Active learning roadmap — title string or structured dict.",
    )

    explored_topics: list[str] = Field(
        default_factory=list,
        description="Running list of user-turn topics covered this session.",
    )

    system_prompt: str = Field(
        default="",
        description="Level-aware Farsi system prompt set by level_middleware node.",
    )

    conversation_summary: str | None = Field(
        default=None,
        description="Farsi summary of older compressed messages from summarize_history node.",
    )
