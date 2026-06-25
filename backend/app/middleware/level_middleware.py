"""
Student Level Middleware — LangGraph node.

Runs as the first node after START. Reads student_level from state, builds the
full Farsi-centric level-aware system prompt, and writes it to state.system_prompt.
The downstream call_model node reads state.system_prompt instead of re-computing it,
making the injected prompt visible as a state field in LangSmith traces.
"""

from langchain_core.runnables import RunnableConfig

from app.agent.prompts import StudentLevel, build_system_prompt
from app.agent.state import TutorState


def level_middleware_node(state: TutorState, config: RunnableConfig) -> dict:  # noqa: ARG001
    level: StudentLevel = state.student_level  # type: ignore[assignment]
    return {"system_prompt": build_system_prompt(level)}
