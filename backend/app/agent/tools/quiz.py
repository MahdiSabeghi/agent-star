from langchain_core.tools import tool
from pydantic import BaseModel, Field


class QuizInput(BaseModel):
    topic: str = Field(..., description="Programming topic, e.g. React Context API")
    question_count: int = Field(5, ge=1, le=10)


@tool(args_schema=QuizInput)
def generate_quiz(topic: str, question_count: int = 5) -> str:
    """Generate a structured programming quiz optimized for frontend UI rendering."""
    return (
        f"Quiz scaffold for '{topic}' with {question_count} questions. "
        "Replace with LLM-generated JSON in the graph node."
    )
