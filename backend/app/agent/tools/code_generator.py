from langchain_core.tools import tool
from pydantic import BaseModel, Field


class CodeExampleInput(BaseModel):
    topic: str = Field(..., description="Concept or task, e.g. FastAPI CRUD")
    language: str = Field("python", description="Target programming language")


@tool(args_schema=CodeExampleInput)
def generate_code_example(topic: str, language: str = "python") -> str:
    """Produce clean, educational, well-commented code snippets for learners."""
    return (
        f"Code example scaffold for '{topic}' in {language}. "
        "Replace with LLM-generated code in the graph node."
    )
