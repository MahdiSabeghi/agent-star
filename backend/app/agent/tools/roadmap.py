from langchain_core.tools import tool
from pydantic import BaseModel, Field


class RoadmapInput(BaseModel):
    goal: str = Field(..., description='Career or skill goal, e.g. "Backend Developer"')
    timeframe_weeks: int = Field(12, ge=1, le=52)


@tool(args_schema=RoadmapInput)
def build_learning_roadmap(goal: str, timeframe_weeks: int = 12) -> str:
    """Generate a milestone-driven, personalized technical learning path."""
    return (
        f"Roadmap scaffold toward '{goal}' over {timeframe_weeks} weeks. "
        "Replace with structured milestones in the graph node."
    )
