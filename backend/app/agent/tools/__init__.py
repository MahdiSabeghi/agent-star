from app.agent.tools.tools_bonus import context7_docs_tool, youtube_tool
from app.agent.tools.tools_ecosystem import (
    github_review_tool,
    learning_roadmap_tool,
    web_search_farsi_tool,
)
from app.agent.tools.tools_educational import code_generator_tool, quiz_generator_tool

TUTOR_TOOLS = [
    quiz_generator_tool,
    code_generator_tool,
    github_review_tool,
    learning_roadmap_tool,
    web_search_farsi_tool,
    youtube_tool,
    context7_docs_tool,
]

__all__ = ["TUTOR_TOOLS"]
