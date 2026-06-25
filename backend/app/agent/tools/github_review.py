from langchain_core.tools import tool
from pydantic import BaseModel, Field, HttpUrl


class GitHubReviewInput(BaseModel):
    repo_url: HttpUrl = Field(..., description="Public GitHub repository URL")


@tool(args_schema=GitHubReviewInput)
def review_github_repo(repo_url: str) -> str:
    """Fetch and analyze a GitHub repository for code quality and architecture feedback."""
    return (
        f"GitHub review scaffold for {repo_url}. "
        "Wire GitHub API or MCP integration in a dedicated graph node."
    )
