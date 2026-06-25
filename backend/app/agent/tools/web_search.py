from langchain_core.tools import tool
from pydantic import BaseModel, Field
from tavily import TavilyClient

from app.core.config import get_settings


class WebSearchInput(BaseModel):
    query: str = Field(..., description="Technical search query")


@tool(args_schema=WebSearchInput)
def web_search(query: str) -> str:
    """Search the web via Tavily when the tutor needs up-to-date technical information."""
    settings = get_settings()
    if not settings.tavily_api_key:
        return "Tavily API key is not configured. Set TAVILY_API_KEY in backend/.env."

    client = TavilyClient(api_key=settings.tavily_api_key)
    response = client.search(query=query, max_results=3)
    results = response.get("results", [])
    if not results:
        return "No search results found."

    return "\n\n".join(
        f"- {item.get('title', 'Untitled')}: {item.get('content', '')}" for item in results
    )
