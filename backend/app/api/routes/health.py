from fastapi import APIRouter

from app import __version__
from app.core.llm import get_model_display_name
from app.schemas.chat import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse, summary="Liveness probe")
def health_check() -> HealthResponse:
    from app.agent.tools import TUTOR_TOOLS

    return HealthResponse(
        version=__version__,
        model=get_model_display_name(),
        tools_loaded=len(TUTOR_TOOLS),
    )
