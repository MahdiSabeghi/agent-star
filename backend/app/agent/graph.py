"""Backward-compat shim — all logic lives in agent.py."""

from app.agent.agent import (
    ModelConfig,
    build_tutor_graph,
    create_agent,
    get_tutor_graph,
    invoke_tutor,
    stream_tutor,
)

__all__ = [
    "ModelConfig",
    "create_agent",
    "build_tutor_graph",
    "get_tutor_graph",
    "invoke_tutor",
    "stream_tutor",
]
