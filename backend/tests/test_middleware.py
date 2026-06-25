"""
Tests for app/middleware/level_middleware.py

Covers:
• level_middleware_node sets system_prompt on the state
• Each level produces a distinct, non-empty Farsi prompt
• Prompt changes when level changes
"""

import pytest

from app.agent.state import TutorState
from app.middleware.level_middleware import level_middleware_node


class TestLevelMiddleware:
    """level_middleware_node(state) → dict with 'system_prompt' key."""

    def _run(self, level: str) -> str:
        state = TutorState(student_level=level)
        # LangGraph nodes receive (state, config); pass an empty config dict.
        result = level_middleware_node(state, config={})
        assert isinstance(result, dict), "node must return a dict"
        assert "system_prompt" in result, "'system_prompt' key must be present"
        prompt = result["system_prompt"]
        assert isinstance(prompt, str), "prompt must be a string"
        return prompt

    def test_beginner_returns_nonempty_prompt(self):
        prompt = self._run("beginner")
        assert len(prompt) > 50, "beginner prompt should be substantial"

    def test_intermediate_returns_nonempty_prompt(self):
        prompt = self._run("intermediate")
        assert len(prompt) > 50

    def test_advanced_returns_nonempty_prompt(self):
        prompt = self._run("advanced")
        assert len(prompt) > 50

    def test_prompts_differ_by_level(self):
        p_beg = self._run("beginner")
        p_int = self._run("intermediate")
        p_adv = self._run("advanced")
        assert p_beg != p_int
        assert p_int != p_adv
        assert p_beg != p_adv

    def test_prompt_contains_farsi(self):
        """The system prompt must include Persian characters."""
        for level in ("beginner", "intermediate", "advanced"):
            prompt = self._run(level)
            has_farsi = any("\u0600" <= ch <= "\u06ff" for ch in prompt)
            assert has_farsi, f"No Farsi characters found in {level} prompt"

    def test_result_is_state_patch(self):
        """Return dict should only contain keys that update the state."""
        state = TutorState(student_level="beginner")
        result = level_middleware_node(state, config={})
        # Must be a dict (LangGraph state patch)
        assert isinstance(result, dict)
        # Should NOT modify messages or other unrelated fields
        unexpected = set(result.keys()) - {"system_prompt"}
        assert not unexpected, f"Unexpected keys in result: {unexpected}"
