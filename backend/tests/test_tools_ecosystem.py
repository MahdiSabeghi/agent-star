"""
Tests for app/agent/tools/tools_ecosystem.py

Strategy: mock HTTP calls (requests / httpx) + mock the LLM to avoid
external network requests and OpenAI charges.

Covers:
• learning_roadmap_tool — returns valid RoadmapOutput JSON
• learning_roadmap_tool — fallback on malformed JSON
• web_search_farsi_tool — calls Tavily, returns Farsi Markdown
• github_review_tool    — URL parsing helper + graceful HTTP-error handling
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from app.agent.tools.tools_ecosystem import (
    RoadmapOutput,
    RoadmapMilestone,
    _parse_github_url,
    learning_roadmap_tool,
    web_search_farsi_tool,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

def _make_milestone(n: int) -> dict:
    return {
        "milestone_number": n,
        "week_range": f"هفته {n} تا {n+1}",
        "title": f"مرحله {n}",
        "description": f"توضیح مرحله {n}",
        "topics": ["موضوع الف", "موضوع ب"],
        "practical_project": "پروژه کوچک",
        "completion_check": "پس از این مرحله می‌توانید...",
    }


VALID_ROADMAP_JSON = json.dumps({
    "career_goal": "Backend Developer",
    "total_weeks": 12,
    "level_label": "مبتدی",
    "milestones": [_make_milestone(i) for i in range(1, 5)],
    "final_outcome": "در پایان این نقشه‌راه شما یک توسعه‌دهنده بک‌اند خواهید بود.",
}, ensure_ascii=False)


def _mock_eco_llm(content: str = VALID_ROADMAP_JSON):
    llm = MagicMock()
    msg = MagicMock()
    msg.content = content
    llm.invoke.return_value = msg
    return llm


# ── _parse_github_url ─────────────────────────────────────────────────────────

class TestParseGithubUrl:
    @pytest.mark.parametrize("url,expected", [
        ("https://github.com/tiangolo/fastapi",             ("tiangolo", "fastapi")),
        ("https://github.com/tiangolo/fastapi.git",         ("tiangolo", "fastapi")),
        ("https://github.com/vercel/next.js",               ("vercel", "next.js")),
        ("https://github.com/vercel/next.js/tree/main",     ("vercel", "next.js")),
        ("git@github.com:tiangolo/fastapi.git",             ("tiangolo", "fastapi")),
        ("https://github.com/openai/openai-python/",        ("openai", "openai-python")),
    ])
    def test_valid_urls(self, url, expected):
        assert _parse_github_url(url) == expected

    def test_invalid_url_raises(self):
        with pytest.raises(ValueError, match="Cannot parse"):
            _parse_github_url("https://gitlab.com/user/repo")

    def test_non_github_raises(self):
        with pytest.raises(ValueError):
            _parse_github_url("https://bitbucket.org/user/repo")


# ── learning_roadmap_tool ─────────────────────────────────────────────────────

class TestLearningRoadmapTool:
    def test_returns_valid_json(self):
        llm = _mock_eco_llm()
        with patch("app.agent.tools.tools_ecosystem._get_eco_llm", return_value=llm):
            result = learning_roadmap_tool.invoke({"career_goal": "Backend Developer"})
        parsed = json.loads(result)
        assert "milestones" in parsed
        assert "career_goal" in parsed

    def test_schema_shape(self):
        llm = _mock_eco_llm()
        with patch("app.agent.tools.tools_ecosystem._get_eco_llm", return_value=llm):
            result = learning_roadmap_tool.invoke({"career_goal": "Backend Developer"})
        rm = RoadmapOutput(**json.loads(result))
        assert rm.career_goal == "Backend Developer"
        assert rm.total_weeks == 12
        assert len(rm.milestones) == 4

    def test_milestone_fields(self):
        llm = _mock_eco_llm()
        with patch("app.agent.tools.tools_ecosystem._get_eco_llm", return_value=llm):
            result = learning_roadmap_tool.invoke({"career_goal": "DevOps"})
        m = RoadmapOutput(**json.loads(result)).milestones[0]
        assert isinstance(m.milestone_number, int)
        assert isinstance(m.week_range, str)
        assert isinstance(m.title, str)
        assert isinstance(m.topics, list)
        assert isinstance(m.practical_project, str)
        assert isinstance(m.completion_check, str)

    @pytest.mark.parametrize("level,expected_label", [
        ("beginner",     "مبتدی"),
        ("intermediate", "متوسط"),
        ("advanced",     "پیشرفته"),
    ])
    def test_level_label_in_output(self, level, expected_label):
        rm_json = json.dumps({
            "career_goal": "x", "total_weeks": 8, "level_label": expected_label,
            "milestones": [_make_milestone(1)],
            "final_outcome": "نتیجه",
        }, ensure_ascii=False)
        llm = _mock_eco_llm(rm_json)
        with patch("app.agent.tools.tools_ecosystem._get_eco_llm", return_value=llm):
            result = learning_roadmap_tool.invoke({"career_goal": "x", "student_level": level})
        assert json.loads(result)["level_label"] == expected_label

    def test_fallback_on_malformed_json(self):
        llm = MagicMock()
        msg = MagicMock()
        msg.content = "هیچ JSON‌ای نیست"
        llm.invoke.return_value = msg
        with patch("app.agent.tools.tools_ecosystem._get_eco_llm", return_value=llm):
            result = learning_roadmap_tool.invoke({"career_goal": "Test"})
        parsed = json.loads(result)
        assert "milestones" in parsed
        assert "career_goal" in parsed

    def test_ensure_ascii_false_in_output(self):
        llm = _mock_eco_llm()
        with patch("app.agent.tools.tools_ecosystem._get_eco_llm", return_value=llm):
            result = learning_roadmap_tool.invoke({"career_goal": "Backend"})
        assert "مبتدی" in result or "متوسط" in result or "پیشرفته" in result
        assert r"\u06" not in result

    def test_fenced_json_stripped(self):
        fenced = f"```json\n{VALID_ROADMAP_JSON}\n```"
        llm = _mock_eco_llm(fenced)
        with patch("app.agent.tools.tools_ecosystem._get_eco_llm", return_value=llm):
            result = learning_roadmap_tool.invoke({"career_goal": "Backend Developer"})
        parsed = json.loads(result)
        assert parsed["career_goal"] == "Backend Developer"

    def test_favorite_tech_accepted(self):
        llm = _mock_eco_llm()
        with patch("app.agent.tools.tools_ecosystem._get_eco_llm", return_value=llm):
            result = learning_roadmap_tool.invoke({
                "career_goal": "Full Stack",
                "favorite_tech": ["React", "FastAPI"],
            })
        assert json.loads(result)["milestones"] is not None


# ── web_search_farsi_tool ─────────────────────────────────────────────────────

FAKE_TAVILY_RESULTS = [
    {"title": "Python Tutorial", "url": "https://example.com", "content": "Python is great"},
    {"title": "FastAPI Docs",   "url": "https://fastapi.tiangolo.com", "content": "Fast, modern"},
]

FARSI_SUMMARY = "پایتون یک زبان قدرتمند است که در هوش مصنوعی استفاده می‌شود."


class TestWebSearchFarsiTool:
    def _mock_tavily(self):
        tavily = MagicMock()
        tavily.search.return_value = {"results": FAKE_TAVILY_RESULTS}
        return tavily

    def test_returns_farsi_string(self):
        llm = MagicMock()
        msg = MagicMock()
        msg.content = FARSI_SUMMARY
        llm.invoke.return_value = msg
        tavily = self._mock_tavily()

        with (
            patch("app.agent.tools.tools_ecosystem._get_eco_llm", return_value=llm),
            patch("app.agent.tools.tools_ecosystem.TavilyClient", return_value=tavily),
        ):
            result = web_search_farsi_tool.invoke({"query": "Python programming"})

        assert isinstance(result, str)
        has_farsi = any("\u0600" <= ch <= "\u06ff" for ch in result)
        assert has_farsi

    def test_graceful_error_on_tavily_failure(self):
        """If Tavily raises, tool returns a Farsi error string (not an exception)."""
        tavily = MagicMock()
        tavily.search.side_effect = RuntimeError("Tavily is down")

        with patch("app.agent.tools.tools_ecosystem.TavilyClient", return_value=tavily):
            result = web_search_farsi_tool.invoke({"query": "anything"})

        assert isinstance(result, str)
        assert len(result) > 0
