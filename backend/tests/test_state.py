"""
Tests for app/agent/state.py — TutorState schema.

Covers:
• Default field values
• Field type constraints
• messages reducer (add_messages behaviour)
• system_prompt / conversation_summary fields
"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from pydantic import ValidationError

from app.agent.state import TutorState


class TestTutorStateDefaults:
    def test_empty_construction(self):
        state = TutorState()
        assert state.messages == []
        assert state.student_level == "beginner"
        assert state.favorite_tech == []
        assert state.active_roadmap is None
        assert state.explored_topics == []
        assert state.system_prompt == ""
        assert state.conversation_summary is None

    def test_student_level_values(self):
        for level in ("beginner", "intermediate", "advanced"):
            s = TutorState(student_level=level)
            assert s.student_level == level

    def test_invalid_student_level(self):
        with pytest.raises(ValidationError):
            TutorState(student_level="ninja")

    def test_favorite_tech_list(self):
        s = TutorState(favorite_tech=["Python", "FastAPI", "React"])
        assert len(s.favorite_tech) == 3
        assert "Python" in s.favorite_tech

    def test_active_roadmap_string(self):
        s = TutorState(active_roadmap="DevOps Engineer")
        assert s.active_roadmap == "DevOps Engineer"

    def test_active_roadmap_dict(self):
        rm = {"career_goal": "Backend Dev", "total_weeks": 16}
        s = TutorState(active_roadmap=rm)
        assert isinstance(s.active_roadmap, dict)
        assert s.active_roadmap["total_weeks"] == 16

    def test_explored_topics(self):
        s = TutorState(explored_topics=["Python", "async", "FastAPI"])
        assert "Python" in s.explored_topics

    def test_system_prompt_field(self):
        prompt = "شما یک استاد برنامه‌نویسی هستید."
        s = TutorState(system_prompt=prompt)
        assert s.system_prompt == prompt

    def test_conversation_summary_field(self):
        summary = "تا اینجا درباره تابع‌ها و کلاس‌ها صحبت کردیم."
        s = TutorState(conversation_summary=summary)
        assert s.conversation_summary == summary


class TestTutorStateMessages:
    """The messages field uses LangGraph's add_messages reducer."""

    def test_human_message(self):
        msg = HumanMessage(content="سلام")
        s = TutorState(messages=[msg])
        assert len(s.messages) == 1
        assert s.messages[0].content == "سلام"

    def test_ai_message(self):
        msg = AIMessage(content="چطور می‌توانم کمک کنم؟")
        s = TutorState(messages=[msg])
        assert len(s.messages) == 1

    def test_system_message(self):
        msg = SystemMessage(content="You are a helpful tutor.")
        s = TutorState(messages=[msg])
        assert len(s.messages) == 1

    def test_multiple_messages(self):
        msgs = [
            HumanMessage(content="سوال"),
            AIMessage(content="پاسخ"),
        ]
        s = TutorState(messages=msgs)
        assert len(s.messages) == 2
        assert s.messages[0].type == "human"
        assert s.messages[1].type == "ai"

    def test_empty_messages_list(self):
        s = TutorState(messages=[])
        assert s.messages == []
