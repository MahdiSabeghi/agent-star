"""
Tests for app/agent/tools/tools_educational.py

Strategy: mock the LLM (_get_edu_llm) to avoid real OpenAI calls.
All structural assertions are on the returned JSON/Markdown — not on content.

Covers:
• quiz_generator_tool — returns valid QuizOutput JSON
• quiz_generator_tool — correct Pydantic shape (topic, level_label, questions)
• quiz_generator_tool — handles LLM returning malformed JSON (fallback)
• code_generator_tool — returns Markdown string with code block
• code_generator_tool — adapts to student_level in the output
"""

import json
from unittest.mock import MagicMock, patch

import pytest

from app.agent.tools.tools_educational import (
    QuizOutput,
    QuizQuestion,
    quiz_generator_tool,
    code_generator_tool,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

VALID_QUIZ_JSON = json.dumps({
    "topic": "Python تابع",
    "student_level": "beginner",
    "level_label": "مبتدی",
    "questions": [
        {
            "id": 1,
            "question": "تابع در پایتون چیست؟",
            "choices": {"الف": "بلوک کد", "ب": "متغیر", "ج": "حلقه", "د": "کلاس"},
            "correct_answer": "الف",
            "explanation": "تابع بلوکی از کد است که یک کار مشخص انجام می‌دهد.",
        },
        {
            "id": 2,
            "question": "کلمه کلیدی def چه کاری می‌کند؟",
            "choices": {"الف": "حلقه", "ب": "تعریف تابع", "ج": "شرط", "د": "کلاس"},
            "correct_answer": "ب",
            "explanation": "def برای تعریف تابع استفاده می‌شود.",
        },
        {
            "id": 3,
            "question": "خروجی تابع چگونه برگردانده می‌شود؟",
            "choices": {"الف": "print", "ب": "input", "ج": "return", "د": "yield"},
            "correct_answer": "ج",
            "explanation": "return مقدار را از تابع برمی‌گرداند.",
        },
    ],
}, ensure_ascii=False)


def _mock_llm_for_quiz(json_response: str = VALID_QUIZ_JSON):
    llm = MagicMock()
    msg = MagicMock()
    msg.content = json_response
    llm.invoke.return_value = msg
    return llm


def _mock_llm_for_code(markdown: str):
    llm = MagicMock()
    msg = MagicMock()
    msg.content = markdown
    llm.invoke.return_value = msg
    return llm


# ── quiz_generator_tool ───────────────────────────────────────────────────────

class TestQuizGeneratorTool:
    def test_returns_valid_json_string(self):
        llm = _mock_llm_for_quiz()
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = quiz_generator_tool.invoke({"topic": "Python تابع", "student_level": "beginner"})
        assert isinstance(result, str)
        parsed = json.loads(result)
        assert "questions" in parsed

    def test_schema_shape(self):
        llm = _mock_llm_for_quiz()
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = quiz_generator_tool.invoke({"topic": "Python تابع"})
        parsed = json.loads(result)
        assert parsed["topic"] == "Python تابع"
        assert parsed["level_label"] == "مبتدی"
        assert len(parsed["questions"]) == 3
        assert len(parsed["answer_key"]) == 3
        assert "correct_answer" not in parsed["questions"][0]

    def test_question_fields(self):
        llm = _mock_llm_for_quiz()
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = quiz_generator_tool.invoke({"topic": "x"})
        parsed = json.loads(result)
        q = parsed["questions"][0]
        key = parsed["answer_key"][0]
        assert isinstance(q["id"], int)
        assert isinstance(q["question"], str)
        assert isinstance(q["choices"], dict)
        assert len(q["choices"]) == 4
        assert key["correct_answer"] in q["choices"]
        assert isinstance(key["explanation"], str)

    @pytest.mark.parametrize("level,expected_label", [
        ("beginner",     "مبتدی"),
        ("intermediate", "متوسط"),
        ("advanced",     "پیشرفته"),
    ])
    def test_level_labels(self, level, expected_label):
        quiz_json = json.dumps({
            "topic": "x", "student_level": level, "level_label": expected_label,
            "questions": [{"id": 1, "question": "q", "choices": {"الف": "a", "ب": "b", "ج": "c", "د": "d"},
                           "correct_answer": "الف", "explanation": "e"}],
        }, ensure_ascii=False)
        llm = _mock_llm_for_quiz(quiz_json)
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = quiz_generator_tool.invoke({"topic": "x", "student_level": level})
        assert json.loads(result)["level_label"] == expected_label

    def test_fallback_on_malformed_json(self):
        """When LLM returns garbage, tool returns a 1-question fallback JSON."""
        llm = MagicMock()
        msg = MagicMock()
        msg.content = "این فقط متن است نه JSON"
        llm.invoke.return_value = msg
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = quiz_generator_tool.invoke({"topic": "خطا"})
        parsed = json.loads(result)
        assert "questions" in parsed
        assert "answer_key" in parsed
        assert len(parsed["questions"]) >= 1

    def test_fenced_json_stripped(self):
        """LLM sometimes wraps JSON in ```json fences — tool should strip them."""
        fenced = f"```json\n{VALID_QUIZ_JSON}\n```"
        llm = _mock_llm_for_quiz(fenced)
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = quiz_generator_tool.invoke({"topic": "Python تابع"})
        parsed = json.loads(result)
        assert parsed["topic"] == "Python تابع"

    def test_ensure_ascii_false(self):
        """Output must not escape Persian characters to \\uXXXX."""
        llm = _mock_llm_for_quiz()
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = quiz_generator_tool.invoke({"topic": "Python تابع"})
        assert "مبتدی" in result, "Persian text must appear unescaped in output"
        assert r"\u06" not in result


# ── code_generator_tool ───────────────────────────────────────────────────────

SAMPLE_CODE_MARKDOWN = """\
## راهنمای آموزشی: تابع در پایتون

تابع در پایتون یک بلوک کد قابل استفاده مجدد است.

```python
# تعریف تابع ساده
def سلام():
    # پیام خوش‌آمدگویی
    print("سلام!")
```

### نکات مهم و best practice‌ها:

- همیشه نام تابع توصیفی انتخاب کنید
"""


class TestCodeGeneratorTool:
    def test_returns_markdown_string(self):
        llm = _mock_llm_for_code(SAMPLE_CODE_MARKDOWN)
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = code_generator_tool.invoke({"prompt": "تابع ساده پایتون"})
        assert isinstance(result, str)
        assert len(result) > 20

    def test_contains_code_block(self):
        llm = _mock_llm_for_code(SAMPLE_CODE_MARKDOWN)
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = code_generator_tool.invoke({"prompt": "تابع", "language": "python"})
        assert "```python" in result or "```" in result

    def test_farsi_content_preserved(self):
        llm = _mock_llm_for_code(SAMPLE_CODE_MARKDOWN)
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = code_generator_tool.invoke({"prompt": "تابع"})
        has_farsi = any("\u0600" <= ch <= "\u06ff" for ch in result)
        assert has_farsi

    def test_error_fallback_on_llm_exception(self):
        """When LLM raises an exception, tool returns a Farsi error message string."""
        llm = MagicMock()
        llm.invoke.side_effect = RuntimeError("API down")
        with patch("app.agent.tools.tools_educational._get_edu_llm", return_value=llm):
            result = code_generator_tool.invoke({"prompt": "something"})
        assert isinstance(result, str)
        assert "خطا" in result or "error" in result.lower()
