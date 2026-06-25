"""
Educational content tools: quiz generation and code generation.

Both tools use a dedicated, tools-free LLM (lazily initialised) so they can
produce rich Farsi content without triggering recursive tool calls.

Tools exported
──────────────
• quiz_generator_tool   — 3 Farsi MCQs adapted to student level, returns JSON
• code_generator_tool   — production-ready code with comprehensive Farsi guide
"""

from __future__ import annotations

import json
import os
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.core.llm import create_chat_llm, get_tutor_model_name

# ── Level metadata ─────────────────────────────────────────────────────────────

_LEVEL_LABELS: dict[str, str] = {
    "beginner": "مبتدی",
    "intermediate": "متوسط",
    "advanced": "پیشرفته",
}

_LEVEL_QUIZ_GUIDANCE: dict[str, str] = {
    "beginner": (
        "سوالات باید مفهومی و ساده باشند. "
        "از تعاریف پایه مثل «تابع چیست؟» استفاده کن. "
        "گزینه‌های اشتباه باید اشتباهات رایج مبتدیان باشند."
    ),
    "intermediate": (
        "سوالات باید کاربردی و معماری‌محور باشند. "
        "از «کدام رویکرد بهتر است و چرا؟» یا «خروجی این کد چیست؟» استفاده کن. "
        "گزینه‌ها باید الگوهای طراحی یا best practice‌های متداول را بسنجند."
    ),
    "advanced": (
        "سوالات باید عمیق و فنی باشند: چرخه عمر، event loop، بهینه‌سازی حافظه. "
        "گزینه‌ها باید edge case‌ها و subtlety‌های فنی را در بر گیرند."
    ),
}

_LEVEL_CODE_GUIDANCE: dict[str, str] = {
    "beginner": (
        "هر خط را با کامنت فارسی توضیح بده. "
        "در راهنما از تشبیه‌های روزمره برای توضیح مفاهیم استفاده کن."
    ),
    "intermediate": (
        "بلوک‌های کلیدی را توضیح بده و دلیل انتخاب هر رویکرد را بنویس. "
        "best practice‌ها و anti-pattern‌های مرتبط را ذکر کن."
    ),
    "advanced": (
        "فقط منطق غیر بدیهی را کامنت کن. "
        "در راهنما به رفتار داخلی موتور، trade-off‌ها و پیامدهای عملکردی اشاره کن."
    ),
}

# ── Lazy LLM (shared, no tools bound) ────────────────────────────────────────

_EDU_LLM = None


def _get_edu_llm():
    global _EDU_LLM
    if _EDU_LLM is None:
        _EDU_LLM = create_chat_llm(temperature=0.7, model=get_tutor_model_name())
    return _EDU_LLM


# ── Output schemas ────────────────────────────────────────────────────────────

class QuizQuestion(BaseModel):
    id: int
    question: str
    choices: dict[str, str]     # keys: الف ب ج د
    correct_answer: str
    explanation: str


class QuizOutput(BaseModel):
    topic: str
    student_level: str
    level_label: str
    questions: list[QuizQuestion]


class QuizAnswerKey(BaseModel):
    id: int
    correct_answer: str
    explanation: str


class QuizPublicQuestion(BaseModel):
    id: int
    question: str
    choices: dict[str, str]


class QuizAgentPayload(BaseModel):
    """Public quiz JSON — questions only; answers live in answer_key for UI grading."""

    topic: str
    student_level: str
    level_label: str
    questions: list[QuizPublicQuestion]
    answer_key: list[QuizAnswerKey]


def _strip_fenced_json(raw: str) -> str:
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("```")[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    return text


def _build_quiz_agent_payload(quiz: QuizOutput) -> QuizAgentPayload:
    """Split full quiz into student-facing questions and a separate answer key."""
    return QuizAgentPayload(
        topic=quiz.topic,
        student_level=quiz.student_level,
        level_label=quiz.level_label,
        questions=[
            QuizPublicQuestion(id=q.id, question=q.question, choices=q.choices)
            for q in quiz.questions
        ],
        answer_key=[
            QuizAnswerKey(
                id=q.id,
                correct_answer=q.correct_answer,
                explanation=q.explanation,
            )
            for q in quiz.questions
        ],
    )


# ── Input schemas ─────────────────────────────────────────────────────────────

class QuizGeneratorInput(BaseModel):
    topic: str = Field(
        ...,
        description=(
            "Programming topic for the quiz. "
            "Examples: 'React Hooks', 'Python decorators', 'SQL JOINs', "
            "'FastAPI dependency injection', 'async/await in JavaScript'."
        ),
    )
    student_level: Literal["beginner", "intermediate", "advanced"] = Field(
        "beginner",
        description=(
            "Learner proficiency tier. Controls question complexity and "
            "the type of distractors in the multiple-choice options."
        ),
    )


class CodeGeneratorInput(BaseModel):
    prompt: str = Field(
        ...,
        description=(
            "Description of the code to produce. "
            "Examples: 'a FastAPI CRUD endpoint for a User model', "
            "'a React custom hook for debounced input', "
            "'Python Observer pattern implementation'."
        ),
    )
    language: str = Field(
        "python",
        description="Target language: python, typescript, javascript, go, rust, sql, etc.",
    )
    student_level: Literal["beginner", "intermediate", "advanced"] = Field(
        "beginner",
        description=(
            "Controls comment density, code complexity, and depth of the Farsi guide."
        ),
    )


# ── Tool 1: Quiz Generator ────────────────────────────────────────────────────

@tool(args_schema=QuizGeneratorInput)
def quiz_generator_tool(topic: str, student_level: str = "beginner") -> str:
    """
    Generate a structured, Farsi-language multiple-choice quiz on any programming topic.

    WHEN TO CALL
    ────────────
    • Student explicitly requests a quiz, test, or practice questions.
    • Student says: "آزمون بده", "سوال بده", "quiz بساز", "امتحانم کن".
    • After completing a topic explanation to verify understanding.
    • At a learning roadmap checkpoint.

    WHAT IT RETURNS
    ───────────────
    A JSON string with Farsi questions/choices only. Correct answers are kept
    in a separate `answer_key` block for UI grading — never repeat them in prose.

        {
          "topic": "<topic>",
          "student_level": "beginner|intermediate|advanced",
          "level_label": "مبتدی|متوسط|پیشرفته",
          "questions": [
            {
              "id": 1,
              "question": "<Farsi question>",
              "choices": {"الف": "...", "ب": "...", "ج": "...", "د": "..."}
            }
          ],
          "answer_key": [
            {"id": 1, "correct_answer": "الف", "explanation": "<Farsi explanation>"}
          ]
        }

    After calling this tool, paste the JSON verbatim in your reply.
    Do NOT write correct answers or explanations in your own Farsi text.

    PARAMETERS
    ──────────
    topic         : Programming topic (English or Farsi)
    student_level : "beginner" | "intermediate" | "advanced"
    """
    level_label = _LEVEL_LABELS.get(student_level, "مبتدی")
    guidance = _LEVEL_QUIZ_GUIDANCE.get(student_level, _LEVEL_QUIZ_GUIDANCE["beginner"])

    system = SystemMessage(content=(
        "شما یک طراح آزمون تخصصی برنامه‌نویسی هستید. "
        "خروجی شما باید دقیقاً یک JSON معتبر و بدون هیچ متن اضافی باشد. "
        "پاسخ صحیح و توضیح هر سوال را فقط در فیلدهای correct_answer و explanation بنویس؛ "
        "این فیلدها بعداً از متن دانش‌آموز جدا می‌شوند."
    ))

    prompt = f"""
یک آزمون ۳ سوالی چهارگزینه‌ای برای موضوع «{topic}» در سطح {level_label} بساز.

دستورالعمل سطح {level_label}:
{guidance}

قوانین:
- تمام سوالات، گزینه‌ها و توضیحات باید به فارسی باشند
- کلیدهای گزینه‌ها باید دقیقاً: الف، ب، ج، د باشند
- correct_answer باید یکی از: الف، ب، ج، د باشد
- explanation فقط دلیل پاسخ صحیح را توضیح دهد (برای نمایش بعد از ثبت آزمون)

فقط این JSON را برگردان:
{{
  "topic": "{topic}",
  "student_level": "{student_level}",
  "level_label": "{level_label}",
  "questions": [
    {{
      "id": 1,
      "question": "سوال اول به فارسی",
      "choices": {{"الف": "...", "ب": "...", "ج": "...", "د": "..."}},
      "correct_answer": "الف",
      "explanation": "توضیح فارسی"
    }},
    {{...سوال ۲...}},
    {{...سوال ۳...}}
  ]
}}
""".strip()

    try:
        response = _get_edu_llm().invoke([system, HumanMessage(content=prompt)])
        raw = _strip_fenced_json(str(response.content))
        parsed = QuizOutput(**json.loads(raw))
        payload = _build_quiz_agent_payload(parsed)
        return payload.model_dump_json(ensure_ascii=False, indent=2)
    except Exception as exc:  # noqa: BLE001
        fallback = _build_quiz_agent_payload(
            QuizOutput(
                topic=topic,
                student_level=student_level,
                level_label=level_label,
                questions=[
                    QuizQuestion(
                        id=1,
                        question=f"خطا در تولید آزمون: {exc}",
                        choices={"الف": "—", "ب": "—", "ج": "—", "د": "—"},
                        correct_answer="الف",
                        explanation="لطفاً دوباره تلاش کنید.",
                    )
                ],
            )
        )
        return fallback.model_dump_json(ensure_ascii=False, indent=2)


# ── Tool 2: Code Generator ────────────────────────────────────────────────────

@tool(args_schema=CodeGeneratorInput)
def code_generator_tool(
    prompt: str,
    language: str = "python",
    student_level: str = "beginner",
) -> str:
    """
    Generate production-ready code with a comprehensive Farsi educational guide.

    WHEN TO CALL
    ────────────
    • Student asks for a code example, implementation, snippet, or template.
    • Student says: "کد بنویس", "مثال بزن", "پیاده‌سازی کن", "show me the code".
    • Student needs a starter template for a framework (FastAPI, Next.js, etc.).
    • A concept needs to be illustrated with working, runnable code.

    WHAT IT RETURNS
    ───────────────
    Markdown string with three sections (all guide text in Farsi):

        ## راهنمای آموزشی: <topic>
        <3–5 Farsi paragraphs: concept explanation, use case, key points>

        ```<language>
        # فارسی کامنت‌ها در سراسر کد
        <production-ready code>
        ```

        ### نکات مهم و best practice‌ها:
        <Farsi bullet list: pitfalls, optimisations, next steps>

    Comment density adapts to student_level:
    • beginner     — every line commented in Farsi, simple Farsi analogies in guide
    • intermediate — key blocks commented, architecture decisions explained
    • advanced     — non-obvious logic only, deep internals and trade-offs in guide

    PARAMETERS
    ──────────
    prompt        : Description of the code to generate
    language      : Target language (python, typescript, javascript, go, rust, sql…)
    student_level : "beginner" | "intermediate" | "advanced"
    """
    level_label = _LEVEL_LABELS.get(student_level, "مبتدی")
    guidance = _LEVEL_CODE_GUIDANCE.get(student_level, _LEVEL_CODE_GUIDANCE["beginner"])

    system = SystemMessage(content=(
        f"شما یک مدرس ارشد برنامه‌نویسی هستید که کد آموزشی با راهنمای فارسی می‌نویسد. "
        f"سطح دانش‌آموز: {level_label}. "
        "خروجی شما باید دقیقاً در قالب Markdown مشخص‌شده باشد."
    ))

    user_prompt = f"""
کد زیر را بنویس و راهنمای آموزشی فارسی ارائه بده:

درخواست: {prompt}
زبان: {language}
سطح: {level_label}

دستورالعمل کامنت‌نویسی برای سطح {level_label}:
{guidance}

قوانین لازم‌الاجرا:
- تمام کامنت‌های کد باید به فارسی باشند (کامنت انگلیسی مجاز نیست)
- کد باید قابل اجرا و production-ready باشد
- از placeholder بی‌معنی استفاده نکن

قالب خروجی دقیق:

## راهنمای آموزشی: {prompt}

[توضیح مفهوم، کاربرد و نکات کلیدی به فارسی در ۳ تا ۵ پاراگراف]

```{language}
[کد کامل با کامنت‌های فارسی]
```

### نکات مهم و best practice‌ها:

[لیست نکات، اشتباهات رایج و گام‌های بعدی به فارسی]
""".strip()

    try:
        response = _get_edu_llm().invoke([system, HumanMessage(content=user_prompt)])
        return str(response.content).strip()
    except Exception as exc:  # noqa: BLE001
        return (
            f"## خطا در تولید کد\n\n"
            f"در تولید کد برای «{prompt}» خطایی رخ داد:\n\n"
            f"```\n{exc}\n```\n\n"
            "لطفاً دوباره تلاش کنید."
        )
