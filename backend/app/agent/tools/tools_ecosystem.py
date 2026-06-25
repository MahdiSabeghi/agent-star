"""
Ecosystem tools: GitHub code review, learning roadmap, and Farsi web-search.

Tools exported
──────────────
• github_review_tool     — fetches a public repo via GitHub REST API, analyses
                           code quality and architecture, returns Farsi feedback
• learning_roadmap_tool  — generates a milestone-driven Farsi learning roadmap
• web_search_farsi_tool  — Tavily search with LLM-powered Farsi summarisation
"""

from __future__ import annotations

import base64
import json
import os
import re
from typing import Literal

import requests as http
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field
from tavily import TavilyClient

from app.core.config import get_settings
from app.core.llm import create_chat_llm, get_tutor_model_name

# ── Shared lazy LLM (no tools bound) ─────────────────────────────────────────

_ECO_LLM = None


def _get_eco_llm():
    global _ECO_LLM
    if _ECO_LLM is None:
        _ECO_LLM = create_chat_llm(temperature=0.5, model=get_tutor_model_name())
    return _ECO_LLM


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 1 — GitHub Review
# ══════════════════════════════════════════════════════════════════════════════

# ── GitHub API helpers ────────────────────────────────────────────────────────

_GH_BASE = "https://api.github.com"

_KEY_FILES = {
    # dependency / project manifests
    "package.json", "pyproject.toml", "requirements.txt", "Cargo.toml",
    "go.mod", "pom.xml", "build.gradle",
    # infrastructure
    "Dockerfile", "docker-compose.yml", ".github/workflows",
    # entry points
    "main.py", "app.py", "server.py", "index.ts", "index.js",
    "src/main.ts", "src/index.ts", "src/app.ts",
    # config
    ".env.example", "tsconfig.json", "vite.config.ts", "next.config.ts",
    # docs
    "README.md", "README.rst",
}

_MAX_FILE_BYTES = 3_000     # chars per fetched file
_MAX_TREE_LINES = 120       # file-tree lines shown to the LLM
_MAX_FILES_FETCHED = 6      # content files fetched


def _gh_headers() -> dict[str, str]:
    token = os.getenv("GITHUB_TOKEN")
    h = {"Accept": "application/vnd.github.v3+json", "User-Agent": "tutor-agent/1.0"}
    if token:
        h["Authorization"] = f"Bearer {token}"
    return h


def _parse_github_url(url: str) -> tuple[str, str]:
    """Return (owner, repo) from any GitHub URL format."""
    clean = url.rstrip("/")
    match = re.search(r"github\.com[/:]([^/]+)/([^/\s]+?)(?:\.git)?(?:/.*)?$", clean)
    if not match:
        raise ValueError(f"Cannot parse GitHub URL: {url!r}")
    return match.group(1), match.group(2)


def _fetch_repo_snapshot(owner: str, repo: str) -> str:
    """
    Fetch repo metadata, file tree, and content of key files via GitHub REST API.
    Returns a compact text snapshot for LLM analysis (≤ ~8 000 chars total).
    """
    headers = _gh_headers()
    base = f"{_GH_BASE}/repos/{owner}/{repo}"

    # ── 1. Repository metadata ────────────────────────────────────────────────
    meta_resp = http.get(base, headers=headers, timeout=15)
    meta_resp.raise_for_status()
    meta = meta_resp.json()

    # ── 2. Default branch → HEAD SHA ─────────────────────────────────────────
    default_branch = meta.get("default_branch", "main")
    branch_resp = http.get(
        f"{base}/branches/{default_branch}", headers=headers, timeout=10
    )
    branch_resp.raise_for_status()
    head_sha = branch_resp.json()["commit"]["sha"]

    # ── 3. Recursive file tree ────────────────────────────────────────────────
    tree_resp = http.get(
        f"{base}/git/trees/{head_sha}?recursive=1", headers=headers, timeout=15
    )
    tree_resp.raise_for_status()
    tree_data = tree_resp.json()
    all_files = [
        node["path"]
        for node in tree_data.get("tree", [])
        if node.get("type") == "blob"
    ]
    tree_preview = "\n".join(all_files[:_MAX_TREE_LINES])
    if len(all_files) > _MAX_TREE_LINES:
        tree_preview += f"\n… و {len(all_files) - _MAX_TREE_LINES} فایل دیگر"

    # ── 4. Key file contents ──────────────────────────────────────────────────
    fetched_sections: list[str] = []
    fetched_count = 0

    for path in all_files:
        if fetched_count >= _MAX_FILES_FETCHED:
            break
        basename = path.split("/")[-1]
        if path not in _KEY_FILES and basename not in _KEY_FILES:
            continue

        file_resp = http.get(
            f"{base}/contents/{path}", headers=headers, timeout=10
        )
        if not file_resp.ok:
            continue

        file_json = file_resp.json()
        if file_json.get("encoding") == "base64":
            raw = base64.b64decode(file_json["content"]).decode("utf-8", errors="replace")
            content = raw[:_MAX_FILE_BYTES]
            if len(raw) > _MAX_FILE_BYTES:
                content += "\n… (بریده شد)"
            fetched_sections.append(f"### {path}\n```\n{content}\n```")
            fetched_count += 1

    key_contents = "\n\n".join(fetched_sections) if fetched_sections else "— فایل کلیدی یافت نشد —"

    return (
        f"مخزن: {meta.get('full_name', f'{owner}/{repo}')}\n"
        f"توضیح: {meta.get('description') or 'ندارد'}\n"
        f"زبان اصلی: {meta.get('language') or 'نامشخص'}\n"
        f"ستاره‌ها: {meta.get('stargazers_count', 0)}\n"
        f"موضوعات: {', '.join(meta.get('topics', [])) or 'ندارد'}\n\n"
        f"درخت فایل‌ها:\n{tree_preview}\n\n"
        f"محتوای فایل‌های کلیدی:\n{key_contents}"
    )


# ── Output schema ─────────────────────────────────────────────────────────────

class ReviewSection(BaseModel):
    title: str          # Farsi section heading
    rating: int         # 1–10
    findings: list[str]         # Farsi observations
    recommendations: list[str]  # Farsi improvements


class GitHubReviewOutput(BaseModel):
    repo_name: str
    overall_rating: int                 # 1–10
    executive_summary: str              # Farsi
    sections: list[ReviewSection]
    priority_improvements: list[str]    # top 3–5 Farsi action items
    positive_aspects: list[str]         # Farsi strengths


# ── Input schema ──────────────────────────────────────────────────────────────

class GitHubReviewInput(BaseModel):
    repo_url: str = Field(
        ...,
        description=(
            "Full GitHub repository URL. "
            "Examples: 'https://github.com/tiangolo/fastapi', "
            "'https://github.com/vercel/next.js'."
        ),
    )
    focus_area: str = Field(
        "general",
        description=(
            "Optional focus for the review. "
            "Examples: 'security', 'performance', 'architecture', "
            "'code quality', 'documentation', 'general' (default)."
        ),
    )


# ── Tool ──────────────────────────────────────────────────────────────────────

@tool(args_schema=GitHubReviewInput)
def github_review_tool(repo_url: str, focus_area: str = "general") -> str:
    """
    Fetch a public GitHub repository and deliver detailed Farsi architectural feedback.

    WHEN TO CALL
    ────────────
    • Student shares a GitHub URL and asks for feedback, review, or analysis.
    • Student says: "این ریپو رو بررسی کن", "کد من رو نگاه کن", "review this repo",
      "بازخورد بده", "ایرادهای کدم رو بگو".
    • Student wants to improve code quality, architecture, or learn from a project.

    WHAT IT RETURNS
    ───────────────
    A Markdown-formatted Farsi report covering:
    • خلاصه اجرایی (executive summary with overall rating /10)
    • بررسی کیفیت کد (code quality findings + recommendations)
    • بررسی معماری (architecture analysis)
    • امنیت و best practice‌ها (security and practices)
    • نقاط قوت (positive aspects)
    • اولویت‌های بهبود (top 3–5 prioritised action items)

    Requires the repository to be public. Optionally set GITHUB_TOKEN env var
    to increase API rate limits (5 000 req/hr vs 60 req/hr unauthenticated).

    PARAMETERS
    ──────────
    repo_url   : Full GitHub URL, e.g. "https://github.com/owner/repo"
    focus_area : Review lens — "general" | "security" | "performance" |
                 "architecture" | "code quality" | "documentation"
    """
    # ── Fetch snapshot ────────────────────────────────────────────────────────
    try:
        owner, repo = _parse_github_url(repo_url)
        snapshot = _fetch_repo_snapshot(owner, repo)
    except Exception as exc:  # noqa: BLE001
        return (
            f"## خطا در دسترسی به مخزن\n\n"
            f"امکان بارگذاری مخزن `{repo_url}` وجود نداشت:\n\n"
            f"```\n{exc}\n```\n\n"
            "اطمینان حاصل کنید مخزن عمومی است و URL صحیح است."
        )

    # ── LLM analysis ─────────────────────────────────────────────────────────
    focus_label = {
        "security": "امنیت",
        "performance": "عملکرد",
        "architecture": "معماری",
        "code quality": "کیفیت کد",
        "documentation": "مستندات",
    }.get(focus_area.lower(), "کلی")

    system = SystemMessage(content=(
        "شما یک معمار نرم‌افزار ارشد هستید که بازبینی کد را به فارسی ارائه می‌دهید. "
        "تحلیل شما باید دقیق، سازنده و کاملاً به فارسی باشد. "
        "خروجی را دقیقاً به صورت JSON معتبر بدون متن اضافی برگردانید."
    ))

    user_prompt = f"""
این مخزن GitHub را از دیدگاه «{focus_label}» بررسی کن:

{snapshot}

خروجی را دقیقاً در این قالب JSON برگردان (تمام متن‌ها به فارسی):
{{
  "repo_name": "{owner}/{repo}",
  "overall_rating": <عدد ۱ تا ۱۰>,
  "executive_summary": "<خلاصه ۲-۳ جمله‌ای به فارسی>",
  "sections": [
    {{
      "title": "کیفیت کد",
      "rating": <۱-۱۰>,
      "findings": ["<یافته ۱>", "<یافته ۲>", "<یافته ۳>"],
      "recommendations": ["<پیشنهاد ۱>", "<پیشنهاد ۲>"]
    }},
    {{
      "title": "معماری و ساختار",
      "rating": <۱-۱۰>,
      "findings": ["..."],
      "recommendations": ["..."]
    }},
    {{
      "title": "امنیت و best practice‌ها",
      "rating": <۱-۱۰>,
      "findings": ["..."],
      "recommendations": ["..."]
    }}
  ],
  "priority_improvements": [
    "<اولویت اول: ...>",
    "<اولویت دوم: ...>",
    "<اولویت سوم: ...>"
  ],
  "positive_aspects": [
    "<نقطه قوت ۱>",
    "<نقطه قوت ۲>"
  ]
}}
""".strip()

    try:
        response = _get_eco_llm().invoke([system, HumanMessage(content=user_prompt)])
        raw = str(response.content).strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        review = GitHubReviewOutput(**json.loads(raw))

        # ── Render as Markdown ────────────────────────────────────────────────
        stars = "★" * review.overall_rating + "☆" * (10 - review.overall_rating)
        lines: list[str] = [
            f"# بررسی مخزن: {review.repo_name}",
            f"**امتیاز کلی:** {stars} ({review.overall_rating}/۱۰)\n",
            f"## خلاصه اجرایی\n{review.executive_summary}\n",
        ]

        for sec in review.sections:
            sec_stars = "★" * sec.rating + "☆" * (10 - sec.rating)
            lines.append(f"## {sec.title} — {sec_stars} ({sec.rating}/۱۰)")
            lines.append("**یافته‌ها:**")
            lines.extend(f"- {f}" for f in sec.findings)
            lines.append("\n**پیشنهادهای بهبود:**")
            lines.extend(f"- {r}" for r in sec.recommendations)
            lines.append("")

        lines.append("## نقاط قوت")
        lines.extend(f"- {p}" for p in review.positive_aspects)

        lines.append("\n## اولویت‌های بهبود")
        for i, item in enumerate(review.priority_improvements, 1):
            lines.append(f"{i}. {item}")

        return "\n".join(lines)

    except Exception as exc:  # noqa: BLE001
        return (
            f"## خطا در تحلیل مخزن\n\n"
            f"اطلاعات مخزن دریافت شد اما تحلیل با خطا مواجه شد: {exc}\n\n"
            f"اطلاعات خام:\n```\n{snapshot[:500]}\n```"
        )


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 2 — Learning Roadmap
# ══════════════════════════════════════════════════════════════════════════════

class RoadmapMilestone(BaseModel):
    milestone_number: int
    week_range: str                 # Farsi, e.g. "هفته ۱ تا ۲"
    title: str                      # Farsi
    description: str                # Farsi
    topics: list[str]               # Farsi topic names
    practical_project: str          # Farsi mini-project description
    completion_check: str           # Farsi "you should now be able to…"


class RoadmapOutput(BaseModel):
    career_goal: str
    total_weeks: int
    level_label: str
    milestones: list[RoadmapMilestone]
    final_outcome: str              # Farsi — what the student achieves overall


class LearningRoadmapInput(BaseModel):
    career_goal: str = Field(
        ...,
        description=(
            "Target career path or skill goal. "
            "Examples: 'Backend Developer with FastAPI', 'DevOps Engineer', "
            "'Frontend Developer with React', 'Machine Learning Engineer', "
            "'Full Stack Developer', 'Mobile Developer with Flutter'."
        ),
    )
    student_level: Literal["beginner", "intermediate", "advanced"] = Field(
        "beginner",
        description=(
            "Current knowledge level. Determines starting point, pacing, "
            "and assumed prerequisites in the roadmap."
        ),
    )
    timeframe_weeks: int = Field(
        16,
        ge=4,
        le=52,
        description="Total roadmap duration in weeks (4–52). Default: 16.",
    )
    favorite_tech: list[str] = Field(
        default_factory=list,
        description=(
            "Technologies the student prefers or already knows. "
            "Used to personalise tool and framework choices in the roadmap. "
            "Examples: ['Python', 'React', 'PostgreSQL']."
        ),
    )


_LEVEL_LABELS_ECO: dict[str, str] = {
    "beginner": "مبتدی",
    "intermediate": "متوسط",
    "advanced": "پیشرفته",
}

_LEVEL_ROADMAP_PACING: dict[str, str] = {
    "beginner": (
        "از صفر شروع کن. اصول پایه را با گام‌های کوچک آموزش بده. "
        "هر مایلستون باید شامل یک پروژه کوچک عملی باشد تا اعتماد به نفس ایجاد شود."
    ),
    "intermediate": (
        "پایه‌های اولیه را کوتاه کن. روی معماری، الگوهای طراحی و پروژه‌های واقعی تمرکز کن. "
        "هر مایلستون باید دانش‌آموز را به کار با codebase‌های واقعی نزدیک کند."
    ),
    "advanced": (
        "مستقیم به مفاهیم پیشرفته برو. روی عمق فنی، بهینه‌سازی و مهارت‌های رهبری تمرکز کن. "
        "پروژه‌ها باید در مقیاس production باشند."
    ),
}


@tool(args_schema=LearningRoadmapInput)
def learning_roadmap_tool(
    career_goal: str,
    student_level: str = "beginner",
    timeframe_weeks: int = 16,
    favorite_tech: list[str] | None = None,
) -> str:
    """
    Generate a structured, milestone-driven Farsi learning roadmap for a career goal.

    WHEN TO CALL
    ────────────
    • Student asks how to become a specific type of developer or engineer.
    • Student says: "نقشه راه بده", "از کجا شروع کنم", "چطور ... یاد بگیرم",
      "roadmap برنامه‌نویسی", "برنامه یادگیری بساز".
    • After building_learning_roadmap is mentioned in conversation.
    • Student wants a structured plan for a technology or career transition.

    WHAT IT RETURNS
    ───────────────
    A JSON string with the following structure (all titles and descriptions in Farsi):

        {
          "career_goal": "<goal>",
          "total_weeks": <number>,
          "level_label": "مبتدی|متوسط|پیشرفته",
          "milestones": [
            {
              "milestone_number": 1,
              "week_range": "هفته ۱ تا ۲",
              "title": "عنوان مرحله به فارسی",
              "description": "توضیح کامل مرحله به فارسی",
              "topics": ["موضوع ۱", "موضوع ۲", "موضوع ۳"],
              "practical_project": "پروژه عملی این مرحله به فارسی",
              "completion_check": "بعد از این مرحله باید بتوانید... (به فارسی)"
            },
            ... (all milestones)
          ],
          "final_outcome": "در پایان این نقشه راه شما قادر خواهید بود... (به فارسی)"
        }

    The frontend renders this JSON as an interactive visual roadmap.
    Always return the raw JSON string — do NOT add prose around it.

    PARAMETERS
    ──────────
    career_goal      : Target career path or skill goal
    student_level    : "beginner" | "intermediate" | "advanced"
    timeframe_weeks  : Roadmap length in weeks (4–52, default 16)
    favorite_tech    : List of preferred technologies to personalise tool choices
    """
    level_label = _LEVEL_LABELS_ECO.get(student_level, "مبتدی")
    pacing = _LEVEL_ROADMAP_PACING.get(student_level, _LEVEL_ROADMAP_PACING["beginner"])
    tech_note = (
        f"فناوری‌های مورد علاقه دانش‌آموز: {', '.join(favorite_tech)}"
        if favorite_tech
        else "فناوری‌های مورد علاقه: مشخص نشده (از محبوب‌ترین ابزارها استفاده کن)"
    )

    # Calculate roughly how many milestones to create
    milestone_count = max(3, min(timeframe_weeks // 2, 8))

    system = SystemMessage(content=(
        "شما یک مشاور شغلی و برنامه‌ریز یادگیری متخصص هستید. "
        "نقشه راه یادگیری می‌سازید که کاملاً به فارسی، عملی و قابل اجرا باشد. "
        "خروجی شما باید دقیقاً یک JSON معتبر بدون متن اضافی باشد."
    ))

    user_prompt = f"""
یک نقشه راه یادگیری برای هدف زیر بساز:

هدف: {career_goal}
سطح فعلی: {level_label}
مدت زمان: {timeframe_weeks} هفته
تعداد مایلستون‌ها: {milestone_count}
{tech_note}

دستورالعمل سطح {level_label}:
{pacing}

قوانین:
- تمام عنوان‌ها، توضیحات، موضوعات و پروژه‌ها باید به فارسی باشند
- هر مایلستون باید یک پروژه عملی کوچک داشته باشد
- هفته‌ها را به فارسی بنویس (مثال: «هفته ۱ تا ۳»)
- completion_check باید با «پس از این مرحله می‌توانید...» شروع شود

دقیقاً این JSON را برگردان:
{{
  "career_goal": "{career_goal}",
  "total_weeks": {timeframe_weeks},
  "level_label": "{level_label}",
  "milestones": [
    {{
      "milestone_number": 1,
      "week_range": "هفته ۱ تا X",
      "title": "عنوان فارسی",
      "description": "توضیح کامل به فارسی",
      "topics": ["موضوع ۱", "موضوع ۲", "موضوع ۳"],
      "practical_project": "توضیح پروژه عملی به فارسی",
      "completion_check": "پس از این مرحله می‌توانید..."
    }}
    ... (ادامه برای {milestone_count} مایلستون)
  ],
  "final_outcome": "در پایان این نقشه راه شما قادر خواهید بود..."
}}
""".strip()

    try:
        response = _get_eco_llm().invoke([system, HumanMessage(content=user_prompt)])
        raw = str(response.content).strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()
        parsed = RoadmapOutput(**json.loads(raw))
        return parsed.model_dump_json(ensure_ascii=False, indent=2)
    except Exception as exc:  # noqa: BLE001
        return json.dumps(
            {
                "career_goal": career_goal,
                "error": f"خطا در تولید نقشه راه: {exc}",
                "total_weeks": timeframe_weeks,
                "level_label": level_label,
                "milestones": [],
                "final_outcome": "لطفاً دوباره تلاش کنید.",
            },
            ensure_ascii=False,
            indent=2,
        )


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 3 — Web Search with Farsi Summary
# ══════════════════════════════════════════════════════════════════════════════

class WebSearchFarsiInput(BaseModel):
    query: str = Field(
        ...,
        description=(
            "Technical search query in English or Farsi. "
            "Examples: 'best practices for FastAPI error handling 2025', "
            "'difference between useEffect and useLayoutEffect React', "
            "'Python asyncio vs threading performance comparison'."
        ),
    )
    result_count: int = Field(
        4,
        ge=1,
        le=8,
        description="Number of web results to fetch before summarisation (1–8).",
    )


@tool(args_schema=WebSearchFarsiInput)
def web_search_farsi_tool(query: str, result_count: int = 4) -> str:
    """
    Search the web via Tavily and return a comprehensive Farsi summary of results.

    WHEN TO CALL
    ────────────
    Use this tool as a FALLBACK when:
    • The question requires up-to-date information (library versions, changelogs,
      recent best practices, framework comparisons, new tools).
    • The agent lacks sufficient knowledge to answer confidently.
    • Student asks: "جدیدترین ...", "آخرین نسخه ...", "تفاوت ... و ...",
      "بهترین ابزار برای ...", "what's new in ...", "compare X vs Y".
    • The topic is time-sensitive (security advisories, deprecations, releases).

    DO NOT call this tool for:
    • Fundamental concepts that don't change (what is a loop, what is OOP).
    • Questions already answered within the current conversation.
    • Code generation requests (use code_generator_tool instead).

    WHAT IT RETURNS
    ───────────────
    A Markdown Farsi summary:

        ## نتایج جستجو: <query>

        ### خلاصه کلی
        <2–3 Farsi paragraphs synthesising all results>

        ### منابع
        - [عنوان فارسی](URL): خلاصه فارسی
        - ...

    PARAMETERS
    ──────────
    query        : Search query (English or Farsi)
    result_count : How many web pages to fetch (default 4)
    """
    settings = get_settings()

    if not settings.tavily_api_key:
        return (
            "## خطا: کلید Tavily تنظیم نشده\n\n"
            "برای جستجوی وب، مقدار `TAVILY_API_KEY` را در فایل `backend/.env` تنظیم کنید."
        )

    # ── 1. Fetch raw results from Tavily ──────────────────────────────────────
    try:
        client = TavilyClient(api_key=settings.tavily_api_key)
        response = client.search(
            query=query,
            max_results=result_count,
            include_answer=True,
            search_depth="advanced",
        )
    except Exception as exc:  # noqa: BLE001
        return f"## خطا در جستجو\n\nجستجو با خطا مواجه شد: {exc}"

    results = response.get("results", [])
    tavily_answer = response.get("answer", "")

    if not results:
        return (
            f"## نتیجه‌ای برای «{query}» یافت نشد\n\n"
            "لطفاً کوئری خود را تغییر دهید یا موضوع را به فارسی توضیح دهید."
        )

    # ── 2. Build context for LLM summarisation ────────────────────────────────
    results_text = ""
    if tavily_answer:
        results_text += f"خلاصه Tavily: {tavily_answer}\n\n"

    for i, item in enumerate(results, 1):
        title = item.get("title", "بدون عنوان")
        url = item.get("url", "")
        content = item.get("content", "")[:800]
        results_text += f"منبع {i}: {title}\nURL: {url}\nمحتوا: {content}\n\n"

    # ── 3. LLM Farsi summarisation ────────────────────────────────────────────
    system = SystemMessage(content=(
        "شما یک دستیار پژوهشی هستید که نتایج جستجوی وب را به فارسی خلاصه می‌کنید. "
        "خلاصه باید دقیق، آموزنده و کاملاً به فارسی باشد."
    ))

    summary_prompt = f"""
نتایج جستجو برای «{query}» را به فارسی خلاصه کن:

{results_text}

قالب خروجی:

## نتایج جستجو: {query}

### خلاصه کلی
[۲ تا ۳ پاراگراف فارسی که اطلاعات تمام منابع را ترکیب می‌کند و نکات کلیدی را برجسته می‌سازد]

### منابع
[برای هر منبع یک خط: عنوان فارسی و یک جمله خلاصه به فارسی + URL]
""".strip()

    try:
        summary_response = _get_eco_llm().invoke([system, HumanMessage(content=summary_prompt)])
        return str(summary_response.content).strip()
    except Exception as exc:  # noqa: BLE001
        # Graceful fallback: return raw results if LLM summarisation fails
        lines = [f"## نتایج جستجو: {query}\n"]
        for item in results:
            lines.append(f"- **{item.get('title', '—')}**: {item.get('content', '')[:200]}")
            lines.append(f"  {item.get('url', '')}")
        lines.append(f"\n_(خطا در خلاصه‌سازی: {exc})_")
        return "\n".join(lines)
