"""
Bonus tools: YouTube educational video search and Context7 live documentation fetcher.

Tools exported
──────────────
• youtube_tool           — searches YouTube Data API v3 for programming tutorials,
                           prefers Persian-language content, returns Farsi descriptions
• context7_docs_tool     — resolves a library name via Context7's REST API, fetches
                           up-to-date raw documentation, and summarises it in Farsi

Context7 API (no auth required for public libraries)
────────────────────────────────────────────────────
  Search : GET https://context7.com/api/v1/search?query={library}
  Docs   : GET https://context7.com/api/v1/{libraryId}?tokens={n}&topic={topic}
  Docs response content-type: text/plain (Markdown)

YouTube Data API v3 (requires YOUTUBE_API_KEY in .env)
───────────────────────────────────────────────────────
  Search : GET https://www.googleapis.com/youtube/v3/search
  Details: GET https://www.googleapis.com/youtube/v3/videos   (durations)
"""

from __future__ import annotations

import os
import re
from typing import Literal

import httpx
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from app.core.llm import create_chat_llm, get_tutor_model_name

# ── Shared lazy LLM ───────────────────────────────────────────────────────────

_BONUS_LLM = None


def _get_llm():
    global _BONUS_LLM
    if _BONUS_LLM is None:
        _BONUS_LLM = create_chat_llm(temperature=0.5, model=get_tutor_model_name())
    return _BONUS_LLM


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 1 — YouTube Search
# ══════════════════════════════════════════════════════════════════════════════

_YT_SEARCH_URL = "https://www.googleapis.com/youtube/v3/search"
_YT_VIDEOS_URL = "https://www.googleapis.com/youtube/v3/videos"

# ISO 8601 duration → human label
_ISO_DUR_RE = re.compile(r"PT(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?")


def _parse_iso_duration(iso: str) -> str:
    m = _ISO_DUR_RE.match(iso)
    if not m:
        return ""
    h, mi, s = (int(x or 0) for x in m.groups())
    if h:
        return f"{h}:{mi:02d}:{s:02d}"
    return f"{mi}:{s:02d}"


def _yt_search(
    api_key: str,
    query: str,
    lang: str,
    max_results: int,
) -> list[dict]:
    """Single YouTube search call; returns raw snippet items."""
    params = {
        "key": api_key,
        "q": query,
        "part": "snippet",
        "type": "video",
        "maxResults": max_results,
        "relevanceLanguage": lang,
        "videoCategoryId": "27",    # Education category
        "safeSearch": "moderate",
        "order": "relevance",
    }
    r = httpx.get(_YT_SEARCH_URL, params=params, timeout=15)
    r.raise_for_status()
    return r.json().get("items", [])


def _yt_durations(api_key: str, video_ids: list[str]) -> dict[str, str]:
    """Fetch human-readable durations for a list of video IDs."""
    if not video_ids:
        return {}
    params = {
        "key": api_key,
        "id": ",".join(video_ids),
        "part": "contentDetails",
    }
    r = httpx.get(_YT_VIDEOS_URL, params=params, timeout=10)
    if not r.is_success:
        return {}
    return {
        item["id"]: _parse_iso_duration(
            item["contentDetails"].get("duration", "")
        )
        for item in r.json().get("items", [])
    }


# ── Pydantic output models ────────────────────────────────────────────────────

class YouTubeVideoResult(BaseModel):
    title: str
    channel: str
    url: str
    duration: str | None = None
    farsi_summary: str


class YouTubeSearchOutput(BaseModel):
    query: str
    searched_in_farsi_first: bool
    farsi_intro: str
    results: list[YouTubeVideoResult]


# ── Input schema ──────────────────────────────────────────────────────────────

class YouTubeInput(BaseModel):
    query: str = Field(
        ...,
        description=(
            "Programming topic or technology to search for on YouTube. "
            "Examples: 'Python decorators tutorial', 'React hooks', "
            "'FastAPI REST API', 'LangChain agent'."
        ),
    )
    max_results: int = Field(
        4,
        ge=1,
        le=8,
        description="Maximum number of video results to return (1–8, default 4).",
    )
    prefer_farsi: bool = Field(
        True,
        description=(
            "If True (default), first searches for Persian-language tutorials. "
            "If no Persian results are found, automatically falls back to English."
        ),
    )


# ── Tool ──────────────────────────────────────────────────────────────────────

@tool(args_schema=YouTubeInput)
def youtube_tool(
    query: str,
    max_results: int = 4,
    prefer_farsi: bool = True,
) -> str:
    """
    Search YouTube Data API v3 for programming tutorial videos with Farsi descriptions.

    WHEN TO CALL
    ────────────
    • Student asks for video tutorials, lessons, or YouTube resources.
    • Student says: "ویدیو آموزشی بده", "یوتیوب بگرد", "آموزش ویدیویی",
      "find me a YouTube tutorial", "show me a video about X".
    • Supplementing a text explanation with visual learning material.
    • Student is following a roadmap milestone and wants video resources.

    WHAT IT RETURNS
    ───────────────
    A Markdown-formatted Farsi report:

        ## ویدیوهای آموزشی: <query>
        <intro paragraph explaining what was found and in which language>

        ### ۱. <video title>
        - **کانال:** <channel name>
        - **لینک:** https://www.youtube.com/watch?v=...
        - **مدت:** <duration>
        - **خلاصه:** <2–3 Farsi sentences describing the video content>

        ... (up to max_results videos)

    Search strategy:
    1. If prefer_farsi=True, first searches with "آموزش" prefix + `relevanceLanguage=fa`.
    2. If fewer than 2 results found in Persian, automatically retries in English.
    3. Each video gets an LLM-generated Farsi summary based on title and description.

    Requires YOUTUBE_API_KEY env var. Returns a Farsi error message if missing.

    PARAMETERS
    ──────────
    query        : Programming topic to search
    max_results  : Number of videos to return (1–8)
    prefer_farsi : Search for Persian tutorials first (default True)
    """
    api_key = os.getenv("YOUTUBE_API_KEY", "")
    if not api_key:
        return (
            "## خطا: کلید YouTube API تنظیم نشده\n\n"
            "برای جستجوی ویدیو، مقدار `YOUTUBE_API_KEY` را در فایل `backend/.env` تنظیم کنید.\n\n"
            "**راهنما:** یک کلید رایگان از [Google Cloud Console]"
            "(https://console.cloud.google.com/) بسازید و YouTube Data API v3 را فعال کنید."
        )

    items: list[dict] = []
    searched_in_farsi = False

    # ── 1. Try Farsi first ────────────────────────────────────────────────────
    if prefer_farsi:
        farsi_query = f"آموزش {query}"
        try:
            items = _yt_search(api_key, farsi_query, lang="fa", max_results=max_results)
            searched_in_farsi = bool(items)
        except Exception:  # noqa: BLE001
            items = []

    # ── 2. Fall back to English ───────────────────────────────────────────────
    if len(items) < 2:
        try:
            eng_query = f"{query} tutorial programming"
            items = _yt_search(api_key, eng_query, lang="en", max_results=max_results)
            searched_in_farsi = False
        except Exception as exc:  # noqa: BLE001
            return f"## خطا در جستجوی YouTube\n\nجستجو با خطا مواجه شد: {exc}"

    if not items:
        return (
            f"## ویدیویی برای «{query}» یافت نشد\n\n"
            "لطفاً کوئری خود را تغییر دهید."
        )

    # ── 3. Fetch durations ────────────────────────────────────────────────────
    video_ids = [
        item["id"]["videoId"]
        for item in items
        if item.get("id", {}).get("videoId")
    ]
    durations = _yt_durations(api_key, video_ids)

    # ── 4. Build data for LLM summarisation ──────────────────────────────────
    videos_text = ""
    for i, item in enumerate(items, 1):
        vid_id = item.get("id", {}).get("videoId", "")
        snippet = item.get("snippet", {})
        title = snippet.get("title", "بدون عنوان")
        channel = snippet.get("channelTitle", "نامشخص")
        description = snippet.get("description", "")[:400]
        duration = durations.get(vid_id, "")
        url = f"https://www.youtube.com/watch?v={vid_id}" if vid_id else ""
        videos_text += (
            f"ویدیو {i}: {title}\n"
            f"کانال: {channel}\n"
            f"URL: {url}\n"
            f"مدت: {duration}\n"
            f"توضیح اولیه: {description}\n\n"
        )

    # ── 5. LLM: Farsi summaries + intro ──────────────────────────────────────
    lang_label = "فارسی" if searched_in_farsi else "انگلیسی"
    system = SystemMessage(content=(
        "شما یک دستیار آموزشی هستید که ویدیوهای یوتیوب را به فارسی معرفی می‌کنید. "
        "خروجی شما باید کاملاً به فارسی و در قالب Markdown باشد."
    ))
    prompt = f"""
برای جستجوی «{query}» این ویدیوهای {lang_label} پیدا شدند:

{videos_text}

لطفاً خروجی زیر را به فارسی بنویس:

## ویدیوهای آموزشی: {query}

[یک پاراگراف مقدمه: چه چیزی پیدا شد، به چه زبانی، و چرا مفید است]

### ۱. [عنوان فارسی یا ترجمه عنوان]
- **کانال:** [نام کانال]
- **لینک:** [URL کامل]
- **مدت:** [مدت ویدیو]
- **خلاصه:** [۲ تا ۳ جمله فارسی: این ویدیو چه چیزی آموزش می‌دهد و برای چه سطحی مناسب است]

(برای همه {len(items)} ویدیو این ساختار را تکرار کن)
""".strip()

    try:
        response = _get_llm().invoke([system, HumanMessage(content=prompt)])
        return str(response.content).strip()
    except Exception as exc:  # noqa: BLE001
        # Graceful fallback: raw list
        lines = [f"## ویدیوهای آموزشی: {query}\n"]
        for item in items:
            vid_id = item.get("id", {}).get("videoId", "")
            s = item.get("snippet", {})
            lines.append(f"- **{s.get('title','—')}** — {s.get('channelTitle','')}")
            lines.append(f"  https://www.youtube.com/watch?v={vid_id}\n")
        lines.append(f"\n_(خطا در خلاصه‌سازی: {exc})_")
        return "\n".join(lines)


# ══════════════════════════════════════════════════════════════════════════════
# TOOL 2 — Context7 Live Documentation
# ══════════════════════════════════════════════════════════════════════════════

_C7_BASE = "https://context7.com/api/v1"
_C7_MAX_TOKENS = 3000       # docs tokens to fetch per call
_C7_TIMEOUT = 20            # seconds


# ── Helpers ───────────────────────────────────────────────────────────────────

def _c7_resolve(library: str) -> tuple[str, str, str]:
    """
    Query Context7 search to find the best-matching library.

    Returns (library_id, title, description).
    Raises ValueError if no results found.
    """
    r = httpx.get(
        f"{_C7_BASE}/search",
        params={"query": library},
        timeout=_C7_TIMEOUT,
    )
    r.raise_for_status()
    results = r.json().get("results", [])
    if not results:
        raise ValueError(f"Context7 returned no libraries for '{library}'")

    # Pick the highest-scored verified result
    best = max(
        (item for item in results if item.get("state") == "finalized"),
        key=lambda x: x.get("score", 0),
        default=results[0],
    )
    return (
        best["id"],
        best.get("title", library),
        best.get("description", ""),
    )


def _c7_fetch_docs(library_id: str, topic: str | None) -> str:
    """
    Fetch Markdown documentation from Context7 for a resolved library_id.
    Returns plain-text Markdown content.
    """
    params: dict = {"tokens": _C7_MAX_TOKENS}
    if topic:
        params["topic"] = topic

    # library_id looks like "/websites/langchain" — strip leading slash for URL path
    path = library_id.lstrip("/")
    r = httpx.get(
        f"{_C7_BASE}/{path}",
        params=params,
        timeout=_C7_TIMEOUT,
    )
    r.raise_for_status()
    # Context7 docs endpoint returns text/plain Markdown
    content = r.text.strip()
    if not content:
        raise ValueError(f"Context7 returned empty documentation for '{library_id}'")
    return content


# ── Pydantic output model ─────────────────────────────────────────────────────

class DocsSection(BaseModel):
    heading: str            # Farsi section heading
    farsi_summary: str      # Farsi explanation of this section


class Context7DocsOutput(BaseModel):
    library_name: str
    library_id: str
    topic: str | None
    farsi_overview: str         # 2–3 Farsi paragraph summary of the whole doc
    sections: list[DocsSection] # per-section Farsi summaries
    official_description: str   # original English description from Context7
    last_updated: str | None


# ── Input schema ──────────────────────────────────────────────────────────────

class Context7DocsInput(BaseModel):
    library: str = Field(
        ...,
        description=(
            "Name of the framework or library to fetch documentation for. "
            "Examples: 'LangChain', 'Next.js', 'FastAPI', 'LangGraph', "
            "'React', 'Tailwind CSS', 'Pydantic', 'SQLAlchemy', 'Prisma'."
        ),
    )
    topic: str | None = Field(
        None,
        description=(
            "Optional specific topic within the docs to focus on. "
            "Examples: 'getting started', 'agents', 'streaming', "
            "'authentication', 'routing', 'hooks'. "
            "Leave None for a general overview."
        ),
    )


# ── Tool ──────────────────────────────────────────────────────────────────────

@tool(args_schema=Context7DocsInput)
def context7_docs_tool(library: str, topic: str | None = None) -> str:
    """
    Fetch live, up-to-date documentation for any framework via Context7 and
    deliver a structured Farsi summary.

    WHEN TO CALL
    ────────────
    • Student asks about the latest API, syntax, or features of a framework.
    • Student says: "مستندات ... رو بگو", "آخرین API ...", "داکیومنت بده",
      "how does X work in version Y", "what's the latest way to do Z in LangChain".
    • The question is about a specific framework feature that may have changed
      in a recent version (agents, hooks, routing, auth, etc.).
    • Before writing code that targets a specific library, to ensure accuracy.

    PREFER THIS TOOL OVER web_search_farsi_tool when the question is clearly
    about a specific framework's official API or concepts — Context7 has higher
    trust scores and curated official documentation.

    WHAT IT RETURNS
    ───────────────
    A Markdown Farsi report:

        # مستندات: <library> — <topic>
        **شناسه Context7:** <library_id>

        ## خلاصه کلی
        <2–3 Farsi paragraphs: what the library is, its purpose, key concepts>

        ## بخش‌های اصلی مستندات
        ### <Farsi heading 1>
        <Farsi explanation>
        ...

        ## توضیح رسمی (انگلیسی)
        <original English description from Context7>

    PARAMETERS
    ──────────
    library : Framework/library name (English preferred for best resolution)
    topic   : Optional specific doc section (e.g. "agents", "routing", "hooks")
    """
    # ── 1. Resolve library → library_id ──────────────────────────────────────
    try:
        library_id, resolved_title, official_desc = _c7_resolve(library)
    except Exception as exc:  # noqa: BLE001
        return (
            f"## خطا در جستجوی مستندات\n\n"
            f"Context7 نتوانست کتابخانه «{library}» را پیدا کند: {exc}\n\n"
            "لطفاً نام دقیق‌تری بدهید (مثلاً 'LangChain', 'Next.js', 'FastAPI')."
        )

    # ── 2. Fetch raw documentation ────────────────────────────────────────────
    try:
        raw_docs = _c7_fetch_docs(library_id, topic)
    except Exception as exc:  # noqa: BLE001
        return (
            f"## خطا در دریافت مستندات\n\n"
            f"کتابخانه پیدا شد (`{library_id}`) اما مستندات قابل دریافت نبود: {exc}"
        )

    # ── 3. LLM: translate and structure in Farsi ──────────────────────────────
    topic_label = f"موضوع: {topic}" if topic else "نمای کلی"

    system = SystemMessage(content=(
        "شما یک مترجم و خلاصه‌ساز فنی هستید که مستندات انگلیسی را به فارسی تخصصی "
        "ترجمه و ساختاردهی می‌کنید. اصطلاحات فنی را به انگلیسی حفظ کن اما توضیحات "
        "را کاملاً به فارسی بنویس. خروجی باید Markdown معتبر باشد."
    ))

    prompt = f"""
مستندات زیر از Context7 برای «{resolved_title}» ({topic_label}) دریافت شده است:

توضیح رسمی: {official_desc}

محتوای مستندات:
{raw_docs[:4000]}

لطفاً یک گزارش Markdown فارسی کامل بنویس:

# مستندات: {resolved_title}{f' — {topic}' if topic else ''}
**شناسه Context7:** `{library_id}`

## خلاصه کلی
[۲ تا ۳ پاراگراف فارسی: این کتابخانه چیست، چه کاری می‌کند، و چرا مهم است]

## بخش‌های اصلی مستندات
[برای هر بخش مهم در مستندات یک زیربخش فارسی بنویس با عنوان و توضیح]

## نکات کلیدی برای توسعه‌دهنده
[۳ تا ۵ نکته مهم برای استفاده صحیح از این کتابخانه به فارسی]

## توضیح رسمی (انگلیسی)
{official_desc}
""".strip()

    try:
        response = _get_llm().invoke([system, HumanMessage(content=prompt)])
        return str(response.content).strip()
    except Exception as exc:  # noqa: BLE001
        # Graceful fallback: return raw doc with error note
        return (
            f"# مستندات: {resolved_title}\n\n"
            f"**شناسه Context7:** `{library_id}`\n\n"
            f"_(خطا در ترجمه فارسی: {exc}. مستندات خام زیر ارائه می‌شود)_\n\n"
            f"{raw_docs[:2000]}"
        )
