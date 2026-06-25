# 🎓 Intelligent Programming Tutor Assistant (دستیار هوشمند آموزش برنامه‌نویسی)

> A full-stack, Farsi-first AI tutoring system powered by LangGraph multi-agent workflows, FastAPI Server-Sent Events streaming, and a Next.js 15 RTL chat interface.

[![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.138-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LangGraph](https://img.shields.io/badge/LangGraph-1.2-FF6B35)](https://langchain-ai.github.io/langgraph/)
[![Next.js](https://img.shields.io/badge/Next.js-15-black?logo=nextdotjs)](https://nextjs.org)
[![Tests](https://img.shields.io/badge/tests-124%20passed-22c55e)](backend/tests/)
[![License](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Tech Stack](#2-tech-stack)
3. [Architecture](#3-architecture)
   - [Graph Topology](#graph-topology)
   - [Execution Middlewares](#execution-middlewares)
   - [Tool Inventory](#tool-inventory)
   - [Frontend Pipeline](#frontend-pipeline)
4. [Repository Structure](#4-repository-structure)
5. [Setup & Running](#5-setup--running)
   - [Backend](#backend-python--fastapi)
   - [Frontend](#frontend-nextjs)
   - [Environment Variables Reference](#environment-variables-reference)
6. [LangSmith Observability](#6-langsmith-observability)
7. [Testing](#7-testing)
8. [Evaluation Highlights](#8-evaluation-highlights)

---

## 1. Project Overview

This project is a bilingual (Farsi/English) programming tutor assistant that communicates **exclusively in Persian (Farsi)**. It is built as a production-grade monorepo with:

- A **stateful LangGraph agent** that persists conversation history across turns using `InMemorySaver`, adapts its explanation depth to the student's registered level, and autonomously selects from 7 specialised tools.
- A **FastAPI streaming backend** that converts LangGraph event streams into Server-Sent Events with UTF-8 safe Persian text delivery.
- A **Next.js 15 chat interface** with full RTL layout (Vazirmatn font, `dir="rtl"`, `lang="fa"`) that dynamically renders structured quiz forms and roadmap timelines from streamed JSON payloads.

**Key differentiators:**
- Persian text is never ASCII-escaped (`ensure_ascii=False` throughout the full stack).
- Three-layer adaptive Farsi system prompt (identity → tool inventory → level-specific guidance).
- Multi-byte UTF-8 stream safety: `TextDecoder({ stream: true })` + explicit flush guard in the Next.js proxy.
- 124 backend tests covering schemas, state, middleware, tools, SSE encoding, and the streaming endpoint.

---

## 2. Tech Stack

### Backend

| Layer | Technology | Version |
|---|---|---|
| Language | Python | 3.12 |
| Package manager | `uv` | latest |
| Web framework | FastAPI + Uvicorn | 0.138 / 0.49 |
| Agent framework | LangGraph | 1.2.6 |
| LLM integration | LangChain + `init_chat_model` | 1.3 |
| LLM providers | OpenAI GPT-4o / Anthropic Claude 3.5 Sonnet | — |
| Web search | Tavily Python SDK | 0.7 |
| Data validation | Pydantic v2 | 2.13 |
| HTTP client | `httpx` + `requests` | — |
| Persistence | LangGraph `InMemorySaver` | — |
| Observability | LangSmith tracing v2 | — |
| Testing | pytest 9 + pytest-asyncio | — |

### Frontend

| Layer | Technology | Version |
|---|---|---|
| Framework | Next.js App Router | 15 |
| Styling | Tailwind CSS | v3 |
| Language | TypeScript | 5 |
| AI streaming | Vercel AI SDK (`@ai-sdk/react`, `ai`) | v4 |
| Persian font | Vazirmatn variable font (Google Fonts) | — |
| RTL support | `dir="rtl"` + `lang="fa"` on `<html>` | — |

---

## 3. Architecture

### Graph Topology

```
POST /api/chat (FastAPI)
        │
        ▼
 ┌──────────────────┐
 │  TutorState      │  Pydantic schema — messages, student_level,
 │  (InMemorySaver) │  favorite_tech, active_roadmap, explored_topics,
 └─────────┬────────┘  system_prompt, conversation_summary
           │
           ▼
     ┌─────────────────────┐
     │  level_middleware   │  Middleware 1 — reads student_level,
     │  (Node 1)           │  assembles 3-layer Farsi system prompt,
     └──────────┬──────────┘  writes to state.system_prompt
                │ conditional edge
       ┌────────┴────────┐
       │                 │
  msgs ≥ 14         msgs < 14
       │                 │
       ▼                 │
 ┌─────────────────┐     │
 │ summarize_hist  │     │  Middleware 2 — compresses old history
 │ (Node 2)        │     │  into Farsi summary via lightweight LLM,
 └────────┬────────┘     │  removes old messages with RemoveMessage
          └──────────────┘
                │
                ▼
         ┌─────────────┐
         │ call_model  │  Core LLM (GPT-4o / Claude 3.5 Sonnet)
         │  (Node 3)   │  with all 7 tools bound via bind_tools()
         └──────┬──────┘  + trim_messages context window guard
                │ conditional edge
       ┌─────────┴─────────┐
  tool_calls          no tool_calls
       │                   │
       ▼                   ▼
  ┌─────────┐            END
  │  tools  │  Middleware 3 — LangGraph ToolNode executes
  │ (Node 4)│  the selected tool, appends ToolMessage
  └────┬────┘
       │
       └──────► call_model  (loop until no more tool calls)
```

### Execution Middlewares

The agent graph contains **three middleware nodes** that intercept and transform execution before the LLM sees the conversation:

---

#### Middleware 1 — Student Level Middleware
**File:** `backend/app/middleware/level_middleware.py`

Runs as the first node after `START`. Reads `state.student_level` and calls `build_system_prompt()` to assemble a **three-layer Farsi system prompt**:

```
Layer 1 — CORE_SYSTEM_PROMPT
  Canonical identity: "You are a professional, friendly, and expert programming tutor..."
  Five non-negotiable Persian rules: exclusive Farsi, polite tone, proper نیم‌فاصله
  spacing, level adaptation, honesty + tool-use mandate.

Layer 2 — _IDENTITY block
  Tool inventory table (7 tools) + language rule reminder.

Layer 3 — _LEVEL_BLOCKS[student_level]
  ┌──────────────┬────────────────────────────────────────────────────────────────┐
  │ beginner     │ Simple analogies, every line commented, no jargon              │
  │ intermediate │ Design patterns, common pitfalls, best-practice comparisons    │
  │ advanced     │ Engine internals, lifecycle hooks, memory & perf optimisation  │
  └──────────────┴────────────────────────────────────────────────────────────────┘
```

The assembled prompt is stored in `state.system_prompt` and read by `call_model` — this makes it visible in LangSmith traces as a first-class state field.

---

#### Middleware 2 — Conversation Summary Middleware
**File:** `backend/app/middleware/summary_middleware.py`

Fires when the non-system message count reaches **`SUMMARY_TRIGGER = 14`** (7 full turn-pairs).

1. Extracts the oldest messages, keeping `SUMMARY_KEEP = 4` recent ones verbatim.
2. Calls a lightweight LLM (`gpt-4o-mini`, configurable via `SUMMARY_MODEL`) to produce a concise **Farsi summary**.
3. Issues `RemoveMessage(id=…)` for each old message to delete them from the LangGraph checkpoint.
4. Injects a single `HumanMessage` labelled `[خلاصه گفتگوی قبلی]` carrying the summary.
5. Persists the raw summary text in `state.conversation_summary`.

Result: infinite conversation length with bounded context window cost.

---

#### Middleware 3 — Context Window Trimmer (built into `call_model`)
**File:** `backend/app/agent/agent.py` → `_build_windowed_messages()`

Uses LangChain's `trim_messages()` with `strategy="last"` and a character-count token proxy. Controlled by `TUTOR_CONTEXT_CHARS` (default: 40 000 characters ≈ ~10 000 tokens). Ensures the LLM never receives a prompt larger than its context window regardless of conversation length.

---

### Tool Inventory

All 7 tools are registered in `backend/app/agent/tools/__init__.py` and bound to the LLM via `llm.bind_tools(TUTOR_TOOLS)`. Each uses a **lazily initialised, tools-free secondary LLM** to avoid recursive tool calls.

#### Core Tools (4)

| # | Tool | File | Description |
|---|---|---|---|
| 1 | `quiz_generator_tool` | `tools_educational.py` | Generates **3 Farsi multiple-choice questions** tailored to the student's level. Returns a structured `QuizOutput` JSON (topic, level_label, questions with الف/ب/ج/د choices, correct answer, and explanation). |
| 2 | `code_generator_tool` | `tools_educational.py` | Produces **production-ready code** with comprehensive Farsi comments. Comment verbosity adapts: line-by-line for beginners, architectural rationale for intermediate, non-obvious internals only for advanced. |
| 3 | `github_review_tool` | `tools_ecosystem.py` | Accepts a GitHub repository URL. Fetches key files via the **GitHub REST API** (pyproject.toml, package.json, Dockerfile, main entry points, CI workflows). Analyses architecture, dependency health, and code quality. Returns detailed **Farsi architectural feedback**. |
| 4 | `learning_roadmap_tool` | `tools_ecosystem.py` | Accepts a career goal (e.g. "DevOps Engineer"). Returns a milestone-driven `RoadmapOutput` JSON with week ranges, Farsi topic descriptions, practical projects, and completion checks. |

#### Support Tool (1)

| # | Tool | File | Description |
|---|---|---|---|
| 5 | `web_search_farsi_tool` | `tools_ecosystem.py` | Runs a **Tavily search** and passes results to the LLM for Farsi summarisation. Used when the agent detects a question it cannot answer confidently from training data. |

#### Bonus Tools (2)

| # | Tool | File | Description |
|---|---|---|---|
| 6 | `youtube_tool` | `tools_bonus.py` | Calls **YouTube Data API v3** to search for programming tutorials. Prioritises Persian-language content (`relevanceLanguage=fa`), fetches ISO 8601 durations, and returns video cards with Farsi descriptions. |
| 7 | `context7_docs_tool` | `tools_bonus.py` | Calls the **Context7 public REST API** (`context7.com/api/v1/`) to fetch live, up-to-date documentation for modern frameworks (LangChain, Next.js, FastAPI, etc.). Translates the documentation overview to Farsi via LLM. |

---

### Frontend Pipeline

```
ChatWindow.tsx
  useChat({ transport: TextStreamChatTransport })
    prepareSendMessagesRequest → body: {
      messages: UIMessage[] → [{ role, content }],
      student_level: levelRef.current,   ← always fresh via useRef
      thread_id: stable UUID per tab,
      favorite_tech: [],
    }
    │
    ▼
POST /api/chat  (Next.js App Router proxy — route.ts)
  • Extracts last user message
  • Forwards to FastAPI with charset=utf-8
  • Reads FastAPI SSE stream
  • TextDecoder("utf-8", { fatal:false }) with { stream:true }
    ↳ decoder.decode() flush after loop (multi-byte boundary guard)
  • Extracts token events → streams raw UTF-8 bytes to browser
    │
    ▼
POST http://localhost:8000/api/chat  (FastAPI)
  StreamChatRequest validation (Pydantic v2)
    → LangGraph astream_events (v2)
    → SSE: data: {"type":"token","content":"سلام"}\n\n
           data: {"type":"tool_call","tool":"quiz_generator_tool"}\n\n
           data: {"type":"done","thread_id":"...","model":"openai/gpt-4o"}\n\n
           ensure_ascii=False throughout

MessageBubble.tsx
  parseStructuredPayload(text)
    │
    ├── quiz JSON detected  → <QuizCard />
    │     Interactive RTL form, الف/ب/ج/د radio buttons,
    │     instant colour-coded feedback, score badge
    │
    ├── roadmap JSON detected → <RoadmapTimeline />
    │     Vertical timeline, collapsible milestone cards,
    │     cycling colour palette, RTL-aligned rail
    │
    └── plain text → renderMarkdown()
          Fenced code blocks forced back to LTR
```

---

## 4. Repository Structure

```
agent-star/
├── backend/                          Python / FastAPI / LangGraph
│   ├── app/
│   │   ├── __init__.py               version = "0.1.0"
│   │   ├── main.py                   FastAPI app factory, lifespan, CORS, routers
│   │   ├── agent/
│   │   │   ├── agent.py              LangGraph graph, ModelConfig, create_agent()
│   │   │   ├── state.py              TutorState (Pydantic BaseModel)
│   │   │   ├── prompts.py            3-layer Farsi system prompt builder
│   │   │   ├── graph.py              backward-compat shim
│   │   │   └── tools/
│   │   │       ├── __init__.py       TUTOR_TOOLS list (7 tools)
│   │   │       ├── tools_educational.py   quiz_generator, code_generator
│   │   │       ├── tools_ecosystem.py     github_review, learning_roadmap, web_search
│   │   │       └── tools_bonus.py         youtube, context7_docs
│   │   ├── api/routes/
│   │   │   ├── stream_chat.py        POST /api/chat  (primary SSE endpoint)
│   │   │   ├── chat.py               POST /api/v1/chat  (synchronous alias)
│   │   │   └── health.py             GET  /api/v1/health
│   │   ├── core/
│   │   │   └── config.py             Settings dataclass + lru_cache
│   │   ├── middleware/
│   │   │   ├── level_middleware.py   Student Level Middleware node
│   │   │   └── summary_middleware.py Conversation Summary Middleware node
│   │   └── schemas/
│   │       └── chat.py               StreamChatRequest, SSE event models
│   ├── tests/
│   │   ├── conftest.py               _FakeGraph, fixtures, parse_sse_response
│   │   ├── test_health.py
│   │   ├── test_schemas.py
│   │   ├── test_state.py
│   │   ├── test_middleware.py
│   │   ├── test_tools_educational.py
│   │   ├── test_tools_ecosystem.py
│   │   ├── test_sse_events.py
│   │   └── test_stream_chat.py
│   ├── .env.example
│   └── pyproject.toml
│
└── frontend/                         Next.js 15 / Tailwind / Vercel AI SDK
    ├── src/
    │   ├── app/
    │   │   ├── api/chat/route.ts     Next.js proxy — SSE → plain-text stream
    │   │   ├── layout.tsx            <html lang="fa" dir="rtl"> + Vazirmatn
    │   │   ├── page.tsx              renders <ChatWindow />
    │   │   └── globals.css           RTL styles, Farsi typography, animations
    │   ├── components/chat/
    │   │   ├── ChatWindow.tsx        useChat + TextStreamChatTransport
    │   │   ├── MessageBubble.tsx     markdown + structured payload router
    │   │   ├── QuizCard.tsx          interactive Farsi MCQ component
    │   │   ├── RoadmapTimeline.tsx   collapsible RTL milestone timeline
    │   │   ├── LevelSelector.tsx     مبتدی / متوسط / پیشرفته pill selector
    │   │   └── TypingDots.tsx        animated three-dot indicator
    │   ├── lib/
    │   │   └── parseStructured.ts    JSON extractor + quiz/roadmap type guards
    │   └── types/
    │       └── structured.ts         TypeScript interfaces for quiz & roadmap
    ├── .env.local
    └── package.json
```

---

## 5. Setup & Running

### Prerequisites

- Python 3.12+
- Node.js 20+ / npm 10+
- `uv` package manager — install with:
  ```powershell
  # Windows (PowerShell)
  irm https://astral.sh/uv/install.ps1 | iex

  # macOS / Linux
  curl -Ls https://astral.sh/uv/install.sh | sh
  ```

---

### Backend (Python + FastAPI)

```bash
# 1. Enter backend directory
cd backend

# 2. Install all dependencies (reads pyproject.toml)
uv sync

# 3. Copy the example env file and fill in your keys
copy .env.example .env        # Windows
# cp .env.example .env        # macOS/Linux

# Edit .env — minimum required keys:
#   OPENAI_API_KEY=sk-proj-...
#   TAVILY_API_KEY=tvly-...

# 4. Start the development server with hot-reload
uv run uvicorn app.main:app --reload --port 8000

# Alternative: use the registered script entry point
uv run tutor-api
```

On startup you will see:
```
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  Tutor Backend  v0.1.0
  Model    : openai/gpt-4o
  Tools    : 7 registered
  LangSmith: enabled
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Agent graph pre-warmed  nodes=['level_middleware', 'summarize_history', 'call_model', 'tools']
```

Interactive API docs: `http://localhost:8000/docs`

---

### Frontend (Next.js)

```bash
# 1. Enter frontend directory
cd frontend

# 2. Install dependencies
npm install

# 3. Copy env file (already configured for local backend)
copy .env.local.example .env.local   # if starting fresh
# The default NEXT_PUBLIC_API_URL=http://localhost:8000 points at the backend above

# 4. Start the dev server
npm run dev
```

Open `http://localhost:3000` — the Farsi RTL chat interface is ready.

**Production build:**
```bash
npm run build
npm start
```

---

### Environment Variables Reference

#### `backend/.env`

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | **Yes** (if using OpenAI) | — | OpenAI API key (`sk-proj-…`) |
| `ANTHROPIC_API_KEY` | Yes (if using Anthropic) | — | Anthropic API key |
| `TUTOR_MODEL` | No | `gpt-4o` | LLM model name |
| `TUTOR_MODEL_PROVIDER` | No | `openai` | `openai` or `anthropic` |
| `TUTOR_TEMPERATURE` | No | `0.4` | LLM temperature (0.0–1.0) |
| `TUTOR_CONTEXT_CHARS` | No | `40000` | Context window budget (characters) |
| `TAVILY_API_KEY` | **Yes** | — | For `web_search_farsi_tool` |
| `LANGCHAIN_TRACING_V2` | No | `false` | Set `true` to enable LangSmith |
| `LANGCHAIN_ENDPOINT` | No | `https://api.smith.langchain.com` | LangSmith API endpoint |
| `LANGCHAIN_API_KEY` | No (unless tracing) | — | LangSmith API key (`lsv2_pt_…`) |
| `LANGCHAIN_PROJECT` | No | `tutor-assistant` | LangSmith project name |
| `YOUTUBE_API_KEY` | No | — | For `youtube_tool` (YouTube Data API v3) |
| `GITHUB_TOKEN` | No | — | Raises GitHub rate limit 60 → 5 000 req/hr |
| `SUMMARY_MODEL` | No | `gpt-4o-mini` | LLM for conversation summarisation |
| `API_HOST` | No | `0.0.0.0` | Uvicorn bind address |
| `API_PORT` | No | `8000` | Uvicorn port |
| `CORS_ORIGINS` | No | `http://localhost:3000` | Comma-separated allowed origins |

#### `frontend/.env.local`

| Variable | Required | Default | Description |
|---|---|---|---|
| `NEXT_PUBLIC_API_URL` | No | `http://localhost:8000` | FastAPI base URL (used in 503 error messages) |

**Switching from GPT-4o to Claude 3.5 Sonnet:**
```ini
TUTOR_MODEL=claude-3-5-sonnet-20241022
TUTOR_MODEL_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

---

## 6. LangSmith Observability

Enable full multi-agent tracing in `backend/.env`:

```ini
LANGCHAIN_TRACING_V2=true
LANGCHAIN_ENDPOINT=https://api.smith.langchain.com
LANGCHAIN_API_KEY=lsv2_pt_...
LANGCHAIN_PROJECT=tutor-assistant
```

> **Important:** Do not quote the URL value. `python-dotenv` preserves literal quotes, which would cause the value `"https://..."` (with quotes) to be sent to the SDK and fail.

**Per-session override (PowerShell, no `.env` edit needed):**
```powershell
$env:LANGCHAIN_TRACING_V2 = "true"
$env:LANGCHAIN_API_KEY    = "lsv2_pt_..."
$env:LANGCHAIN_PROJECT    = "tutor-assistant"
uv run uvicorn app.main:app --reload --port 8000
```

With tracing enabled, every agent turn appears in the [LangSmith dashboard](https://smith.langchain.com) as a fully nested run tree showing:

- Which of the 7 tools was invoked and with what input
- The exact Farsi prompt passed to the LLM (all 3 layers visible)
- Whether the Summary Middleware fired and its output
- Token counts and latency per node
- Thread-isolated conversation histories across sessions

---

## 7. Testing

```bash
cd backend

# Run the full test suite
uv run pytest

# Run a specific file
uv run pytest tests/test_stream_chat.py -v

# Run with coverage
uv run pytest --cov=app --cov-report=term-missing
```

**Test results: 124 passed, 0 failed**

| Test file | Tests | What is covered |
|---|---|---|
| `test_health.py` | 5 | `/api/v1/health` status, service name, 7 tools loaded, model format |
| `test_schemas.py` | 24 | `StreamChatRequest` validation, all error cases, SSE event serialisation, Persian `ensure_ascii=False` |
| `test_state.py` | 14 | `TutorState` defaults, all field types, level literal constraints, `add_messages` reducer |
| `test_middleware.py` | 6 | `level_middleware_node` produces distinct non-empty Farsi prompts per level |
| `test_tools_educational.py` | 13 | Quiz JSON shape, level labels, fenced-JSON stripping, malformed-LLM fallback; code gen markdown |
| `test_tools_ecosystem.py` | 20 | `_parse_github_url` (6 URL formats), roadmap schema, Tavily error handling |
| `test_sse_events.py` | 16 | `_encode()` format, `_ping()`, Persian chars unescaped, `parse_sse_response()` |
| `test_stream_chat.py` | 26 | 200 status, `Content-Type: charset=utf-8`, `X-Accel-Buffering: no`, token/tool/done events, all 422 scenarios |

All LLM and HTTP calls are mocked — the suite runs offline in under 1 second.

---

## 8. Evaluation Highlights

This section maps each common evaluation criterion to the specific files and code locations where it is implemented.

### ✅ LangGraph Stateful Multi-Agent Architecture

| Criterion | Implementation |
|---|---|
| Custom `StateGraph` with Pydantic state | `backend/app/agent/agent.py` → `create_agent()` · `backend/app/agent/state.py` → `TutorState` |
| `InMemorySaver` checkpointer for cross-turn persistence | `agent.py:280` → `graph.compile(checkpointer=InMemorySaver())` |
| `thread_id`-isolated sessions | `stream_chat.py:109` → `config = {"configurable": {"thread_id": body.thread_id}}` |
| Conditional edges (routing logic) | `agent.py:191–201` → `_route_after_level()`, `_route_after_model()` |
| Tool execution loop (tool calls → results → LLM again) | `agent.py:276–278` → `graph.add_edge("tools", "call_model")` |

### ✅ Farsi-First Language Design

| Criterion | Implementation |
|---|---|
| Exclusive Farsi communication mandate | `prompts.py:32–60` → `CORE_SYSTEM_PROMPT` five behavioural rules |
| Proper Persian spacing (`نیم‌فاصله`) | `prompts.py:51–52` → enumerated examples in the system prompt |
| Three-layer adaptive system prompt | `prompts.py` → `CORE_SYSTEM_PROMPT` + `_IDENTITY` + `_LEVEL_BLOCKS[level]` |
| Farsi tool outputs | All 7 tools: quiz questions, roadmap milestones, code comments, video descriptions, doc summaries |
| RTL frontend | `layout.tsx:38` → `<html lang="fa" dir="rtl">` · Vazirmatn font · all UI labels |

### ✅ Streaming & UTF-8 Safety

| Criterion | Implementation |
|---|---|
| Server-Sent Events from FastAPI | `stream_chat.py:54–65` → `_SSE_HEADERS` with `charset=utf-8` + `X-Accel-Buffering: no` |
| Persian chars not ASCII-escaped | `stream_chat.py:81` → `json.dumps(..., ensure_ascii=False)` |
| Multi-byte boundary safety | `route.ts` → `decoder.decode(value, { stream: true })` + `decoder.decode()` flush |
| Next.js proxy → AI SDK bridge | `route.ts` → parses `{"type":"token","content":"..."}` → streams raw UTF-8 bytes |

### ✅ Tool Quality

| Criterion | Implementation |
|---|---|
| Structured JSON outputs (quiz + roadmap) | `tools_educational.py:79–91` → `QuizOutput` · `tools_ecosystem.py` → `RoadmapOutput` |
| JSON fence stripping + fallback | Both tool files: regex strip + `json.JSONDecodeError` fallback with valid default output |
| GitHub REST API integration | `tools_ecosystem.py:48–180` → `_GH_BASE`, key-file fetching, base64 decode |
| Tavily web search + Farsi summarisation | `tools_ecosystem.py:500+` → `TavilyClient.search()` + LLM summary |
| YouTube Data API v3 | `tools_bonus.py:52–250` → search + video details (duration, channel, description) |
| Context7 live docs | `tools_bonus.py:260–460` → library resolve + `/api/v1/{id}` fetch + Farsi translation |

### ✅ Frontend Structured Rendering

| Criterion | Implementation |
|---|---|
| JSON detection in streamed messages | `lib/parseStructured.ts` → `findOutermostObject()`, `isQuizData()`, `isRoadmapData()` |
| Interactive quiz component | `components/chat/QuizCard.tsx` → radio buttons, instant colour feedback, score badge |
| Visual roadmap timeline | `components/chat/RoadmapTimeline.tsx` → collapsible milestone cards, RTL vertical rail |
| Streaming-safe rendering | `MessageBubble.tsx` → structured parsing only runs after `isStreaming === false` |

### ✅ Context Management

| Criterion | Implementation |
|---|---|
| Conversation summarisation after 7 turns | `summary_middleware.py:35` → `SUMMARY_TRIGGER = 14` (14 messages = 7 pairs) |
| `RemoveMessage` for old message deletion | `summary_middleware.py:89` → `RemoveMessage(id=m.id)` |
| Context window trimming | `agent.py:123–142` → `trim_messages(strategy="last", max_tokens=TUTOR_CONTEXT_CHARS)` |
| Farsi summary injection | `summary_middleware.py:90` → `inject_summary_into_context(summary_text)` |

### ✅ Code Quality & Testing

| Criterion | Implementation |
|---|---|
| 124 tests, all passing | `backend/tests/` — 8 test files, offline (all LLM/HTTP mocked) |
| `_FakeGraph` SSE stub | `tests/conftest.py` → async generator stub, `yield`-scoped patch |
| Pydantic v2 request validation | `schemas/chat.py` → `StreamChatRequest` with `min_length`, `max_length`, `Literal` |
| Farsi 422 error responses | `main.py:143–154` → `validation_error_handler` with Persian error text |
| Lazy LLM initialisation | All tools and agent: `_LLM = None` + `_get_llm()` guards — no credential errors at import time |

---

## License

MIT — see [LICENSE](LICENSE).

---

<div align="center">
  <sub>Built with ❤️ for Farsi-speaking programmers — ساخته شده با عشق برای برنامه‌نویسان فارسی‌زبان</sub>
</div>
