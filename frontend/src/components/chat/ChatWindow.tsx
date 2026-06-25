"use client";

/**
 * ChatWindow — the main chat UI component.
 *
 * Uses the Vercel AI SDK v4 `useChat` hook with `TextStreamChatTransport`
 * pointing to our Next.js proxy route `/api/chat`, which in turn forwards
 * requests to the FastAPI backend at http://localhost:8000/api/chat.
 *
 * RTL/Farsi notes:
 *   - `dir="rtl"` on every container ensures right-to-left flow.
 *   - `lang="fa"` on the textarea enables OS-level Farsi IME hints.
 *   - Code blocks inside `MessageBubble` are explicitly forced back to LTR.
 *   - User messages are on the right (= RTL "start"), bot on the left.
 */

import { useChat } from "@ai-sdk/react";
import { TextStreamChatTransport } from "ai";
import { useEffect, useMemo, useRef, useState } from "react";
import { LevelSelector, type StudentLevel } from "./LevelSelector";
import { MessageBubble } from "./MessageBubble";
import { TypingDots } from "./TypingDots";

/* ── helpers ─────────────────────────────────────────────────────────────── */

const QUICK_PROMPTS = [
  "یک کوئیز React برایم بساز",
  "نقشه‌راه DevOps را توضیح بده",
  "مفهوم async/await چیست؟",
  "لینک‌های آموزشی Python پیدا کن",
  "بهترین روش‌های معماری Next.js چیست؟",
];

function SendIcon() {
  return (
    <svg
      xmlns="http://www.w3.org/2000/svg"
      viewBox="0 0 24 24"
      fill="currentColor"
      className="h-5 w-5"
      style={{ transform: "scaleX(-1)" }}
      aria-hidden="true"
    >
      <path d="M3.478 2.405a.75.75 0 00-.926.94l2.432 7.905H13.5a.75.75 0 010 1.5H4.984l-2.432 7.905a.75.75 0 00.926.94 60.519 60.519 0 0018.445-8.986.75.75 0 000-1.218A60.517 60.517 0 003.478 2.405z" />
    </svg>
  );
}

function EmptyState({
  onPrompt,
}: {
  onPrompt: (p: string) => void;
}) {
  return (
    <div className="flex flex-1 flex-col items-center justify-center gap-6 px-6 text-center">
      <div className="flex h-20 w-20 items-center justify-center rounded-3xl bg-emerald-100 text-5xl shadow-inner dark:bg-emerald-900/40">
        🎓
      </div>
      <div className="max-w-sm space-y-2">
        <h2 className="text-xl font-bold text-zinc-800 dark:text-zinc-100">
          سلام! دستیار آموزش برنامه‌نویسی
        </h2>
        <p className="text-sm leading-7 text-zinc-500 dark:text-zinc-400">
          سوال برنامه‌نویسی بپرسید، کوئیز دریافت کنید، نقشه‌راه یادگیری بسازید
          یا از من بخواهید کدهایتان را بررسی کنم.
        </p>
      </div>
      <div className="flex flex-wrap justify-center gap-2" dir="rtl">
        {QUICK_PROMPTS.map((p) => (
          <button
            key={p}
            type="button"
            onClick={() => onPrompt(p)}
            className="rounded-full border border-emerald-200 bg-emerald-50 px-3 py-1.5 text-xs text-emerald-700 transition hover:bg-emerald-100 dark:border-emerald-800 dark:bg-emerald-900/20 dark:text-emerald-300 dark:hover:bg-emerald-900/40"
          >
            {p}
          </button>
        ))}
      </div>
    </div>
  );
}

/* ── ChatWindow ──────────────────────────────────────────────────────────── */

export function ChatWindow() {
  // Stable thread ID for this browser tab session
  const [threadId] = useState<string>(
    () => `web-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`
  );

  const [level, setLevel] = useState<StudentLevel>("beginner");
  const [favoriteTech] = useState<string[]>([]);   // extend with a UI picker if desired
  const [inputValue, setInputValue] = useState("");
  const messagesEndRef = useRef<HTMLDivElement>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);

  // Use a ref so prepareSendMessagesRequest always sees the latest level
  // without needing to recreate the transport on every level change.
  const levelRef = useRef(level);
  useEffect(() => {
    levelRef.current = level;
  }, [level]);

  // Build the transport once per threadId.
  // prepareSendMessagesRequest maps UIMessage[] → simplified body that our
  // Next.js proxy route (and FastAPI) understands.
  const transport = useMemo(
    () =>
      new TextStreamChatTransport({
        api: "/api/chat",
        prepareSendMessagesRequest: ({ messages }) => ({
          body: {
            // Map UIMessage parts → simple { role, content } objects
            messages: messages.map((m) => ({
              role: m.role,
              content: m.parts
                .filter((p) => p.type === "text")
                .map((p) => (p as { type: "text"; text: string }).text)
                .join(""),
            })),
            student_level: levelRef.current,
            thread_id: threadId,
            // favorite_tech is forwarded so FastAPI can personalise roadmaps/code.
            // Populated from state; extend with a tech-picker UI if needed.
            favorite_tech: favoriteTech,
          },
        }),
      }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [threadId, favoriteTech]
  );

  const { messages, sendMessage, status, error } = useChat({ transport });

  const isBusy = status === "submitted" || status === "streaming";

  // Auto-scroll to newest message
  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, isBusy]);

  // Auto-resize textarea (max ~5 lines)
  useEffect(() => {
    const ta = textareaRef.current;
    if (!ta) return;
    ta.style.height = "auto";
    ta.style.height = `${Math.min(ta.scrollHeight, 160)}px`;
  }, [inputValue]);

  // Submit handler
  function submit() {
    const text = inputValue.trim();
    if (!text || isBusy) return;
    sendMessage({ text });
    setInputValue("");
    // Reset textarea height
    if (textareaRef.current) textareaRef.current.style.height = "auto";
  }

  function handleKeyDown(e: React.KeyboardEvent<HTMLTextAreaElement>) {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      submit();
    }
  }

  function handleFormSubmit(e: React.FormEvent) {
    e.preventDefault();
    submit();
  }

  function handleQuickPrompt(prompt: string) {
    sendMessage({ text: prompt });
  }

  const lastMsg = messages[messages.length - 1];
  const isStreamingLastMsg = isBusy && lastMsg?.role === "assistant";

  return (
    <div className="flex h-full flex-col bg-zinc-50 dark:bg-zinc-950" dir="rtl" lang="fa">
      {/* ── Header ──────────────────────────────────────────────────── */}
      <header className="flex items-center justify-between border-b border-zinc-200 bg-white px-4 py-3 shadow-sm dark:border-zinc-800 dark:bg-zinc-900">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 items-center justify-center rounded-xl bg-emerald-600 text-lg text-white shadow">
            🎓
          </div>
          <div>
            <h1 className="text-sm font-bold leading-none text-zinc-800 dark:text-zinc-100">
              دستیار آموزش برنامه‌نویسی
            </h1>
            <p className="mt-0.5 text-[11px]">
              {isBusy ? (
                <span className="text-emerald-500 animate-pulse">● در حال پاسخ‌دهی…</span>
              ) : (
                <span className="text-emerald-400">● آنلاین</span>
              )}
            </p>
          </div>
        </div>

        <LevelSelector value={level} onChange={setLevel} disabled={isBusy} />
      </header>

      {/* ── Messages area ───────────────────────────────────────────── */}
      <main className="flex flex-1 flex-col overflow-y-auto px-4 py-5">
        {messages.length === 0 ? (
          <EmptyState onPrompt={handleQuickPrompt} />
        ) : (
          <div className="flex flex-col gap-4">
            {messages.map((msg, idx) => (
              <MessageBubble
                key={msg.id}
                message={msg}
                isStreaming={isStreamingLastMsg && idx === messages.length - 1}
              />
            ))}

            {/* Typing indicator — while waiting for first streaming token */}
            {isBusy && lastMsg?.role !== "assistant" && (
              <div className="flex justify-end" dir="rtl">
                <div className="flex items-center gap-2 rounded-2xl rounded-tl-sm border border-zinc-200 bg-white px-4 py-3 shadow-sm dark:border-zinc-700 dark:bg-zinc-800">
                  <TypingDots />
                  <span className="text-xs text-zinc-400">در حال پردازش…</span>
                </div>
              </div>
            )}

            {/* Error banner */}
            {error && !isBusy && (
              <div
                dir="rtl"
                className="rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm text-red-700 dark:border-red-900 dark:bg-red-900/20 dark:text-red-300"
              >
                ⚠️ خطا: {error.message}
              </div>
            )}
          </div>
        )}
        <div ref={messagesEndRef} />
      </main>

      {/* ── Quick chips — only when chat is empty ───────────────────── */}
      {messages.length === 0 && (
        <div
          className="flex flex-wrap gap-2 border-t border-zinc-100 bg-zinc-50 px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900/50"
          dir="rtl"
        >
          {QUICK_PROMPTS.map((p) => (
            <button
              key={p}
              type="button"
              onClick={() => handleQuickPrompt(p)}
              className="rounded-full border border-zinc-200 bg-white px-3 py-1.5 text-xs text-zinc-600 transition hover:border-emerald-300 hover:bg-emerald-50 hover:text-emerald-700 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-300 dark:hover:border-emerald-700 dark:hover:bg-emerald-900/20 dark:hover:text-emerald-400"
            >
              {p}
            </button>
          ))}
        </div>
      )}

      {/* ── Input bar ───────────────────────────────────────────────── */}
      <footer
        className="border-t border-zinc-200 bg-white px-4 py-3 dark:border-zinc-800 dark:bg-zinc-900"
        dir="rtl"
      >
        <form onSubmit={handleFormSubmit} className="flex items-end gap-3">
          <textarea
            ref={textareaRef}
            value={inputValue}
            onChange={(e) => setInputValue(e.target.value)}
            onKeyDown={handleKeyDown}
            disabled={isBusy}
            rows={1}
            dir="rtl"
            lang="fa"
            placeholder="سوال برنامه‌نویسی خود را بنویسید…  (Enter = ارسال، Shift+Enter = خط جدید)"
            className="
              flex-1 resize-none rounded-2xl border border-zinc-300 bg-zinc-50
              px-4 py-3 text-sm leading-6 text-zinc-900 placeholder-zinc-400
              outline-none transition-all duration-150
              focus:border-emerald-500 focus:bg-white focus:ring-2 focus:ring-emerald-500/20
              disabled:cursor-not-allowed disabled:opacity-60
              dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-100
              dark:placeholder-zinc-500 dark:focus:border-emerald-400 dark:focus:bg-zinc-800/80
            "
          />

          <button
            type="submit"
            disabled={isBusy || !inputValue.trim()}
            className="
              flex h-11 w-11 shrink-0 items-center justify-center rounded-2xl
              bg-emerald-600 text-white shadow transition
              hover:bg-emerald-700 active:scale-95
              disabled:cursor-not-allowed disabled:opacity-50
            "
            aria-label="ارسال پیام"
          >
            {isBusy ? (
              <span className="h-4 w-4 animate-spin rounded-full border-2 border-white border-t-transparent" />
            ) : (
              <SendIcon />
            )}
          </button>
        </form>

        <p className="mt-2 text-center text-[11px] text-zinc-400 dark:text-zinc-600">
          هوش مصنوعی ممکن است خطا داشته باشد — پاسخ‌ها را بررسی کنید.
        </p>
      </footer>
    </div>
  );
}
