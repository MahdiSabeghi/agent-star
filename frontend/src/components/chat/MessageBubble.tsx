"use client";

import { isTextUIPart, type UIMessage } from "ai";
import { parseStructuredPayload } from "@/lib/parseStructured";
import { QuizCard } from "./QuizCard";
import { RoadmapTimeline } from "./RoadmapTimeline";

interface MessageBubbleProps {
  message: UIMessage;
  /** True while the message stream is still running — skip JSON parsing. */
  isStreaming?: boolean;
}

// ── Text helpers ──────────────────────────────────────────────────────────────

function getTextContent(message: UIMessage): string {
  return message.parts.filter(isTextUIPart).map((p) => p.text).join("");
}

/**
 * Minimal markdown renderer — no external library.
 *   ``` … ``` → <pre><code>   (always LTR for code)
 *   `…`       → <code>
 *   **…**     → <strong>
 *   newlines  → <br />
 */
function renderMarkdown(text: string): React.ReactNode {
  const topNodes: React.ReactNode[] = [];
  const segments = text.split(/(```[\s\S]*?```)/g);

  segments.forEach((seg, i) => {
    if (seg.startsWith("```") && seg.endsWith("```")) {
      const inner = seg.slice(3, -3);
      const newlineIdx = inner.indexOf("\n");
      const lang = newlineIdx !== -1 ? inner.slice(0, newlineIdx).trim() : "";
      const code = newlineIdx !== -1 ? inner.slice(newlineIdx + 1) : inner;
      topNodes.push(
        <pre
          key={i}
          className="code-block my-3 overflow-x-auto rounded-xl bg-zinc-900 p-4 text-zinc-100 dark:bg-black"
          dir="ltr"
        >
          {lang && (
            <span className="mb-2 block text-[11px] text-zinc-400">{lang}</span>
          )}
          <code>{code.trimEnd()}</code>
        </pre>
      );
      return;
    }

    const parts = seg.split(/(`[^`]+`|\*\*[^*]+\*\*)/g);
    const inlineNodes: React.ReactNode[] = [];

    parts.forEach((part, j) => {
      if (part.startsWith("`") && part.endsWith("`") && part.length > 2) {
        inlineNodes.push(
          <code
            key={`${i}-${j}`}
            className="code-block rounded bg-zinc-100 px-1.5 py-0.5 text-emerald-700 dark:bg-zinc-800 dark:text-emerald-400"
          >
            {part.slice(1, -1)}
          </code>
        );
      } else if (
        part.startsWith("**") &&
        part.endsWith("**") &&
        part.length > 4
      ) {
        inlineNodes.push(
          <strong key={`${i}-${j}`} className="font-semibold">
            {part.slice(2, -2)}
          </strong>
        );
      } else {
        const lines = part.split("\n");
        lines.forEach((line, k) => {
          inlineNodes.push(line);
          if (k < lines.length - 1)
            inlineNodes.push(<br key={`${i}-${j}-${k}`} />);
        });
      }
    });

    topNodes.push(<span key={`inline-${i}`}>{inlineNodes}</span>);
  });

  return <>{topNodes}</>;
}

// ── Plain prose bubble ────────────────────────────────────────────────────────

function ProseBubble({
  text,
  isUser,
  isStreaming,
}: {
  text: string;
  isUser: boolean;
  isStreaming?: boolean;
}) {
  if (!text.trim()) return null;
  return (
    <div
      className={[
        "max-w-[82%] rounded-2xl px-4 py-3 text-sm leading-7 shadow-sm",
        isUser
          ? "rounded-tr-sm bg-emerald-600 text-white"
          : "rounded-tl-sm border border-zinc-200 bg-white text-zinc-800 dark:border-zinc-700 dark:bg-zinc-800 dark:text-zinc-100",
        isStreaming && !isUser ? "streaming-cursor" : "",
      ]
        .filter(Boolean)
        .join(" ")}
      dir="rtl"
    >
      {renderMarkdown(text)}
    </div>
  );
}

// ── MessageBubble ─────────────────────────────────────────────────────────────

export function MessageBubble({ message, isStreaming }: MessageBubbleProps) {
  const isUser = message.role === "user";
  const text = getTextContent(message);

  // ── User messages: always plain bubble ───────────────────────────────────
  if (isUser) {
    return (
      <div className="flex w-full justify-start" dir="rtl">
        <ProseBubble text={text} isUser />
        <div className="mr-2 mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-600 text-base text-white">
          👤
        </div>
      </div>
    );
  }

  // ── Assistant message: try to detect structured payload ──────────────────
  const structured = parseStructuredPayload(text, isStreaming);

  // Render streaming assistant message as plain bubble while streaming
  if (isStreaming || !structured) {
    return (
      <div className="flex w-full justify-end" dir="rtl">
        <div className="ml-2 mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-100 text-base dark:bg-emerald-900/40">
          🤖
        </div>
        <ProseBubble text={text} isUser={false} isStreaming={isStreaming} />
      </div>
    );
  }

  // ── Structured payload detected ───────────────────────────────────────────
  // Layout: assistant avatar + [before prose?] + structured widget + [after prose?]
  return (
    <div className="flex w-full flex-col gap-2" dir="rtl">
      {/* Avatar + before-text prose (if any) */}
      <div className="flex justify-end" dir="rtl">
        <div className="ml-2 mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-emerald-100 text-base dark:bg-emerald-900/40">
          🤖
        </div>
        {structured.before ? (
          <ProseBubble text={structured.before} isUser={false} />
        ) : (
          /* Tiny label so the avatar isn't orphaned */
          <span className="self-center rounded-2xl rounded-tl-sm border border-zinc-200 bg-white px-3 py-1.5 text-xs text-zinc-400 shadow-sm dark:border-zinc-700 dark:bg-zinc-800">
            {structured.type === "quiz" ? "📝 آزمون آماده است" : "🗺️ نقشه‌راه آماده است"}
          </span>
        )}
      </div>

      {/* Structured widget — full width */}
      {structured.type === "quiz" && <QuizCard quiz={structured.data} />}
      {structured.type === "roadmap" && (
        <RoadmapTimeline roadmap={structured.data} />
      )}

      {/* After-text prose (if any) */}
      {structured.after && (
        <div className="flex justify-end" dir="rtl">
          <div className="ml-2 h-8 w-8 shrink-0" /> {/* spacer */}
          <ProseBubble text={structured.after} isUser={false} />
        </div>
      )}
    </div>
  );
}
