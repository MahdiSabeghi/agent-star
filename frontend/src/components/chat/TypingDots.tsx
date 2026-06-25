"use client";

/** Animated three-dot indicator shown while the AI is generating. */
export function TypingDots() {
  return (
    <div
      role="status"
      aria-label="در حال تایپ"
      className="flex items-center gap-1 px-1 py-0.5"
    >
      <span className="typing-dot h-2 w-2 rounded-full bg-emerald-500" />
      <span className="typing-dot h-2 w-2 rounded-full bg-emerald-500" />
      <span className="typing-dot h-2 w-2 rounded-full bg-emerald-500" />
    </div>
  );
}
