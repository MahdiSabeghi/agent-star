/**
 * Scans a (possibly streaming) AI message for embedded structured JSON payloads
 * and extracts the first recognised Quiz or Roadmap block.
 *
 * Detection strategy
 * ──────────────────
 * 1. Look for JSON either as a fenced code block (```json … ```)
 *    or as the largest bare `{…}` block in the text.
 * 2. Parse and run a lightweight structural check:
 *    - Quiz    → has `questions[0].choices` and `questions[0].correct_answer`
 *    - Roadmap → has `milestones` and `career_goal`
 * 3. Return a `StructuredPayload` with the parsed data plus any surrounding
 *    prose text (before/after the JSON block) for normal rendering.
 *
 * Returns `null` when no recognised payload is found.
 */

import type { QuizData, RoadmapData, StructuredPayload } from "@/types/structured";

// ── helpers ───────────────────────────────────────────────────────────────────

/**
 * Find the outermost balanced `{…}` block in `text`.
 * Returns `{ json: string; start: number; end: number }` or null.
 */
function findOutermostObject(
  text: string
): { json: string; start: number; end: number } | null {
  const firstBrace = text.indexOf("{");
  if (firstBrace === -1) return null;

  let depth = 0;
  let inString = false;
  let escape = false;

  for (let i = firstBrace; i < text.length; i++) {
    const ch = text[i];

    if (escape) {
      escape = false;
      continue;
    }
    if (ch === "\\" && inString) {
      escape = true;
      continue;
    }
    if (ch === '"') {
      inString = !inString;
      continue;
    }
    if (inString) continue;

    if (ch === "{") depth++;
    else if (ch === "}") {
      depth--;
      if (depth === 0) {
        return { json: text.slice(firstBrace, i + 1), start: firstBrace, end: i + 1 };
      }
    }
  }
  return null;
}

/**
 * Attempt to extract a JSON string from:
 *   1. A ```json … ``` fenced block (first match)
 *   2. A bare outermost {…} block
 *
 * Returns `{ raw: string; start: number; end: number }` or null.
 */
function extractJson(
  text: string
): { raw: string; start: number; end: number } | null {
  // ── 1. Fenced code block ─────────────────────────────────────────────────
  const fenceRe = /```(?:json)?\s*\n?([\s\S]*?)```/;
  const fenceMatch = fenceRe.exec(text);
  if (fenceMatch) {
    const candidate = fenceMatch[1].trim();
    if (candidate.startsWith("{")) {
      const start = fenceMatch.index;
      const end = start + fenceMatch[0].length;
      return { raw: candidate, start, end };
    }
  }

  // ── 2. Bare outermost object ─────────────────────────────────────────────
  const found = findOutermostObject(text);
  if (found) return { raw: found.json, start: found.start, end: found.end };

  return null;
}

// ── Type guards ───────────────────────────────────────────────────────────────

function isQuizData(obj: unknown): obj is QuizData {
  if (typeof obj !== "object" || obj === null) return false;
  const o = obj as Record<string, unknown>;
  if (!Array.isArray(o.questions) || o.questions.length === 0) return false;
  const q0 = o.questions[0] as Record<string, unknown>;
  return (
    typeof q0.question === "string" &&
    typeof q0.choices === "object" &&
    q0.choices !== null &&
    typeof q0.correct_answer === "string"
  );
}

function isRoadmapData(obj: unknown): obj is RoadmapData {
  if (typeof obj !== "object" || obj === null) return false;
  const o = obj as Record<string, unknown>;
  return (
    typeof o.career_goal === "string" &&
    Array.isArray(o.milestones)
  );
}

// ── Public API ────────────────────────────────────────────────────────────────

/**
 * Try to parse the first structured payload (Quiz or Roadmap) from `text`.
 *
 * @param text    Full message content string (streaming or complete)
 * @param streaming  When `true`, skip parsing — incomplete JSON would throw.
 */
export function parseStructuredPayload(
  text: string,
  streaming = false
): StructuredPayload | null {
  // Never try to parse while the stream is still flowing — incomplete JSON
  // would produce parse errors and flicker.
  if (streaming) return null;
  if (!text.trim()) return null;

  const extracted = extractJson(text);
  if (!extracted) return null;

  let parsed: unknown;
  try {
    parsed = JSON.parse(extracted.raw);
  } catch {
    return null;
  }

  const before = text.slice(0, extracted.start).trim();
  const after = text.slice(extracted.end).trim();

  if (isQuizData(parsed)) {
    return { type: "quiz", data: parsed, before, after };
  }
  if (isRoadmapData(parsed)) {
    return { type: "roadmap", data: parsed, before, after };
  }

  return null;
}
