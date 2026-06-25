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

interface QuizAnswerKeyEntry {
  id: number;
  correct_answer: string;
  explanation: string;
}

function mergeQuizAnswerKey(raw: Record<string, unknown>): QuizData | null {
  if (!Array.isArray(raw.questions) || raw.questions.length === 0) return null;

  const answerKey = raw.answer_key as QuizAnswerKeyEntry[] | undefined;
  const answersById = new Map(
    (answerKey ?? []).map((entry) => [entry.id, entry] as const)
  );

  const questions = raw.questions.map((item) => {
    const q = item as Record<string, unknown>;
    const id = q.id as number;
    const fromQuestion =
      typeof q.correct_answer === "string"
        ? {
            correct_answer: q.correct_answer as string,
            explanation: (q.explanation as string) ?? "",
          }
        : null;
    const fromKey = answersById.get(id);

    return {
      id,
      question: q.question as string,
      choices: q.choices as Record<string, string>,
      correct_answer: fromQuestion?.correct_answer ?? fromKey?.correct_answer ?? "",
      explanation: fromQuestion?.explanation ?? fromKey?.explanation ?? "",
    };
  });

  if (!questions.every((q) => q.question && q.choices && q.correct_answer)) {
    return null;
  }

  return {
    topic: raw.topic as string,
    student_level: raw.student_level as string,
    level_label: raw.level_label as string,
    questions,
  };
}

function isQuizData(obj: unknown): obj is QuizData {
  if (typeof obj !== "object" || obj === null) return false;
  return mergeQuizAnswerKey(obj as Record<string, unknown>) !== null;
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
    const quiz = mergeQuizAnswerKey(parsed as unknown as Record<string, unknown>);
    if (!quiz) return null;
    return { type: "quiz", data: quiz, before, after };
  }
  if (isRoadmapData(parsed)) {
    return { type: "roadmap", data: parsed, before, after };
  }

  return null;
}
