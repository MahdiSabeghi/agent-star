/**
 * TypeScript mirror of the backend Pydantic schemas.
 *
 * Quiz    → tools_educational.py  QuizOutput / QuizQuestion
 * Roadmap → tools_ecosystem.py   RoadmapOutput / RoadmapMilestone
 */

// ── Quiz ─────────────────────────────────────────────────────────────────────

export interface QuizQuestion {
  id: number;
  /** Farsi question text */
  question: string;
  /** Keys are Persian letters: الف ب ج د */
  choices: Record<string, string>;
  /** One of: الف | ب | ج | د */
  correct_answer: string;
  /** Farsi explanation shown after the student submits */
  explanation: string;
}

export interface QuizData {
  topic: string;
  student_level: "beginner" | "intermediate" | "advanced" | string;
  level_label: string;
  questions: QuizQuestion[];
}

// ── Roadmap ───────────────────────────────────────────────────────────────────

export interface RoadmapMilestone {
  milestone_number: number;
  /** Farsi week range, e.g. "هفته ۱ تا ۲" */
  week_range: string;
  /** Farsi title */
  title: string;
  /** Farsi description paragraph */
  description: string;
  /** Farsi topic names */
  topics: string[];
  /** Farsi mini-project description */
  practical_project: string;
  /** Farsi "you should now be able to…" */
  completion_check: string;
}

export interface RoadmapData {
  career_goal: string;
  total_weeks: number;
  level_label: string;
  milestones: RoadmapMilestone[];
  /** Farsi — what the student achieves overall */
  final_outcome: string;
}

// ── Discriminated union returned by the parser ────────────────────────────────

export type StructuredPayload =
  | { type: "quiz"; data: QuizData; before: string; after: string }
  | { type: "roadmap"; data: RoadmapData; before: string; after: string };
