"use client";

import { useState } from "react";
import type { QuizData, QuizQuestion } from "@/types/structured";

interface QuizCardProps {
  quiz: QuizData;
}

// ── constants ─────────────────────────────────────────────────────────────────

const CHOICE_KEYS = ["الف", "ب", "ج", "د"] as const;

const LEVEL_COLORS: Record<string, string> = {
  مبتدی:      "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-300",
  متوسط:      "bg-amber-100 text-amber-800 dark:bg-amber-900/40 dark:text-amber-300",
  پیشرفته:    "bg-purple-100 text-purple-800 dark:bg-purple-900/40 dark:text-purple-300",
};

// ── Single question card ───────────────────────────────────────────────────────

interface QuestionCardProps {
  question: QuizQuestion;
  index: number;
  selected: string | undefined;
  onSelect: (key: string) => void;
  isSubmitted: boolean;
}

function QuestionCard({
  question,
  index,
  selected,
  onSelect,
  isSubmitted,
}: QuestionCardProps) {
  const isCorrect = selected === question.correct_answer;

  return (
    <div
      dir="rtl"
      className={[
        "rounded-2xl border p-4 transition-colors",
        isSubmitted
          ? isCorrect
            ? "border-emerald-300 bg-emerald-50 dark:border-emerald-800 dark:bg-emerald-900/20"
            : "border-red-300 bg-red-50 dark:border-red-800 dark:bg-red-900/20"
          : "border-zinc-200 bg-white dark:border-zinc-700 dark:bg-zinc-800/60",
      ].join(" ")}
    >
      {/* Question header */}
      <div className="mb-3 flex items-start gap-3">
        <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-zinc-100 text-xs font-bold text-zinc-600 dark:bg-zinc-700 dark:text-zinc-300">
          {index + 1}
        </span>
        <p className="text-sm font-medium leading-7 text-zinc-800 dark:text-zinc-100">
          {question.question}
        </p>
      </div>

      {/* Choices */}
      <div className="flex flex-col gap-2 pr-10">
        {CHOICE_KEYS.filter((k) => question.choices[k] !== undefined).map(
          (key) => {
            const isThisSelected = selected === key;
            const isThisCorrect = key === question.correct_answer;

            let choiceClass =
              "border-zinc-200 bg-zinc-50 hover:border-zinc-300 dark:border-zinc-700 dark:bg-zinc-900/40 dark:hover:border-zinc-600";
            if (isSubmitted) {
              if (isThisCorrect) {
                choiceClass =
                  "border-emerald-400 bg-emerald-50 dark:border-emerald-600 dark:bg-emerald-900/30";
              } else if (isThisSelected && !isThisCorrect) {
                choiceClass =
                  "border-red-400 bg-red-50 dark:border-red-600 dark:bg-red-900/30";
              } else {
                choiceClass =
                  "border-zinc-200 bg-zinc-50 opacity-60 dark:border-zinc-700 dark:bg-zinc-900/40";
              }
            } else if (isThisSelected) {
              choiceClass =
                "border-emerald-500 bg-emerald-50 ring-2 ring-emerald-200 dark:border-emerald-500 dark:bg-emerald-900/30 dark:ring-emerald-800";
            }

            return (
              <label
                key={key}
                className={[
                  "flex cursor-pointer items-start gap-3 rounded-xl border px-3 py-2.5 transition-all",
                  choiceClass,
                  isSubmitted ? "cursor-default" : "",
                ].join(" ")}
              >
                {/* Custom radio */}
                <div className="relative mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center">
                  <input
                    type="radio"
                    name={`q-${question.id}`}
                    value={key}
                    checked={isThisSelected}
                    disabled={isSubmitted}
                    onChange={() => !isSubmitted && onSelect(key)}
                    className="sr-only"
                  />
                  <div
                    className={[
                      "flex h-5 w-5 items-center justify-center rounded-full border-2 transition-colors",
                      isThisSelected
                        ? "border-emerald-500 bg-emerald-500"
                        : "border-zinc-300 bg-white dark:border-zinc-600 dark:bg-zinc-800",
                      isSubmitted && isThisCorrect && !isThisSelected
                        ? "border-emerald-500"
                        : "",
                    ].join(" ")}
                  >
                    {isThisSelected && (
                      <div className="h-2 w-2 rounded-full bg-white" />
                    )}
                  </div>
                </div>

                {/* Choice key + text */}
                <div className="flex flex-1 items-center gap-2">
                  <span className="min-w-[1.5rem] text-xs font-bold text-zinc-500 dark:text-zinc-400">
                    {key}
                  </span>
                  <span className="text-sm leading-6 text-zinc-700 dark:text-zinc-200">
                    {question.choices[key]}
                  </span>

                  {/* Result icon (after submit) */}
                  {isSubmitted && (
                    <>
                      {isThisCorrect && (
                        <span className="mr-auto text-emerald-600 dark:text-emerald-400">
                          ✓
                        </span>
                      )}
                      {isThisSelected && !isThisCorrect && (
                        <span className="mr-auto text-red-500 dark:text-red-400">
                          ✗
                        </span>
                      )}
                    </>
                  )}
                </div>
              </label>
            );
          }
        )}
      </div>

      {/* Explanation (shown after submit) */}
      {isSubmitted && (
        <div
          dir="rtl"
          className={[
            "mt-4 rounded-xl px-4 py-3 text-xs leading-6",
            isCorrect
              ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/30 dark:text-emerald-200"
              : "bg-amber-50 text-amber-800 dark:bg-amber-900/20 dark:text-amber-200",
          ].join(" ")}
        >
          <span className="ml-1 font-semibold">
            {isCorrect ? "✓ درست!" : `✗ پاسخ صحیح: ${question.correct_answer}`}
          </span>
          {question.explanation}
        </div>
      )}
    </div>
  );
}

// ── Score badge ───────────────────────────────────────────────────────────────

function ScoreBadge({ score, total }: { score: number; total: number }) {
  const pct = Math.round((score / total) * 100);
  const color =
    pct === 100
      ? "bg-emerald-500"
      : pct >= 66
      ? "bg-amber-500"
      : "bg-red-500";
  const label =
    pct === 100
      ? "عالی! همه پاسخ‌ها درست بودند 🎉"
      : pct >= 66
      ? "خوب بود! می‌توانید بهتر هم بشوید 💪"
      : "ادامه تمرین لازم است — دوباره مرور کنید 📚";

  return (
    <div
      dir="rtl"
      className="flex items-center gap-4 rounded-2xl border border-zinc-200 bg-white p-4 dark:border-zinc-700 dark:bg-zinc-800"
    >
      {/* Circular score */}
      <div
        className={`flex h-14 w-14 shrink-0 items-center justify-center rounded-full text-white text-lg font-bold shadow ${color}`}
      >
        {score}/{total}
      </div>
      <div>
        <p className="font-semibold text-zinc-800 dark:text-zinc-100">
          نتیجه آزمون
        </p>
        <p className="mt-0.5 text-sm text-zinc-500 dark:text-zinc-400">
          {label}
        </p>
      </div>
    </div>
  );
}

// ── Main QuizCard ─────────────────────────────────────────────────────────────

export function QuizCard({ quiz }: QuizCardProps) {
  const [answers, setAnswers] = useState<Record<number, string>>({});
  const [submitted, setSubmitted] = useState(false);

  const allAnswered =
    quiz.questions.length > 0 &&
    quiz.questions.every((q) => answers[q.id] !== undefined);

  const score = submitted
    ? quiz.questions.filter((q) => answers[q.id] === q.correct_answer).length
    : 0;

  function handleSelect(questionId: number, key: string) {
    if (submitted) return;
    setAnswers((prev) => ({ ...prev, [questionId]: key }));
  }

  function handleSubmit() {
    if (allAnswered) setSubmitted(true);
  }

  function handleReset() {
    setAnswers({});
    setSubmitted(false);
  }

  const levelClass =
    LEVEL_COLORS[quiz.level_label] ??
    "bg-zinc-100 text-zinc-700 dark:bg-zinc-700 dark:text-zinc-200";

  return (
    <div
      dir="rtl"
      className="my-2 w-full space-y-4 rounded-3xl border border-zinc-200 bg-zinc-50 p-5 shadow-sm dark:border-zinc-700 dark:bg-zinc-900/50"
    >
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-base font-bold text-zinc-800 dark:text-zinc-100">
            📝 آزمون: {quiz.topic}
          </h3>
          <p className="mt-0.5 text-xs text-zinc-500 dark:text-zinc-400">
            {quiz.questions.length} سوال چهارگزینه‌ای
          </p>
        </div>
        <span
          className={`rounded-full px-3 py-1 text-xs font-medium ${levelClass}`}
        >
          {quiz.level_label}
        </span>
      </div>

      {/* Questions */}
      <div className="space-y-4">
        {quiz.questions.map((q, idx) => (
          <QuestionCard
            key={q.id}
            question={q}
            index={idx}
            selected={answers[q.id]}
            onSelect={(key) => handleSelect(q.id, key)}
            isSubmitted={submitted}
          />
        ))}
      </div>

      {/* Score (after submit) */}
      {submitted && <ScoreBadge score={score} total={quiz.questions.length} />}

      {/* Action buttons */}
      <div className="flex justify-start gap-3" dir="rtl">
        {!submitted ? (
          <button
            type="button"
            disabled={!allAnswered}
            onClick={handleSubmit}
            className="rounded-xl bg-emerald-600 px-6 py-2.5 text-sm font-semibold text-white shadow transition hover:bg-emerald-700 active:scale-95 disabled:cursor-not-allowed disabled:opacity-50"
          >
            ثبت پاسخ‌ها
          </button>
        ) : (
          <button
            type="button"
            onClick={handleReset}
            className="rounded-xl border border-zinc-300 bg-white px-5 py-2.5 text-sm font-medium text-zinc-700 shadow-sm transition hover:bg-zinc-50 dark:border-zinc-600 dark:bg-zinc-800 dark:text-zinc-200 dark:hover:bg-zinc-700"
          >
            🔄 تلاش مجدد
          </button>
        )}
        {!allAnswered && !submitted && (
          <span className="self-center text-xs text-zinc-400">
            لطفاً به همه سوالات پاسخ دهید
          </span>
        )}
      </div>
    </div>
  );
}
