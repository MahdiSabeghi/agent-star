"use client";

import { useState } from "react";
import type { RoadmapData, RoadmapMilestone } from "@/types/structured";

interface RoadmapTimelineProps {
  roadmap: RoadmapData;
}

// ── palette — one colour per milestone (cycles after 6) ──────────────────────

const NODE_COLORS = [
  { dot: "bg-emerald-500", ring: "ring-emerald-300 dark:ring-emerald-700", text: "text-emerald-700 dark:text-emerald-300", badge: "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-300" },
  { dot: "bg-sky-500",     ring: "ring-sky-300 dark:ring-sky-700",         text: "text-sky-700 dark:text-sky-300",         badge: "bg-sky-100 text-sky-800 dark:bg-sky-900/40 dark:text-sky-300" },
  { dot: "bg-violet-500",  ring: "ring-violet-300 dark:ring-violet-700",   text: "text-violet-700 dark:text-violet-300",   badge: "bg-violet-100 text-violet-800 dark:bg-violet-900/40 dark:text-violet-300" },
  { dot: "bg-amber-500",   ring: "ring-amber-300 dark:ring-amber-700",     text: "text-amber-700 dark:text-amber-300",     badge: "bg-amber-100 text-amber-800 dark:bg-amber-900/40 dark:text-amber-300" },
  { dot: "bg-rose-500",    ring: "ring-rose-300 dark:ring-rose-700",       text: "text-rose-700 dark:text-rose-300",       badge: "bg-rose-100 text-rose-800 dark:bg-rose-900/40 dark:text-rose-300" },
  { dot: "bg-teal-500",    ring: "ring-teal-300 dark:ring-teal-700",       text: "text-teal-700 dark:text-teal-300",       badge: "bg-teal-100 text-teal-800 dark:bg-teal-900/40 dark:text-teal-300" },
];

function nodeColor(index: number) {
  return NODE_COLORS[index % NODE_COLORS.length];
}

// ── Milestone card ────────────────────────────────────────────────────────────

interface MilestoneCardProps {
  milestone: RoadmapMilestone;
  index: number;
  isLast: boolean;
}

function MilestoneCard({ milestone, index, isLast }: MilestoneCardProps) {
  const [expanded, setExpanded] = useState(index === 0);
  const color = nodeColor(index);

  return (
    /* RTL row: connector line on the RIGHT, content on the LEFT */
    <div className="flex gap-4" dir="rtl">
      {/* ── Timeline rail (right side in RTL) ─────────────────────────── */}
      <div className="flex flex-col items-center">
        {/* Node dot */}
        <div
          className={[
            "flex h-9 w-9 shrink-0 items-center justify-center rounded-full",
            "ring-4",
            color.dot,
            color.ring,
            "text-white text-xs font-bold shadow-md",
          ].join(" ")}
        >
          {milestone.milestone_number}
        </div>

        {/* Vertical connector to next node */}
        {!isLast && (
          <div className="my-1 w-0.5 flex-1 bg-gradient-to-b from-zinc-300 to-zinc-200 dark:from-zinc-600 dark:to-zinc-700" />
        )}
      </div>

      {/* ── Card content ─────────────────────────────────────────────── */}
      <div className="mb-6 flex-1">
        {/* Clickable header */}
        <button
          type="button"
          onClick={() => setExpanded((v) => !v)}
          className="flex w-full items-start justify-between gap-3 rounded-2xl border border-zinc-200 bg-white px-4 py-3 text-right shadow-sm transition hover:shadow-md dark:border-zinc-700 dark:bg-zinc-800/80"
          aria-expanded={expanded}
        >
          <div className="flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <h4 className={`text-sm font-bold leading-snug ${color.text}`}>
                {milestone.title}
              </h4>
              <span className="rounded-full bg-zinc-100 px-2 py-0.5 text-[10px] text-zinc-500 dark:bg-zinc-700 dark:text-zinc-400">
                {milestone.week_range}
              </span>
            </div>
            <p className="mt-1 line-clamp-2 text-xs leading-5 text-zinc-500 dark:text-zinc-400">
              {milestone.description}
            </p>
          </div>
          <span
            className={`mt-0.5 text-zinc-400 transition-transform duration-200 ${expanded ? "rotate-90" : ""}`}
          >
            ‹
          </span>
        </button>

        {/* Expanded body */}
        {expanded && (
          <div className="mt-2 space-y-3 rounded-2xl border border-zinc-100 bg-zinc-50 px-4 py-4 dark:border-zinc-700/50 dark:bg-zinc-900/40">
            {/* Topics */}
            {milestone.topics.length > 0 && (
              <div>
                <p className="mb-2 text-[11px] font-semibold uppercase tracking-wide text-zinc-400 dark:text-zinc-500">
                  موضوعات
                </p>
                <div className="flex flex-wrap gap-1.5">
                  {milestone.topics.map((t, ti) => (
                    <span
                      key={ti}
                      className={`rounded-full px-2.5 py-0.5 text-xs font-medium ${color.badge}`}
                    >
                      {t}
                    </span>
                  ))}
                </div>
              </div>
            )}

            {/* Practical project */}
            <div className="rounded-xl bg-white px-3 py-2.5 shadow-sm dark:bg-zinc-800">
              <p className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-zinc-400 dark:text-zinc-500">
                پروژه عملی 🛠
              </p>
              <p className="text-xs leading-6 text-zinc-700 dark:text-zinc-300">
                {milestone.practical_project}
              </p>
            </div>

            {/* Completion check */}
            <div className="flex gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-3 py-2.5 dark:border-emerald-800 dark:bg-emerald-900/20">
              <span className="mt-0.5 text-base">✅</span>
              <p className="text-xs leading-6 text-emerald-800 dark:text-emerald-200">
                {milestone.completion_check}
              </p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}

// ── Main RoadmapTimeline ──────────────────────────────────────────────────────

export function RoadmapTimeline({ roadmap }: RoadmapTimelineProps) {
  const levelClass =
    roadmap.level_label === "مبتدی"
      ? "bg-emerald-100 text-emerald-800 dark:bg-emerald-900/40 dark:text-emerald-300"
      : roadmap.level_label === "متوسط"
      ? "bg-amber-100 text-amber-800 dark:bg-amber-900/40 dark:text-amber-300"
      : "bg-purple-100 text-purple-800 dark:bg-purple-900/40 dark:text-purple-300";

  return (
    <div
      dir="rtl"
      className="my-2 w-full rounded-3xl border border-zinc-200 bg-white p-5 shadow-sm dark:border-zinc-700 dark:bg-zinc-900/50"
    >
      {/* ── Header ─────────────────────────────────────────────────── */}
      <div className="mb-6 flex flex-wrap items-start justify-between gap-3">
        <div>
          <h3 className="text-base font-bold text-zinc-800 dark:text-zinc-100">
            🗺️ نقشه‌راه: {roadmap.career_goal}
          </h3>
          <p className="mt-1 text-xs text-zinc-500 dark:text-zinc-400">
            {roadmap.milestones.length} مرحله  •  {roadmap.total_weeks} هفته
          </p>
        </div>
        <span
          className={`rounded-full px-3 py-1 text-xs font-medium ${levelClass}`}
        >
          {roadmap.level_label}
        </span>
      </div>

      {/* ── Timeline ───────────────────────────────────────────────── */}
      <div>
        {roadmap.milestones.map((m, idx) => (
          <MilestoneCard
            key={m.milestone_number}
            milestone={m}
            index={idx}
            isLast={idx === roadmap.milestones.length - 1}
          />
        ))}
      </div>

      {/* ── Final outcome ──────────────────────────────────────────── */}
      {roadmap.final_outcome && (
        <div
          dir="rtl"
          className="mt-4 flex gap-3 rounded-2xl border border-emerald-200 bg-gradient-to-l from-emerald-50 to-white px-4 py-4 dark:border-emerald-800 dark:from-emerald-900/20 dark:to-zinc-900/50"
        >
          <span className="text-2xl">🏆</span>
          <div>
            <p className="mb-1 text-xs font-semibold uppercase tracking-wide text-emerald-600 dark:text-emerald-400">
              نتیجه نهایی
            </p>
            <p className="text-sm leading-7 text-zinc-700 dark:text-zinc-200">
              {roadmap.final_outcome}
            </p>
          </div>
        </div>
      )}
    </div>
  );
}
