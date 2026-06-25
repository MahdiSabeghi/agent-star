"use client";

export type StudentLevel = "beginner" | "intermediate" | "advanced";

interface LevelSelectorProps {
  value: StudentLevel;
  onChange: (level: StudentLevel) => void;
  disabled?: boolean;
}

const LEVELS: { value: StudentLevel; label: string; emoji: string; desc: string }[] = [
  {
    value: "beginner",
    label: "مبتدی",
    emoji: "🌱",
    desc: "توضیحات ساده با مثال‌های پایه",
  },
  {
    value: "intermediate",
    label: "متوسط",
    emoji: "⚡",
    desc: "الگوها و معماری حرفه‌ای",
  },
  {
    value: "advanced",
    label: "پیشرفته",
    emoji: "🔥",
    desc: "بهینه‌سازی عمیق و جزئیات موتور",
  },
];

export function LevelSelector({ value, onChange, disabled }: LevelSelectorProps) {
  return (
    <div className="flex items-center gap-2" dir="rtl">
      <span className="text-xs font-medium text-zinc-500 dark:text-zinc-400 whitespace-nowrap">
        سطح شما:
      </span>
      <div className="flex rounded-xl border border-zinc-200 bg-white p-0.5 dark:border-zinc-700 dark:bg-zinc-800">
        {LEVELS.map((lvl) => (
          <button
            key={lvl.value}
            type="button"
            disabled={disabled}
            title={lvl.desc}
            onClick={() => onChange(lvl.value)}
            className={`
              flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-xs font-medium
              transition-all duration-150
              ${
                value === lvl.value
                  ? "bg-emerald-600 text-white shadow-sm"
                  : "text-zinc-600 hover:text-zinc-900 dark:text-zinc-400 dark:hover:text-zinc-100"
              }
              disabled:cursor-not-allowed disabled:opacity-60
            `}
          >
            <span>{lvl.emoji}</span>
            <span>{lvl.label}</span>
          </button>
        ))}
      </div>
    </div>
  );
}
