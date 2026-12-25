import { useState, useRef } from "react";
import { NavLink } from "react-router-dom";
import type { ReactNode } from "react";

/* ---------------------------------------------------------------- atoms -- */

export function Card({
  title,
  right,
  children,
  className = "",
}: {
  title?: ReactNode;
  right?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`rounded-lg border border-line bg-white ${className}`}>
      {title && (
        <header className="flex items-center gap-3 border-b border-[#edf0ef] px-5 py-3.5">
          <h2 className="text-[13.5px] font-semibold">{title}</h2>
          {right && <div className="ml-auto">{right}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function StatTile({
  label,
  value,
  sub,
  tone = "ink",
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  tone?: "ink" | "good" | "bad";
}) {
  const color =
    tone === "good"
      ? "text-teal-600"
      : tone === "bad"
        ? "text-[#b42318]"
        : "text-ink";
  const slug = label
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");
  return (
    <div
      data-testid={`tile-${slug}`}
      className="rounded-lg border border-line bg-white px-[18px] py-4"
    >
      <div className="font-mono text-[10px] tracking-[0.08em] text-faint">
        {label}
      </div>
      <div
        data-testid="tile-value"
        className={`tabular mt-2 font-mono text-[32px] leading-none font-semibold tracking-tight ${color}`}
      >
        {value}
      </div>
      {sub && (
        <div className="mt-2.5 text-[11.5px] leading-snug text-muted">
          {sub}
        </div>
      )}
    </div>
  );
}

export function Button({
  children,
  onClick,
  variant = "primary",
  disabled,
  type = "button",
}: {
  children: ReactNode;
  onClick?: () => void;
  variant?: "primary" | "ghost";
  disabled?: boolean;
  type?: "button" | "submit";
}) {
  const base =
    "rounded-md px-4 py-2 text-[13px] font-medium transition disabled:opacity-50 disabled:cursor-not-allowed";
  const style =
    variant === "primary"
      ? "bg-teal-500 text-white hover:bg-[#007c76]"
      : "border border-[#d3d9d8] bg-white text-[#2c3a38] hover:bg-[#fafbfa]";
  return (
    <button
      type={type}
      onClick={onClick}
      disabled={disabled}
      className={`${base} ${style}`}
    >
      {children}
    </button>
  );
}

export function Select({
  label,
  value,
  onChange,
  options,
  hint,
}: {
  label?: string;
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
  hint?: string;
}) {
  return (
    <label className="block">
      {label && (
        <span className="text-[12.5px] font-medium text-[#3d4a48]">
          {label}
        </span>
      )}
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className={`${label ? "mt-1.5 " : ""}w-full rounded-md border border-[#d3d9d8] bg-white px-3 py-2.5 font-mono text-[13px] outline-none focus:border-teal-500`}
      >
        {options.map((o) => (
          <option key={o.value} value={o.value}>
            {o.label}
          </option>
        ))}
      </select>
      {hint && (
        <span className="mt-1.5 block text-[11.5px] leading-snug text-[#7f8c8a]">
          {hint}
        </span>
      )}
    </label>
  );
}

export function Grade({ grade }: { grade: string | null | undefined }) {
  if (!grade) return <span className="text-faint">—</span>;
  const good = grade === "A" || grade === "B";
  return (
    <span
      className={`font-mono font-semibold ${good ? "text-teal-600" : "text-[#b42318]"}`}
    >
      {grade}
    </span>
  );
}

export function Banner({
  tone,
  title,
  children,
}: {
  tone: "warn" | "info" | "error";
  title?: string;
  children: ReactNode;
}) {
  const map = {
    warn: "border-[#f2d9c6] bg-[#fdf4ef] text-[#6b4a2c]",
    info: "border-[#cfe0e9] bg-[#f0f6f9] text-[#3f5460]",
    error: "border-[#f3cfcb] bg-[#fdeceb] text-[#7c2d26]",
  }[tone];
  return (
    <div className={`rounded-md border px-3.5 py-3 ${map}`}>
      {title && <div className="text-[12px] font-semibold">{title}</div>}
      <div className={`text-[12px] leading-relaxed ${title ? "mt-1.5" : ""}`}>
        {children}
      </div>
    </div>
  );
}

export function Spinner({ label }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 text-[13px] text-muted">
      <span className="inline-block h-4 w-4 animate-spin rounded-full border-2 border-[#d5dedd] border-t-teal-500" />
      {label}
    </div>
  );
}

export function Empty({ children }: { children: ReactNode }) {
  return (
    <div className="rounded-lg border border-dashed border-[#c4cecd] bg-white/60 px-6 py-12 text-center text-[13px] text-muted">
      {children}
    </div>
  );
}

/* ------------------------------------------------------------------ rail -- */

const ICONS: Record<string, JSX.Element> = {
  new: (
    <>
      <path d="M12 5v14" />
      <path d="M5 12h14" />
    </>
  ),
  overview: (
    <>
      <rect x="3" y="3" width="7" height="7" />
      <rect x="14" y="3" width="7" height="7" />
      <rect x="3" y="14" width="7" height="7" />
      <rect x="14" y="14" width="7" height="7" />
    </>
  ),
  ba: (
    <>
      <path d="M12 3v18" />
      <path d="M5 8l3-3 3 3" />
      <path d="M19 16l-3 3-3-3" />
    </>
  ),
  threshold: (
    <>
      <path d="M4 12h16" />
      <circle cx="14" cy="12" r="3" />
    </>
  ),
  errors: (
    <>
      <path d="M12 9v4" />
      <path d="M12 17h.01" />
      <path d="M10.3 4l-7.4 13a2 2 0 0 0 1.7 3h14.8a2 2 0 0 0 1.7-3l-7.4-13a2 2 0 0 0-3.4 0z" />
    </>
  ),
  conformal: (
    <>
      <circle cx="12" cy="12" r="8" />
      <path d="M12 8v4l3 2" />
    </>
  ),
  leaderboard: (
    <>
      <path d="M4 20V10" />
      <path d="M12 20V4" />
      <path d="M20 20v-6" />
    </>
  ),
  report: (
    <>
      <path d="M4 5h16" />
      <path d="M4 11h16" />
      <path d="M4 17h9" />
    </>
  ),
};

function Item({
  to,
  icon,
  children,
  end,
}: {
  to: string;
  icon: string;
  children: ReactNode;
  end?: boolean;
}) {
  return (
    <NavLink
      to={to}
      end={end}
      className={({ isActive }) =>
        `flex items-center gap-3 rounded-md px-2.5 py-2.5 text-[13.5px] transition ${
          isActive
            ? "bg-[#1d3b38] font-medium text-white"
            : "text-[#cfdcda] hover:bg-[#17302e]"
        }`
      }
    >
      {({ isActive }) => (
        <>
          <svg
            width="17"
            height="17"
            viewBox="0 0 24 24"
            fill="none"
            stroke={isActive ? "#2fb3a8" : "#7d9b98"}
            strokeWidth="1.9"
            strokeLinecap="round"
            strokeLinejoin="round"
          >
            {ICONS[icon]}
          </svg>
          {children}
        </>
      )}
    </NavLink>
  );
}

export function Rail({
  run,
}: {
  run?: {
    id: string;
    dataset_name: string;
    model: string;
    split: { train: number; calibration: number; test: number } | null;
  } | null;
}) {
  const id = run?.id;
  const [dark, setDark] = useState(() =>
    document.documentElement.classList.contains("dark"),
  );
  const guide = useRef<HTMLDialogElement>(null);
  return (
    <nav aria-label="Workspace">
      <div className="topbar">
        <NavLink to="/" className="brand">
          <svg width="35" height="35" viewBox="0 0 36 36" aria-hidden="true">
            <rect width="36" height="36" rx="11" fill="#311948" />
            <path
              d="M8 24Q16 24 18 16T28 8M8 28Q19 28 22 20T28 15"
              fill="none"
              stroke="#c4a1fc"
              strokeWidth="2.4"
              strokeLinecap="round"
            />
            <circle cx="11" cy="12" r="3" fill="#f9c269" />
          </svg>
          Calibrate
        </NavLink>
        <div className="links">
          <Item to="/" icon="new" end>
            New run
          </Item>
          {id && (
            <>
              <Item to={`/runs/${id}`} icon="overview" end>
                Overview
              </Item>
              <Item to={`/runs/${id}/before-after`} icon="ba">
                Before / After
              </Item>
              <Item to={`/runs/${id}/threshold`} icon="threshold">
                Threshold explorer
              </Item>
              <Item to={`/runs/${id}/errors`} icon="errors">
                Error analysis
              </Item>
              <Item to={`/runs/${id}/conformal`} icon="conformal">
                Conformal prediction
              </Item>
              <Item to={`/runs/${id}/report`} icon="report">
                Report
              </Item>
            </>
          )}
          <Item to="/leaderboard" icon="leaderboard">
            Leaderboard
          </Item>
        </div>
        <button
          id="theme"
          role="switch"
          aria-label="Dark mode"
          aria-checked={dark}
          title={dark ? "Switch to light mode" : "Switch to dark mode"}
          onClick={() => {
            const next = !dark;
            setDark(next);
            document.documentElement.classList.toggle("dark", next);
            try {
              localStorage.setItem("calibrate.theme", String(next));
            } catch {
              /* Storage is optional */
            }
          }}
        >
          <svg
            aria-hidden="true"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
          >
            <circle cx="12" cy="12" r="4" />
            <path d="M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1.5 1.5m11 11L19 19M5 19l1.5-1.5m11-11L19 5" />
          </svg>
          <svg
            aria-hidden="true"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinejoin="round"
          >
            <path d="M21 14A9.5 9.5 0 0 1 10 3a9.5 9.5 0 1 0 11 11Z" />
          </svg>
        </button>
        <button className="help" onClick={() => guide.current?.showModal()}>
          <svg
            width="18"
            height="18"
            viewBox="0 0 20 20"
            fill="none"
            stroke="currentColor"
            strokeWidth="1.6"
          >
            <circle cx="10" cy="10" r="8" />
            <path d="M7.5 8a2.5 2.5 0 1 1 4 2Q10 11 10 12m0 1v1.5" />
          </svg>
          Quick guide
        </button>
      </div>
      <dialog ref={guide} aria-label="Quick guide">
        <form method="dialog">
          <button className="float-right px-2" aria-label="Close guide">
            ✕
          </button>
        </form>
        <h2>How to read a run</h2>
        <p>
          When a model predicts 80% for a group of cases, about 8 in 10 should
          be positive. Calibration measures how close those numbers are.
        </p>
        <h3>1. Start with sample data</h3>
        <p>
          Choose New run and keep the defaults. Starting a run compares four
          ways to adjust the same model’s probabilities.
        </p>
        <h3>2. Check the recommendation</h3>
        <p>
          ECE is the average gap across probability groups, weighted by group
          size. MCE is the largest gap. Lower is better. A low ECE can hide poor
          performance on rare events.
        </p>
        <h3>3. Compare the curves</h3>
        <p>
          In Before / After, points near the diagonal indicate good calibration.
          Above it the model underestimates the outcome. Below it the model
          overestimates it.
        </p>
        <p>
          Open Threshold explorer to see how a different cutoff affects missed
          cases and false alarms. Use Report to export your findings.
        </p>
        <form method="dialog">
          <button className="primary">Got it</button>
        </form>
      </dialog>
    </nav>
  );
}

export function PageHeader({
  title,
  subtitle,
  children,
}: {
  title: string;
  subtitle?: string;
  children?: ReactNode;
}) {
  return (
    <header className="flex items-end justify-between border-b border-line bg-white px-8 pb-4 pt-6">
      <div>
        <h1 className="text-[23px] font-semibold tracking-tight">{title}</h1>
        {subtitle && (
          <p className="mt-1 text-[13px] text-[#5f6f6d]">{subtitle}</p>
        )}
      </div>
      {children && <div className="flex items-center gap-2.5">{children}</div>}
    </header>
  );
}

export const fmt = (v: number | null | undefined, digits = 4) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(digits);

export const pct = (v: number | null | undefined) =>
  v === null || v === undefined || Number.isNaN(v)
    ? "—"
    : `${Math.round(v * 100)}%`;
