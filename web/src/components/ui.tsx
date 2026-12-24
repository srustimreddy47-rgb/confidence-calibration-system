import { NavLink } from "react-router-dom";
import type { ReactNode } from "react";

/* ---------------------------------------------------------------- atoms -- */

export function Card({ title, right, children, className = "" }: {
  title?: ReactNode; right?: ReactNode; children: ReactNode; className?: string;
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

export function StatTile({ label, value, sub, tone = "ink" }: {
  label: string; value: ReactNode; sub?: ReactNode; tone?: "ink" | "good" | "bad";
}) {
  const color = tone === "good" ? "text-teal-600"
    : tone === "bad" ? "text-[#b42318]" : "text-ink";
  const slug = label.toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
  return (
    <div data-testid={`tile-${slug}`}
         className="rounded-lg border border-line bg-white px-[18px] py-4">
      <div className="font-mono text-[10px] tracking-[0.08em] text-faint">{label}</div>
      <div data-testid="tile-value"
           className={`tabular mt-2 font-mono text-[32px] leading-none font-semibold tracking-tight ${color}`}>
        {value}
      </div>
      {sub && <div className="mt-2.5 text-[11.5px] leading-snug text-muted">{sub}</div>}
    </div>
  );
}

export function Button({ children, onClick, variant = "primary", disabled, type = "button" }: {
  children: ReactNode; onClick?: () => void;
  variant?: "primary" | "ghost"; disabled?: boolean; type?: "button" | "submit";
}) {
  const base = "rounded-md px-4 py-2 text-[13px] font-medium transition disabled:opacity-50 disabled:cursor-not-allowed";
  const style = variant === "primary"
    ? "bg-teal-500 text-white hover:bg-[#007c76]"
    : "border border-[#d3d9d8] bg-white text-[#2c3a38] hover:bg-[#fafbfa]";
  return (
    <button type={type} onClick={onClick} disabled={disabled} className={`${base} ${style}`}>
      {children}
    </button>
  );
}

export function Select({ label, value, onChange, options, hint }: {
  label?: string; value: string; onChange: (v: string) => void;
  options: { value: string; label: string }[]; hint?: string;
}) {
  return (
    <label className="block">
      {label && <span className="text-[12.5px] font-medium text-[#3d4a48]">{label}</span>}
      <select
        value={value}
        onChange={(e) => onChange(e.target.value)}
        className={`${label ? "mt-1.5 " : ""}w-full rounded-md border border-[#d3d9d8] bg-white px-3 py-2.5 font-mono text-[13px] outline-none focus:border-teal-500`}
      >
        {options.map((o) => <option key={o.value} value={o.value}>{o.label}</option>)}
      </select>
      {hint && <span className="mt-1.5 block text-[11.5px] leading-snug text-[#7f8c8a]">{hint}</span>}
    </label>
  );
}

export function Grade({ grade }: { grade: string | null | undefined }) {
  if (!grade) return <span className="text-faint">—</span>;
  const good = grade === "A" || grade === "B";
  return (
    <span className={`font-mono font-semibold ${good ? "text-teal-600" : "text-[#b42318]"}`}>
      {grade}
    </span>
  );
}

export function Banner({ tone, title, children }: {
  tone: "warn" | "info" | "error"; title?: string; children: ReactNode;
}) {
  const map = {
    warn: "border-[#f2d9c6] bg-[#fdf4ef] text-[#6b4a2c]",
    info: "border-[#cfe0e9] bg-[#f0f6f9] text-[#3f5460]",
    error: "border-[#f3cfcb] bg-[#fdeceb] text-[#7c2d26]",
  }[tone];
  return (
    <div className={`rounded-md border px-3.5 py-3 ${map}`}>
      {title && <div className="text-[12px] font-semibold">{title}</div>}
      <div className={`text-[12px] leading-relaxed ${title ? "mt-1.5" : ""}`}>{children}</div>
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
  new: <><path d="M12 5v14" /><path d="M5 12h14" /></>,
  overview: <><rect x="3" y="3" width="7" height="7" /><rect x="14" y="3" width="7" height="7" /><rect x="3" y="14" width="7" height="7" /><rect x="14" y="14" width="7" height="7" /></>,
  ba: <><path d="M12 3v18" /><path d="M5 8l3-3 3 3" /><path d="M19 16l-3 3-3-3" /></>,
  threshold: <><path d="M4 12h16" /><circle cx="14" cy="12" r="3" /></>,
  errors: <><path d="M12 9v4" /><path d="M12 17h.01" /><path d="M10.3 4l-7.4 13a2 2 0 0 0 1.7 3h14.8a2 2 0 0 0 1.7-3l-7.4-13a2 2 0 0 0-3.4 0z" /></>,
  conformal: <><circle cx="12" cy="12" r="8" /><path d="M12 8v4l3 2" /></>,
  leaderboard: <><path d="M4 20V10" /><path d="M12 20V4" /><path d="M20 20v-6" /></>,
  report: <><path d="M4 5h16" /><path d="M4 11h16" /><path d="M4 17h9" /></>,
};

function Item({ to, icon, children, end }: {
  to: string; icon: string; children: ReactNode; end?: boolean;
}) {
  return (
    <NavLink
      to={to}
      end={end}
      className={({ isActive }) =>
        `flex items-center gap-3 rounded-md px-2.5 py-2.5 text-[13.5px] transition ${
          isActive ? "bg-[#1d3b38] font-medium text-white" : "text-[#cfdcda] hover:bg-[#17302e]"
        }`
      }
    >
      {({ isActive }) => (
        <>
          <svg width="17" height="17" viewBox="0 0 24 24" fill="none"
               stroke={isActive ? "#2fb3a8" : "#7d9b98"} strokeWidth="1.9"
               strokeLinecap="round" strokeLinejoin="round">
            {ICONS[icon]}
          </svg>
          {children}
        </>
      )}
    </NavLink>
  );
}

export function Rail({ run }: { run?: { id: string; dataset_name: string; model: string; split: { train: number; calibration: number; test: number } | null } | null }) {
  const id = run?.id;
  return (
    <nav className="flex w-[232px] shrink-0 flex-col bg-teal-900 py-5 text-[#cfdcda]">
      <div className="flex items-center gap-3 px-5 pb-6">
        <svg width="26" height="26" viewBox="0 0 24 24" fill="none" stroke="#2fb3a8" strokeWidth="1.9" strokeLinecap="round">
          <path d="M3 21 L21 3" /><rect x="3" y="13" width="4" height="8" />
          <rect x="9" y="9" width="4" height="12" /><rect x="15" y="14" width="4" height="7" />
        </svg>
        <div>
          <div className="text-[14.5px] font-semibold tracking-tight text-white">Calibrate</div>
          <div className="font-mono text-[10.5px] text-[#6f8b88]">v2.1.0</div>
        </div>
      </div>

      <div className="px-5 pb-2 font-mono text-[10px] tracking-[0.09em] text-[#5d7a77]">ANALYSIS</div>
      <div className="flex flex-col gap-0.5 px-3">
        <Item to="/" icon="new" end>New run</Item>
        {id && <>
          <Item to={`/runs/${id}`} icon="overview" end>Overview</Item>
          <Item to={`/runs/${id}/before-after`} icon="ba">Before / After</Item>
          <Item to={`/runs/${id}/threshold`} icon="threshold">Threshold explorer</Item>
          <Item to={`/runs/${id}/errors`} icon="errors">Error analysis</Item>
          <Item to={`/runs/${id}/conformal`} icon="conformal">Conformal prediction</Item>
          <Item to={`/runs/${id}/report`} icon="report">Report</Item>
        </>}
        <Item to="/leaderboard" icon="leaderboard">Leaderboard</Item>
      </div>

      <div className="grow" />

      {run && (
        <div className="mx-3 rounded-md bg-[#182f2d] p-3">
          <div className="font-mono text-[9.5px] tracking-[0.09em] text-[#6f8b88]">CURRENT RUN</div>
          <div className="mt-1.5 truncate text-[12.5px] text-[#e6efee]" title={run.dataset_name}>
            {run.dataset_name}
          </div>
          <div className="font-mono text-[11px] leading-relaxed text-[#7d9b98]">
            {run.model}
            {run.split && <><br />{run.split.train} / {run.split.calibration} / {run.split.test}</>}
          </div>
        </div>
      )}
    </nav>
  );
}

export function PageHeader({ title, subtitle, children }: {
  title: string; subtitle?: string; children?: ReactNode;
}) {
  return (
    <header className="flex items-end justify-between border-b border-line bg-white px-8 pb-4 pt-6">
      <div>
        <h1 className="text-[23px] font-semibold tracking-tight">{title}</h1>
        {subtitle && <p className="mt-1 text-[13px] text-[#5f6f6d]">{subtitle}</p>}
      </div>
      {children && <div className="flex items-center gap-2.5">{children}</div>}
    </header>
  );
}

export const fmt = (v: number | null | undefined, digits = 4) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : v.toFixed(digits);

export const pct = (v: number | null | undefined) =>
  v === null || v === undefined || Number.isNaN(v) ? "—" : `${Math.round(v * 100)}%`;
