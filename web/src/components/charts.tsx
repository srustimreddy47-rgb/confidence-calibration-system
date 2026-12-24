import {
  Bar, CartesianGrid, ComposedChart, Legend, Line, ReferenceLine, ResponsiveContainer,
  Tooltip, XAxis, YAxis,
} from "recharts";
import type { BinOut, HistogramBin, ThresholdPoint } from "../types";

/* Palette validated for CVD separation and contrast against a light surface. */
export const TEAL = "#00918a";
export const RUST = "#c05621";
const GRID = "#e8eceb";
const AXIS = "#8a9795";
/** Bar width in px; the density bar is drawn at the same width, behind. */
const BAR = 26;

const axisProps = {
  stroke: "#c3ccca",
  tick: { fill: AXIS, fontSize: 10, fontFamily: "IBM Plex Mono, monospace" },
  tickLine: false,
};

function TooltipBox({ rows, title }: { rows: [string, string][]; title?: string }) {
  return (
    <div className="rounded-md border border-[#d9e0df] bg-white px-3 py-2 shadow-sm">
      {title && <div className="mb-1 font-mono text-[10px] tracking-wide text-[#8a9795]">{title}</div>}
      {rows.map(([k, v]) => (
        <div key={k} className="flex gap-4 text-[11.5px]">
          <span className="text-[#6d7b79]">{k}</span>
          <span className="tabular ml-auto font-mono font-medium">{v}</span>
        </div>
      ))}
    </div>
  );
}

/* ------------------------------------------------------ reliability -------- */

export function ReliabilityChart({ bins, height = 330 }: { bins: BinOut[]; height?: number }) {
  const data = bins.map((b) => ({
    label: `${b.lower.toFixed(1)}–${b.upper.toFixed(1)}`,
    center: (b.lower + b.upper) / 2,
    accuracy: b.mean_accuracy,
    confidence: b.mean_confidence,
    gap: b.gap,
    count: b.count,
  }));
  const maxCount = Math.max(1, ...data.map((d) => d.count));

  return (
    <ResponsiveContainer width="100%" height={height}>
      {/* barGap === -barSize makes the density bar sit BEHIND the accuracy bar
          rather than beside it, so the pair reads as one mark. */}
      <ComposedChart data={data} barGap={-BAR} barCategoryGap="16%"
                     margin={{ top: 8, right: 12, bottom: 26, left: 4 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis
          dataKey="label" {...axisProps} interval={0}
          angle={-40} textAnchor="end" height={54}
          label={{ value: "Predicted confidence", position: "insideBottom", offset: -18,
                   fill: "#6d7b79", fontSize: 11, fontFamily: "IBM Plex Sans, sans-serif" }}
        />
        <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} {...axisProps}
               tickFormatter={(v: number) => v.toFixed(2)} width={40} />
        <Tooltip
          cursor={{ fill: "#16201f", fillOpacity: 0.05 }}
          content={({ active, payload }) => {
            if (!active || !payload?.length) return null;
            const d = payload[0].payload as (typeof data)[number];
            return (
              <TooltipBox
                title={`bin ${d.label}`}
                rows={[
                  ["samples", String(d.count)],
                  ["confidence", d.confidence === null ? "—" : d.confidence.toFixed(4)],
                  ["accuracy", d.accuracy === null ? "—" : d.accuracy.toFixed(4)],
                  ["gap", d.gap === null ? "—" : (d.gap > 0 ? "+" : "") + d.gap.toFixed(4)],
                ]}
              />
            );
          }}
        />
        {/* Sample density, recessive: stops a 2-sample bin reading as loud as a 2000-sample one. */}
        <Bar dataKey={(d: (typeof data)[number]) => (0.22 * d.count) / maxCount}
             fill="#16201f" fillOpacity={0.09} barSize={BAR} isAnimationActive={false}
             name="Samples in bin" legendType="none" />
        <Bar dataKey="accuracy" fill={TEAL} radius={[4, 4, 0, 0]} barSize={BAR}
             name="Observed accuracy" isAnimationActive={false} />
        <Line dataKey="center" stroke="#a8b4b2" strokeWidth={1.5} strokeDasharray="5 4"
              dot={false} name="Perfect calibration" isAnimationActive={false} />
        <Legend verticalAlign="top" align="right" height={26}
                wrapperStyle={{ fontSize: 11.5, fontFamily: "IBM Plex Sans, sans-serif" }} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/* ------------------------------------------------------ threshold sweep ---- */

export function SweepChart({ sweep, threshold, height = 300 }: {
  sweep: ThresholdPoint[]; threshold: number; height?: number;
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={sweep} margin={{ top: 8, right: 16, bottom: 26, left: 4 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="threshold" type="number" domain={[0, 1]}
               ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} {...axisProps}
               tickFormatter={(v: number) => v.toFixed(1)}
               label={{ value: "Decision threshold", position: "insideBottom", offset: -16,
                        fill: "#6d7b79", fontSize: 11, fontFamily: "IBM Plex Sans, sans-serif" }} />
        <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} {...axisProps}
               tickFormatter={(v: number) => v.toFixed(2)} width={40} />
        <Tooltip
          content={({ active, payload }) => {
            if (!active || !payload?.length) return null;
            const d = payload[0].payload as ThresholdPoint;
            return (
              <TooltipBox
                title={`threshold ${d.threshold.toFixed(2)}`}
                rows={[
                  ["precision", d.precision.toFixed(3)],
                  ["recall", d.recall.toFixed(3)],
                  ["f1", d.f1.toFixed(3)],
                ]}
              />
            );
          }}
        />
        <ReferenceLine x={threshold} stroke="#16201f" strokeWidth={1.3}
                       strokeDasharray="4 3" strokeOpacity={0.45} />
        <Line dataKey="precision" stroke={TEAL} strokeWidth={2} dot={false}
              name="Precision" isAnimationActive={false} />
        <Line dataKey="recall" stroke={RUST} strokeWidth={2} dot={false}
              name="Recall" isAnimationActive={false} />
        <Legend verticalAlign="top" align="right" height={26}
                wrapperStyle={{ fontSize: 11.5, fontFamily: "IBM Plex Sans, sans-serif" }} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/* ------------------------------------------------------ confidence hist ---- */

export function ConfidenceHistogram({ bins, height = 280 }: {
  bins: HistogramBin[]; height?: number;
}) {
  const data = bins.map((b) => ({
    label: b.lower.toFixed(2),
    negatives: b.negatives,
    positives: b.positives,
  }));
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={data} margin={{ top: 8, right: 12, bottom: 26, left: 4 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="label" {...axisProps} interval={3}
               label={{ value: "Predicted probability of the positive class",
                        position: "insideBottom", offset: -16, fill: "#6d7b79",
                        fontSize: 11, fontFamily: "IBM Plex Sans, sans-serif" }} />
        <YAxis {...axisProps} width={44} />
        <Tooltip
          cursor={{ fill: "#16201f", fillOpacity: 0.05 }}
          content={({ active, payload, label }) => {
            if (!active || !payload?.length) return null;
            const d = payload[0].payload as (typeof data)[number];
            return (
              <TooltipBox
                title={`p ≈ ${label}`}
                rows={[["true negatives", String(d.negatives)],
                       ["true positives", String(d.positives)]]}
              />
            );
          }}
        />
        <Bar dataKey="negatives" stackId="a" fill="#a8b4b2" name="True negatives (y=0)"
             isAnimationActive={false} />
        <Bar dataKey="positives" stackId="a" fill={TEAL} name="True positives (y=1)"
             radius={[3, 3, 0, 0]} isAnimationActive={false} />
        <Legend verticalAlign="top" align="right" height={26}
                wrapperStyle={{ fontSize: 11.5, fontFamily: "IBM Plex Sans, sans-serif" }} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

/* ------------------------------------------------------ conformal coverage - */

export function ConformalCoverageChart({ rows, target, height = 300 }: {
  rows: { method: string; coverage_class0: number; coverage_class1: number }[];
  target: number; height?: number;
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 34, left: 4 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="method" {...axisProps} interval={0} angle={-18} textAnchor="end" height={48}
               tick={{ fill: AXIS, fontSize: 10.5, fontFamily: "IBM Plex Sans, sans-serif" }} />
        <YAxis domain={[0, 1]} ticks={[0, 0.25, 0.5, 0.75, 1]} {...axisProps}
               tickFormatter={(v: number) => `${Math.round(v * 100)}%`} width={44} />
        <Tooltip
          cursor={{ fill: "#16201f", fillOpacity: 0.05 }}
          content={({ active, payload, label }) => {
            if (!active || !payload?.length) return null;
            const d = payload[0].payload as (typeof rows)[number];
            return (
              <TooltipBox
                title={String(label)}
                rows={[
                  ["coverage (class 0)", `${(d.coverage_class0 * 100).toFixed(1)}%`],
                  ["coverage (class 1)", `${(d.coverage_class1 * 100).toFixed(1)}%`],
                  ["target", `${(target * 100).toFixed(0)}%`],
                ]}
              />
            );
          }}
        />
        <ReferenceLine y={target} stroke="#b45309" strokeWidth={1.4} strokeDasharray="5 4"
                       label={{ value: "target", position: "right", fill: "#b45309", fontSize: 10.5 }} />
        <Bar dataKey="coverage_class0" fill="#a8b4b2" name="Coverage (class 0)" radius={[3, 3, 0, 0]}
             isAnimationActive={false} />
        <Bar dataKey="coverage_class1" fill={TEAL} name="Coverage (class 1)" radius={[3, 3, 0, 0]}
             isAnimationActive={false} />
        <Legend verticalAlign="top" align="right" height={26}
                wrapperStyle={{ fontSize: 11.5, fontFamily: "IBM Plex Sans, sans-serif" }} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}

export function LeaderboardChart({ rows, height = 300 }: {
  rows: { model: string; ece_before: number; ece_after: number }[]; height?: number;
}) {
  return (
    <ResponsiveContainer width="100%" height={height}>
      <ComposedChart data={rows} margin={{ top: 8, right: 12, bottom: 8, left: 4 }}>
        <CartesianGrid stroke={GRID} vertical={false} />
        <XAxis dataKey="model" {...axisProps}
               tick={{ fill: AXIS, fontSize: 11, fontFamily: "IBM Plex Sans, sans-serif" }} />
        <YAxis {...axisProps} width={56} tickFormatter={(v: number) => v.toFixed(3)} />
        <Tooltip
          cursor={{ fill: "#16201f", fillOpacity: 0.05 }}
          content={({ active, payload, label }) => {
            if (!active || !payload?.length) return null;
            const d = payload[0].payload as { ece_before: number; ece_after: number };
            return (
              <TooltipBox
                title={String(label)}
                rows={[["ECE before", d.ece_before.toFixed(4)],
                       ["ECE after", d.ece_after.toFixed(4)]]}
              />
            );
          }}
        />
        <Bar dataKey="ece_before" fill="#a8b4b2" name="ECE before" radius={[3, 3, 0, 0]}
             isAnimationActive={false} />
        <Bar dataKey="ece_after" fill={TEAL} name="ECE after" radius={[3, 3, 0, 0]}
             isAnimationActive={false} />
        <Legend verticalAlign="top" align="right" height={26}
                wrapperStyle={{ fontSize: 11.5, fontFamily: "IBM Plex Sans, sans-serif" }} />
      </ComposedChart>
    </ResponsiveContainer>
  );
}
