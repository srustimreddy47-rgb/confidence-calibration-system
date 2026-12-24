import { useEffect, useState } from "react";
import { useOutletContext } from "react-router-dom";

import { api } from "../api";
import { ReliabilityChart } from "../components/charts";
import { Banner, Card, PageHeader, Select, Spinner, fmt } from "../components/ui";
import type { ReliabilityOut, RunDetail } from "../types";

function Panel({ title, subtitle, data, grade }: {
  title: string; subtitle: string; data: ReliabilityOut | null; grade?: string;
}) {
  const good = grade === "A" || grade === "B";
  return (
    <Card className="min-w-0 grow">
      <div className="px-5 pb-4 pt-4">
        <div className="flex items-start justify-between">
          <div>
            <div className="text-[14px] font-semibold tracking-tight">{title}</div>
            <div className="mt-0.5 text-[12px] text-muted">{subtitle}</div>
          </div>
          {grade && (
            <span className={`rounded px-2.5 py-1 font-mono text-[10px] font-medium tracking-wide ${
              good ? "bg-teal-50 text-teal-600" : "bg-[#fdeceb] text-[#b42318]"
            }`}>
              GRADE {grade}
            </span>
          )}
        </div>

        <div className="mt-2.5">
          {data ? <ReliabilityChart bins={data.bins} />
                : <div className="flex h-[330px] items-center justify-center"><Spinner /></div>}
        </div>

        <div className="mt-1.5 flex gap-7 border-t border-[#edf0ef] pt-3">
          <div>
            <div className="font-mono text-[9.5px] tracking-[0.08em] text-faint">ECE</div>
            <div className="tabular mt-0.5 font-mono text-[19px] font-semibold">{fmt(data?.ece)}</div>
          </div>
          <div>
            <div className="font-mono text-[9.5px] tracking-[0.08em] text-faint">MCE</div>
            <div className="tabular mt-0.5 font-mono text-[19px] font-semibold">{fmt(data?.mce)}</div>
          </div>
        </div>
      </div>
    </Card>
  );
}

export default function BeforeAfter() {
  const run = useOutletContext<RunDetail>();
  const advisor = run.summary!.advisor;
  const options = run.methods_available.filter((m) => m !== "Uncalibrated");
  const [method, setMethod] = useState(
    options.includes(advisor.recommended) ? advisor.recommended : options[0] ?? "",
  );

  const [before, setBefore] = useState<ReliabilityOut | null>(null);
  const [after, setAfter] = useState<ReliabilityOut | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.reliability(run.id, "Uncalibrated").then(setBefore).catch((e) => setError(String(e.message)));
  }, [run.id]);

  useEffect(() => {
    if (!method) return;
    setAfter(null);
    api.reliability(run.id, method).then(setAfter).catch((e) => setError(String(e.message)));
  }, [run.id, method]);

  const gradeFor = Object.fromEntries(run.summary!.grades.map((g) => [g.method, g.grade]));
  const gaps = before && after
    ? before.bins.map((b, i) => ({ label: `${b.lower.toFixed(1)}–${b.upper.toFixed(1)}`,
                                   before: b.gap, after: after.bins[i]?.gap ?? null,
                                   nBefore: b.count, nAfter: after.bins[i]?.count ?? 0 }))
    : [];

  const cell = (g: number | null) => {
    if (g === null) return { bg: "bg-[#fafbfa]", fg: "text-faint" };
    const a = Math.abs(g);
    if (a > 0.18) return { bg: "bg-[#fdeceb]", fg: "text-[#b42318]" };
    if (a > 0.07) return { bg: "bg-[#fdf4ef]", fg: "text-[#b45309]" };
    return { bg: "bg-teal-50", fg: "text-teal-600" };
  };

  return (
    <>
      <PageHeader
        title="Before / After"
        subtitle="Perfect calibration is the dashed diagonal. The shaded band behind each bar is how many samples landed there."
      >
        <div className="w-[220px]">
          <Select value={method} onChange={setMethod}
                  options={options.map((m) => ({ value: m, label: m }))} />
        </div>
      </PageHeader>

      <div className="p-8">
        {error && <div className="mb-4"><Banner tone="error">{error}</Banner></div>}

        <div className="flex items-stretch gap-3.5">
          <Panel title="Before — uncalibrated"
                 subtitle={`${run.model}, raw predict_proba output`}
                 data={before} grade={gradeFor["Uncalibrated"]} />
          <Panel title={`After — ${method}`}
                 subtitle="Fit on the calibration split, scored on test"
                 data={after} grade={gradeFor[method]} />
        </div>

        {gaps.length > 0 && (
          <div className="mt-3.5">
            <Card title="Where the correction landed">
              <div className="px-5 pb-5 pt-3.5">
                {(["before", "after"] as const).map((which) => (
                  <div key={which} className={which === "after" ? "mt-3" : ""}>
                    <div className="mb-1.5 font-mono text-[9.5px] tracking-[0.08em] text-faint">
                      {which.toUpperCase()} — GAP PER BIN
                    </div>
                    <div className="grid grid-cols-10 gap-1.5">
                      {gaps.map((g) => {
                        const v = which === "before" ? g.before : g.after;
                        const n = which === "before" ? g.nBefore : g.nAfter;
                        const c = cell(v);
                        return (
                          <div key={g.label} className={`rounded px-1 py-1.5 text-center ${c.bg}`}
                               title={`${n} samples`}>
                            <div className="font-mono text-[9px] text-faint">{g.label}</div>
                            <div className={`tabular mt-0.5 font-mono text-[12.5px] font-semibold ${c.fg}`}>
                              {v === null ? "—" : (v > 0 ? "+" : "") + v.toFixed(3)}
                            </div>
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ))}
                <p className="mt-3.5 text-[11.5px] text-muted">
                  Positive gap = overconfident. A bin with few samples and a large gap is what
                  drives a bad MCE — hover a cell for its sample count.
                </p>
              </div>
            </Card>
          </div>
        )}
      </div>
    </>
  );
}
