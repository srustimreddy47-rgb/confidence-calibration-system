import { useEffect, useState } from "react";
import type React from "react";
import { useOutletContext } from "react-router-dom";

import { api } from "../api";
import { SweepChart } from "../components/charts";
import { Banner, Card, PageHeader, Select, Spinner, StatTile } from "../components/ui";
import type { RunDetail, ThresholdOut } from "../types";

export default function Threshold() {
  const run = useOutletContext<RunDetail>();
  const advisor = run.summary!.advisor;
  const options = run.methods_available;
  const [method, setMethod] = useState(
    options.includes(advisor.recommended) ? advisor.recommended : options[0] ?? "",
  );
  const [t, setT] = useState(0.5);
  const [data, setData] = useState<ThresholdOut | null>(null);
  const [error, setError] = useState<string | null>(null);

  // The sweep is the expensive part and does not depend on t, so it is fetched
  // once per method; the tiles below re-read from the same payload.
  useEffect(() => {
    if (!method) return;
    setData(null);
    api.threshold(run.id, method, t)
      .then(setData)
      .catch((e) => setError(String(e.message)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run.id, method]);

  useEffect(() => {
    if (!method || !data) return;
    const id = setTimeout(() => {
      api.threshold(run.id, method, t).then(setData).catch(() => {});
    }, 120);
    return () => clearTimeout(id);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [t]);

  const c = data?.confusion;

  return (
    <>
      <PageHeader
        title="Threshold explorer"
        subtitle="Calibration does not change the ranking, so AUC is fixed. What it changes is what a threshold means."
      >
        <div className="w-[220px]">
          <Select value={method} onChange={setMethod}
                  options={options.map((m) => ({ value: m, label: m }))} />
        </div>
      </PageHeader>

      <div className="p-8">
        {error && <div className="mb-4"><Banner tone="error">{error}</Banner></div>}

        <Card>
          <div className="px-6 pb-4 pt-5">
            <div className="flex items-center justify-between">
              <span className="text-[13.5px] font-semibold">Decision threshold</span>
              <span className="tabular font-mono text-[22px] font-semibold tracking-tight">
                {t.toFixed(2)}
              </span>
            </div>

            <input
              type="range" min={0} max={1} step={0.01} value={t}
              onChange={(e) => setT(Number(e.target.value))}
              aria-label="Decision threshold"
              className="calib-range mt-3.5 w-full"
              style={{ "--pct": `${t * 100}%` } as React.CSSProperties}
            />

            <div className="mt-3">
              {data ? <SweepChart sweep={data.sweep} threshold={t} />
                    : <div className="flex h-[300px] items-center justify-center"><Spinner /></div>}
            </div>
          </div>
        </Card>

        <div className="mt-3.5 flex items-start gap-3.5">
          <div className="grid min-w-0 grow grid-cols-4 gap-3.5">
            <StatTile label="PRECISION" value={data ? data.precision.toFixed(3) : "—"}
                      sub={data ? `Of everything flagged, ${Math.round(data.precision * 100)}% really was positive.` : undefined} />
            <StatTile label="RECALL" value={data ? data.recall.toFixed(3) : "—"}
                      sub={data ? `${Math.round(data.recall * 100)}% of true positives are caught at this cut.` : undefined} />
            <StatTile label="F1" value={data ? data.f1.toFixed(3) : "—"}
                      sub="The balance point between the two above." />
            <StatTile label="FLAGGED" value={data ? data.flagged.toLocaleString() : "—"}
                      sub={data ? `Out of ${data.total.toLocaleString()} test rows sent for review.` : undefined} />
          </div>

          <div className="w-[366px] shrink-0">
            <Card title="Confusion matrix">
              <div className="px-5 pb-5 pt-3.5">
                <div className="grid grid-cols-[74px_1fr_1fr] items-center gap-1.5">
                  <div />
                  <div className="text-center font-mono text-[9.5px] tracking-[0.08em] text-faint">PRED 0</div>
                  <div className="text-center font-mono text-[9.5px] tracking-[0.08em] text-faint">PRED 1</div>

                  <div className="font-mono text-[10.5px] text-muted">ACTUAL 0</div>
                  <Cell v={c?.tn} tone="neutral" />
                  <Cell v={c?.fp} tone="warn" />

                  <div className="font-mono text-[10.5px] text-muted">ACTUAL 1</div>
                  <Cell v={c?.fn} tone="bad" />
                  <Cell v={c?.tp} tone="good" />
                </div>
                <p className="mt-3.5 text-[11.5px] leading-relaxed text-muted">
                  Move the slider and watch which cell grows. That trade — false alarms against
                  missed positives — is the decision calibration exists to make honest.
                </p>
              </div>
            </Card>
          </div>
        </div>
      </div>
    </>
  );
}

function Cell({ v, tone }: { v?: number; tone: "neutral" | "good" | "bad" | "warn" }) {
  const map = {
    neutral: "bg-[#fafbfa] text-[#4a5a58]",
    good: "bg-teal-50 text-teal-600",
    bad: "bg-[#fdeceb] text-[#b42318]",
    warn: "bg-[#fdf4ef] text-[#b45309]",
  }[tone];
  return (
    <div className={`rounded-md border border-[#e6eae9] py-3.5 text-center ${map}`}>
      <span className="tabular font-mono text-[20px] font-semibold">
        {v === undefined ? "—" : v.toLocaleString()}
      </span>
    </div>
  );
}
