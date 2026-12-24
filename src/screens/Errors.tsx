import { useEffect, useState } from "react";
import { useOutletContext } from "react-router-dom";

import { api } from "../api";
import { ConfidenceHistogram } from "../components/charts";
import { Banner, Card, PageHeader, Select, Spinner, fmt, pct } from "../components/ui";
import type { Capabilities, ErrorAnalysisOut, RunDetail } from "../types";

export default function Errors({ caps }: { caps: Capabilities }) {
  const run = useOutletContext<RunDetail>();
  const advisor = run.summary!.advisor;
  const options = run.methods_available;
  const [method, setMethod] = useState(
    options.includes(advisor.recommended) ? advisor.recommended : options[0] ?? "",
  );
  const [data, setData] = useState<ErrorAnalysisOut | null>(null);
  const [error, setError] = useState<string | null>(null);
  const resolutionFloor = caps.advisor_thresholds.MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED ?? 0.10;

  useEffect(() => {
    if (!method) return;
    setData(null);
    api.errors(run.id, method).then(setData).catch((e) => setError(String(e.message)));
  }, [run.id, method]);

  const reports = run.reports ?? [];
  const decomposition = reports.map((r) => ({
    method: r.method,
    brier: r.brier,
    reliability: r.reliability,
    resolution: r.resolution,
    resolution_ratio: r.resolution_ratio,
    uncertainty: r.uncertainty,
  }));

  return (
    <>
      <PageHeader
        title="Error analysis"
        subtitle="Where the model's probabilities pile up, and which mistakes it made most confidently."
      >
        <div className="w-[220px]">
          <Select value={method} onChange={setMethod}
                  options={options.map((m) => ({ value: m, label: m }))} />
        </div>
      </PageHeader>

      <div className="p-8">
        {error && <div className="mb-4"><Banner tone="error">{error}</Banner></div>}

        <Card title={`Confidence distribution — ${method}`}>
          <div className="px-5 pb-5 pt-4">
            {data ? <ConfidenceHistogram bins={data.histogram} />
                  : <div className="flex h-[280px] items-center justify-center"><Spinner /></div>}
            {data?.overconfidence_ratio !== null && data?.overconfidence_ratio !== undefined && (
              <p className="mt-3 text-[12.5px] text-muted">
                <strong className="font-medium text-ink">
                  {pct(data.overconfidence_ratio)}
                </strong>{" "}
                of this model&apos;s calibration error comes from <em>overconfidence</em> — claiming
                more certainty than it earns. The remainder is underconfidence.
              </p>
            )}
          </div>
        </Card>

        <div className="mt-3.5 flex items-start gap-3.5">
          <div className="min-w-0 grow">
            <Card title="Most confident mistakes">
              <div className="px-5 pb-4 pt-1">
                <p className="pb-2 text-[11.5px] text-muted">
                  The predictions that would hurt most in production: high stated confidence,
                  wrong answer.
                </p>
                {data ? (
                  <div className="max-h-[360px] overflow-y-auto">
                    <table className="w-full">
                      <thead className="sticky top-0 bg-white">
                        <tr className="border-b border-[#edf0ef] text-left">
                          {["ROW", "TRUE", "PREDICTED", "P(POSITIVE)", "CONFIDENCE"].map((h, i) => (
                            <th key={h}
                                className={`py-2.5 font-mono text-[9.5px] font-normal tracking-[0.08em] text-faint ${i > 1 ? "text-right" : ""}`}>
                              {h}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {data.worst_mistakes.map((m) => (
                          <tr key={m.index} className="border-b border-[#f5f7f6]">
                            <td className="tabular py-2.5 font-mono text-[12px] text-muted">
                              {m.index}
                            </td>
                            <td className="py-2.5 font-mono text-[12px]">{m.true_label}</td>
                            <td className="py-2.5 text-right font-mono text-[12px] text-[#b42318]">
                              {m.predicted}
                            </td>
                            <td className="tabular py-2.5 text-right font-mono text-[12px]">
                              {fmt(m.probability)}
                            </td>
                            <td className="tabular py-2.5 text-right font-mono text-[12px] font-semibold">
                              {fmt(m.confidence)}
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                    {data.worst_mistakes.length === 0 && (
                      <p className="py-6 text-center text-[12.5px] text-muted">
                        No mistakes at the 0.5 cut.
                      </p>
                    )}
                  </div>
                ) : <div className="flex h-[200px] items-center justify-center"><Spinner /></div>}
              </div>
            </Card>
          </div>

          <div className="w-[520px] shrink-0">
            <Card title="Brier decomposition">
              <div className="px-5 pb-4 pt-1">
                <table className="w-full">
                  <thead>
                    <tr className="border-b border-[#edf0ef] text-left">
                      {["METHOD", "BRIER", "RELIABILITY ↓", "RESOLUTION ↑", "UNCERTAINTY"].map((h, i) => (
                        <th key={h}
                            className={`py-2.5 font-mono text-[9.5px] font-normal tracking-[0.08em] text-faint ${i > 0 ? "text-right" : ""}`}>
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {decomposition.map((d) => (
                      <tr key={d.method} className="border-b border-[#f5f7f6]">
                        <td className="py-2.5 text-[12px]">{d.method}</td>
                        <td className="tabular py-2.5 text-right font-mono text-[12px]">{fmt(d.brier)}</td>
                        <td className="tabular py-2.5 text-right font-mono text-[12px]">{fmt(d.reliability)}</td>
                        <td className={`tabular py-2.5 text-right font-mono text-[12px] ${
                          d.resolution_ratio < resolutionFloor ? "font-semibold text-[#b42318]" : ""
                        }`}>
                          {fmt(d.resolution)}
                          <span className="ml-1.5 text-[10.5px] text-faint">
                            ({pct(d.resolution_ratio)})
                          </span>
                        </td>
                        <td className="tabular py-2.5 text-right font-mono text-[12px] text-muted">
                          {fmt(d.uncertainty)}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-3 text-[11.5px] leading-relaxed text-muted">
                  Brier ≈ reliability − resolution + uncertainty. If Brier improved because{" "}
                  <em>reliability</em> fell, calibration did its job. If it improved while{" "}
                  <em>resolution</em> also fell, the model just got blander — and a resolution
                  ratio (in parentheses) near zero means it never had anything to say, regardless
                  of how rare the positive class is.
                </p>
              </div>
            </Card>
          </div>
        </div>
      </div>
    </>
  );
}
