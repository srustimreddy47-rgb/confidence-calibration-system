import { useEffect, useState } from "react";
import type React from "react";
import { useOutletContext } from "react-router-dom";

import { api } from "../api";
import { ConformalCoverageChart } from "../components/charts";
import { Banner, Card, PageHeader, Spinner } from "../components/ui";
import type { ConformalOut, RunDetail } from "../types";

const COVERAGE_PRESETS = [0.80, 0.90, 0.95, 0.99];

export default function Conformal() {
  const run = useOutletContext<RunDetail>();
  const baseRate = run.base_rate ?? 0.5;
  const extremeImbalance = baseRate < 0.05 || baseRate > 0.95;

  const [targetCoverage, setTargetCoverage] = useState(0.90);
  const [method, setMethod] = useState<"lac" | "aps">("lac");
  const [mondrian, setMondrian] = useState(extremeImbalance);
  const [data, setData] = useState<ConformalOut | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    setData(null);
    setError(null);
    api.conformal(run.id, { alpha: 1 - targetCoverage, conformal_method: method, mondrian })
      .then(setData)
      .catch((e) => setError(String(e.message ?? e)));
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [run.id, targetCoverage, method, mondrian]);

  if (!run.conformal_available) {
    return (
      <>
        <PageHeader title="Conformal prediction" />
        <div className="p-8">
          <Banner tone="info" title="Not available for this run">
            This run predates conformal prediction support and has no stored calibration-set
            probabilities. Start a new run to use this screen.
          </Banner>
        </div>
      </>
    );
  }

  const worstClass1 = data ? Math.min(...data.by_method.map((r) => r.coverage_class1)) : null;
  const showUndercoverageWarning =
    worstClass1 !== null && !mondrian && worstClass1 < targetCoverage - 0.05;

  return (
    <>
      <PageHeader
        title="Conformal prediction"
        subtitle='Not "is 80% right 80% of the time?" — instead: "give me a set of labels that provably contains the truth at least (1 − α) of the time."'
      />

      <div className="p-8">
        {error && <div className="mb-4"><Banner tone="error">{error}</Banner></div>}

        <Card>
          <div className="grid grid-cols-3 gap-6 px-6 py-5">
            <div>
              <div className="text-[12.5px] font-medium text-[#3d4a48]">Target coverage</div>
              <div className="mt-2 flex gap-1.5">
                {COVERAGE_PRESETS.map((p) => (
                  <button
                    key={p}
                    onClick={() => setTargetCoverage(p)}
                    className={`rounded-md px-3 py-1.5 font-mono text-[12.5px] transition ${
                      targetCoverage === p
                        ? "bg-teal-500 text-white"
                        : "border border-[#d3d9d8] bg-white text-[#2c3a38] hover:bg-[#fafbfa]"
                    }`}
                  >
                    {Math.round(p * 100)}%
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="text-[12.5px] font-medium text-[#3d4a48]">Nonconformity score</div>
              <div className="mt-2 flex gap-1.5">
                {(["lac", "aps"] as const).map((m) => (
                  <button
                    key={m}
                    onClick={() => setMethod(m)}
                    className={`rounded-md px-3 py-1.5 font-mono text-[12.5px] uppercase transition ${
                      method === m
                        ? "bg-teal-500 text-white"
                        : "border border-[#d3d9d8] bg-white text-[#2c3a38] hover:bg-[#fafbfa]"
                    }`}
                  >
                    {m}
                  </button>
                ))}
              </div>
            </div>

            <div className="flex items-end">
              <label className="flex cursor-pointer items-center gap-2.5 text-[12.5px] font-medium text-[#3d4a48]">
                <input
                  type="checkbox"
                  checked={mondrian}
                  onChange={(e: React.ChangeEvent<HTMLInputElement>) => setMondrian(e.target.checked)}
                  className="h-4 w-4 accent-teal-500"
                />
                Class-conditional (Mondrian)
              </label>
            </div>
          </div>
        </Card>

        {extremeImbalance && !mondrian && (
          <div className="mt-3.5">
            <Banner tone="info">
              This dataset's positive rate is {(baseRate * 100).toFixed(2)}%. On this much
              imbalance a single marginal threshold is estimated almost entirely from the majority
              class — turn on <strong>Class-conditional (Mondrian)</strong> above and compare the
              class-1 coverage column.
            </Banner>
          </div>
        )}

        <div className="mt-3.5">
          <Card title={`Coverage by method (target ${Math.round(targetCoverage * 100)}%)`}>
            {!data ? (
              <div className="flex h-[300px] items-center justify-center"><Spinner /></div>
            ) : (
              <div className="px-2 pb-4 pt-3">
                <ConformalCoverageChart
                  rows={data.by_method.map((r) => ({
                    method: r.method,
                    coverage_class0: r.coverage_class0,
                    coverage_class1: r.coverage_class1,
                  }))}
                  target={targetCoverage}
                />
              </div>
            )}
          </Card>
        </div>

        {showUndercoverageWarning && (
          <div className="mt-3.5">
            <Banner tone="error" title="The minority class is under-covered">
              Class 1 coverage falls as low as {((worstClass1 ?? 0) * 100).toFixed(1)}% against a{" "}
              {Math.round(targetCoverage * 100)}% target — the marginal guarantee is being met
              almost entirely by class 0. Enable Class-conditional (Mondrian) calibration above to
              fix this.
            </Banner>
          </div>
        )}

        {data?.warnings.map((w, i) => (
          <div key={i} className="mt-3.5"><Banner tone="warn">{w}</Banner></div>
        ))}

        <div className="mt-3.5">
          <Card title="Detail">
            {data ? (
              <div className="overflow-x-auto">
                <table className="w-full text-[12.5px]">
                  <thead>
                    <tr className="border-b border-[#edf0ef] text-left font-mono text-[10.5px] tracking-[0.06em] text-faint">
                      <th className="px-5 py-2.5 font-medium">Method</th>
                      <th className="px-3 py-2.5 font-medium">Coverage</th>
                      <th className="px-3 py-2.5 font-medium">Cov (class 0)</th>
                      <th className="px-3 py-2.5 font-medium">Cov (class 1)</th>
                      <th className="px-3 py-2.5 font-medium">Avg set size</th>
                      <th className="px-3 py-2.5 font-medium">Singleton %</th>
                    </tr>
                  </thead>
                  <tbody>
                    {data.by_method.map((r) => (
                      <tr key={r.method} className="border-b border-[#f3f5f4] last:border-0">
                        <td className="px-5 py-2.5 font-medium">{r.method}</td>
                        <td className="tabular px-3 py-2.5 font-mono">{(r.coverage * 100).toFixed(1)}%</td>
                        <td className="tabular px-3 py-2.5 font-mono">{(r.coverage_class0 * 100).toFixed(1)}%</td>
                        <td className={`tabular px-3 py-2.5 font-mono ${
                          r.coverage_class1 < targetCoverage - 0.05 ? "font-semibold text-[#b42318]" : ""
                        }`}>
                          {(r.coverage_class1 * 100).toFixed(1)}%
                        </td>
                        <td className="tabular px-3 py-2.5 font-mono">{r.avg_set_size.toFixed(3)}</td>
                        <td className="tabular px-3 py-2.5 font-mono">{(r.singleton_rate * 100).toFixed(1)}%</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            ) : (
              <div className="flex h-[120px] items-center justify-center"><Spinner /></div>
            )}
          </Card>
        </div>

        <div className="mt-3.5">
          <Card title="What am I looking at?">
            <div className="space-y-2 px-5 py-4 text-[12.5px] leading-relaxed text-muted">
              <p>
                <strong>Coverage</strong> — fraction of test points whose true label was inside the
                predicted set. Should sit at or above the target; that's the guarantee.
              </p>
              <p>
                <strong>Coverage by class</strong> — the same, split by true label. Marginal
                calibration can satisfy the overall target while badly under-covering a rare class
                — this is the number that catches it.
              </p>
              <p>
                <strong>Avg set size</strong> — mean labels per prediction set. Close to 1.0 is
                informative; close to 2.0 means the model is essentially saying "could be either"
                every time — valid, but not useful.
              </p>
              <p>
                Class-conditional (Mondrian) mode needs enough calibration points <em>per class</em>{" "}
                for its per-class threshold to be trustworthy — with too few minority-class points
                the guarantee is nominal but noisy, which is exactly when the warning above appears.
              </p>
            </div>
          </Card>
        </div>
      </div>
    </>
  );
}
