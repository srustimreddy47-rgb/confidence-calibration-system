import { useState } from "react";

import { api } from "../api";
import { LeaderboardChart } from "../components/charts";
import { Banner, Button, Card, Empty, PageHeader, Select, Spinner, fmt, pct } from "../components/ui";
import type { Capabilities, LeaderboardOut } from "../types";

export default function Leaderboard({ caps }: { caps: Capabilities }) {
  const [builtin, setBuiltin] = useState(caps.builtin_datasets[0] ?? "synthetic");
  const [nSamples, setNSamples] = useState(5000);
  const [models, setModels] = useState<string[]>(caps.models);
  const [data, setData] = useState<LeaderboardOut | null>(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function run() {
    setBusy(true); setError(null); setData(null);
    try {
      setData(await api.leaderboard({
        builtin, dataset_id: null, target_column: null,
        model: models[0] ?? "random_forest", models,
        methods: caps.methods, n_bins: 10, seed: 42, n_samples: nSamples,
      }));
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setBusy(false);
    }
  }

  return (
    <>
      <PageHeader
        title="Leaderboard"
        subtitle="Every model, ranked by calibration after its best safe fix — not after its lowest-ECE fix."
      />

      <div className="p-8">
        <Card>
          <div className="flex flex-wrap items-end gap-4 px-5 py-4">
            <div className="w-[240px]">
              <Select label="Dataset" value={builtin} onChange={setBuiltin}
                      options={caps.builtin_datasets.map((b) => ({ value: b, label: b }))} />
            </div>
            {builtin === "synthetic" && (
              <label className="block w-[140px]">
                <span className="text-[12.5px] font-medium text-[#3d4a48]">Rows</span>
                <input type="number" min={500} max={100000} step={500} value={nSamples}
                       onChange={(e) => setNSamples(Number(e.target.value))}
                       className="mt-1.5 w-full rounded-md border border-[#d3d9d8] px-3 py-2.5 font-mono text-[13px] outline-none focus:border-teal-500" />
              </label>
            )}
            <div className="grow">
              <span className="text-[12.5px] font-medium text-[#3d4a48]">Models</span>
              <div className="mt-2 flex flex-wrap gap-2">
                {caps.models.map((m) => {
                  const on = models.includes(m);
                  return (
                    <button key={m}
                            onClick={() => setModels(on ? models.filter((x) => x !== m) : [...models, m])}
                            className={`rounded-md px-3 py-2 text-[12.5px] transition ${
                              on ? "border border-teal-500 bg-teal-50 font-medium text-teal-600"
                                 : "border border-[#d9dedd] bg-white text-muted"
                            }`}>
                      {m}
                    </button>
                  );
                })}
              </div>
            </div>
            <Button onClick={run} disabled={busy || models.length === 0}>
              {busy ? "Running…" : "Run leaderboard"}
            </Button>
          </div>
        </Card>

        {error && <div className="mt-3.5"><Banner tone="error">{error}</Banner></div>}

        {busy && (
          <div className="mt-3.5">
            <Card><div className="flex items-center justify-center py-16">
              <Spinner label={`Training ${models.length} model${models.length > 1 ? "s" : ""}…`} />
            </div></Card>
          </div>
        )}

        {!busy && !data && !error && (
          <div className="mt-3.5">
            <Empty>Press <strong>Run leaderboard</strong> — this trains every selected model, so it takes a moment.</Empty>
          </div>
        )}

        {data && (
          <>
            <div className="mt-3.5">
              <Card title={`Results — ${data.dataset_name}`}>
                <div className="px-5 pb-4 pt-1">
                  <table className="w-full">
                    <thead>
                      <tr className="border-b border-[#edf0ef] text-left">
                        {["MODEL", "AUC", "ECE BEFORE", "ECE AFTER", "BEST METHOD", "MCE AFTER", "IMPROVEMENT"]
                          .map((h, i) => (
                            <th key={h}
                                className={`py-2.5 font-mono text-[9.5px] font-normal tracking-[0.08em] text-faint ${i > 0 && i !== 4 ? "text-right" : ""}`}>
                              {h}
                            </th>
                          ))}
                      </tr>
                    </thead>
                    <tbody>
                      {data.rows.map((r, i) => (
                        <tr key={r.model}
                            className={`border-b border-[#f3f5f4] ${i === 0 ? "bg-[#f2faf8]" : ""}`}>
                          <td className="py-3 text-[12.5px] font-medium">{r.model}</td>
                          <td className="tabular py-3 text-right font-mono text-[12.5px]">{fmt(r.auc)}</td>
                          <td className="tabular py-3 text-right font-mono text-[12.5px] text-muted">
                            {fmt(r.ece_before)}
                          </td>
                          <td className="tabular py-3 text-right font-mono text-[12.5px] font-semibold">
                            {fmt(r.ece_after)}
                          </td>
                          <td className="py-3 text-[12.5px]">
                            {r.best_method}
                            {r.advisor_overrode_lowest_ece && (
                              <span className="ml-2 rounded-[3px] bg-[#fdf4ef] px-1.5 py-0.5 font-mono text-[9px] tracking-wide text-[#b45309]">
                                OVERRODE
                              </span>
                            )}
                          </td>
                          <td className={`tabular py-3 text-right font-mono text-[12.5px] ${
                            r.mce_after > (caps.advisor_thresholds.MCE_ABSOLUTE_DANGER ?? 0.5) ? "font-semibold text-[#b42318]" : ""
                          }`}>
                            {fmt(r.mce_after)}
                          </td>
                          <td className={`tabular py-3 text-right font-mono text-[12.5px] ${
                            r.ece_improvement > 0 ? "text-teal-600" : "text-muted"
                          }`}>
                            {pct(r.ece_improvement)}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>

                  {data.rows.some((r) => r.advisor_overrode_lowest_ece) && (
                    <div className="mt-3.5">
                      <Banner tone="warn" title="The Advisor overrode min(ECE)">
                        For rows marked <strong>OVERRODE</strong>, the lowest-ECE method was rejected
                        on safety grounds. Without that routing the leaderboard would crown a method
                        the single-run view refuses to recommend —{" "}
                        {data.rows.filter((r) => r.advisor_overrode_lowest_ece)
                          .map((r) => `${r.model} would have shown ${r.lowest_ece_method} at ECE ${fmt(r.lowest_ece)}`)
                          .join("; ")}.
                      </Banner>
                    </div>
                  )}
                </div>
              </Card>
            </div>

            <div className="mt-3.5">
              <Card title="ECE before and after">
                <div className="px-5 pb-5 pt-4">
                  <LeaderboardChart rows={data.rows} />
                </div>
              </Card>
            </div>
          </>
        )}
      </div>
    </>
  );
}
