import ModelLab from "../components/ModelLab";
import { Link, useOutletContext } from "react-router-dom";

import { api } from "../api";
import {
  Banner,
  Card,
  Grade,
  PageHeader,
  StatTile,
  fmt,
  pct,
} from "../components/ui";
import type { Capabilities, RunDetail } from "../types";

export default function Overview({ caps }: { caps: Capabilities }) {
  const run = useOutletContext<RunDetail>();
  const summary = run.summary!;
  const advisor = summary.advisor;
  const reports = run.reports ?? [];
  const baseline = reports.find((r) => r.method === "Uncalibrated");
  const gradeFor = Object.fromEntries(
    summary.grades.map((g) => [g.method, g.grade]),
  );
  const recommended = reports.find((r) => r.method === advisor.recommended);
  const baselineGrade = gradeFor["Uncalibrated"];
  const t = caps.advisor_thresholds;
  const resolutionFloor = t.MIN_RESOLUTION_RATIO_FOR_WELL_CALIBRATED ?? 0.1;
  const mceDanger = t.MCE_ABSOLUTE_DANGER ?? 0.5;
  const mceFlag = caps.health_thresholds.MCE_FLAG ?? 0.2;

  const delta =
    advisor.recommended_ece !== null && baseline
      ? advisor.recommended_ece - baseline.ece
      : null;
  const recommendedRatio =
    recommended?.resolution_ratio ?? baseline?.resolution_ratio;

  return (
    <>
      <PageHeader
        title="Model lab"
        subtitle="The Advisor uses these scores to choose a method. Confirm its choice on fresh data."
      >
        <a
          href={api.reportPdfUrl(run.id)}
          className="rounded-md border border-[#d3d9d8] bg-white px-4 py-2 text-[13px] font-medium text-[#2c3a38] transition hover:bg-[#fafbfa]"
        >
          Export PDF
        </a>
        <a
          href={api.metricsCsvUrl(run.id)}
          className="rounded-md bg-teal-500 px-4 py-2 text-[13px] font-medium text-white transition hover:bg-[#007c76]"
        >
          Metrics CSV
        </a>
      </PageHeader>

      <div className="p-8">
        <ModelLab key={run.id} run={run} />
        <div className="finding">
          <div>
            <h2>
              {advisor.recommended === "Uncalibrated"
                ? "Keep the original probabilities"
                : "Try " + advisor.recommended}
            </h2>
            <p>
              {delta != null && baseline && delta !== 0
                ? "Average calibration error " +
                  (delta < 0 ? "fell" : "rose") +
                  " from " +
                  (100 * baseline.ece).toFixed(2) +
                  "% to " +
                  (100 * (baseline.ece + delta)).toFixed(2) +
                  "%."
                : "The Advisor found no clear benefit from adjusting the probabilities."}{" "}
              Check the warnings below before deciding.
            </p>
          </div>
          <Link to="before-after">Compare curves →</Link>
        </div>
        <p className="mb-4 text-[12.5px] text-muted">
          <strong className="font-medium text-ink">{run.dataset_name}</strong>
          {" · "}
          {run.n_rows?.toLocaleString()} rows × {run.n_features} features
          {" · model "}
          <strong className="font-medium text-ink">
            {run.model.replace(/_/g, " ")}
          </strong>
          {run.split &&
            ` · train/calib/test = ${run.split.train.toLocaleString()}/${run.split.calibration.toLocaleString()}/${run.split.test.toLocaleString()}`}
          {run.base_rate !== null &&
            ` · base rate ${(run.base_rate * 100).toFixed(2)}%`}
        </p>

        <div className="grid grid-cols-4 gap-3.5">
          <StatTile
            label="HEALTH GRADE"
            value={<Grade grade={summary.recommended_grade} />}
            sub={
              <>
                {baselineGrade &&
                  baselineGrade !== summary.recommended_grade && (
                    <>
                      was{" "}
                      <span className="font-mono text-[#b42318]">
                        {baselineGrade}
                      </span>{" "}
                      ·{" "}
                    </>
                  )}
                {
                  summary.grades.find((g) => g.method === advisor.recommended)
                    ?.summary
                }
              </>
            }
          />
          <StatTile
            label="ECE — AVERAGE ERROR"
            value={fmt(advisor.recommended_ece)}
            sub={
              delta !== null && baseline ? (
                <span className={delta < 0 ? "text-teal-600" : undefined}>
                  {delta < 0 ? "↓ " : delta > 0 ? "↑ " : ""}
                  {advisor.improvement !== null && advisor.improvement > 0
                    ? `${pct(advisor.improvement)} better`
                    : `${fmt(Math.abs(delta))} change`}
                  <span className="text-faint"> from {fmt(baseline.ece)}</span>
                </span>
              ) : undefined
            }
          />
          <StatTile
            label="MCE — WORST BUCKET"
            value={fmt(advisor.recommended_mce)}
            sub={
              (advisor.recommended_mce ?? 0) > mceFlag
                ? "One confidence band is noticeably off — check the diagram."
                : "No single confidence band is badly misleading."
            }
          />
          <StatTile
            label="RESOLUTION"
            value={fmt(recommended?.resolution ?? baseline?.resolution)}
            sub={
              recommendedRatio !== undefined &&
              recommendedRatio < resolutionFloor ? (
                <>
                  Only {pct(recommendedRatio)} of the base-rate ceiling — the
                  model barely separates the classes.
                </>
              ) : (
                <>
                  {recommendedRatio !== undefined
                    ? `${pct(recommendedRatio)} of ceiling · `
                    : ""}
                  Original model AUC {fmt(baseline?.auc)}.
                </>
              )
            }
          />
        </div>

        <div className="mt-3.5 flex items-start gap-3.5">
          {/* ------------------------------------------------------ advisor */}
          <div className="w-[486px] shrink-0">
            <Card
              title="Advisor recommends"
              right={
                <span className="font-mono text-[10px] tracking-[0.07em] text-faint">
                  RULE ENGINE
                </span>
              }
            >
              <div className="px-5 pb-5 pt-4">
                <div className="text-[19px] font-semibold tracking-tight text-teal-600">
                  {advisor.recommended}
                </div>

                <ul className="mt-3.5 flex flex-col gap-2.5">
                  {advisor.reasoning.map((r, i) => (
                    <li key={i} className="flex gap-2.5">
                      <span className="w-[5px] shrink-0 rounded-[3px] bg-[#cfdedc]" />
                      <span className="text-[12.5px] leading-relaxed text-[#46534f]">
                        {r}
                      </span>
                    </li>
                  ))}
                </ul>

                {Object.entries(advisor.excluded).map(([name, why]) => (
                  <div key={name} className="mt-4">
                    <Banner tone="warn" title={`Excluded — ${name}`}>
                      {why}
                    </Banner>
                  </div>
                ))}

                {advisor.warnings.map((w, i) => (
                  <div key={i} className="mt-3">
                    <Banner tone="error">{w}</Banner>
                  </div>
                ))}

                {summary.caveats.map((c, i) => (
                  <div key={i} className="mt-3">
                    <Banner tone="info">{c}</Banner>
                  </div>
                ))}

                <p className="mt-3.5 font-mono text-[10.5px] leading-relaxed text-[#909d9b]">
                  {Object.entries(t)
                    .map(([k, v]) => `${k} ${v}`)
                    .join(" · ")}
                </p>
              </div>
            </Card>
          </div>

          {/* ------------------------------------------------------- table */}
          <div className="min-w-0 grow">
            <Card title="All methods">
              <div className="px-5 pb-3.5 pt-1">
                <table className="w-full">
                  <thead>
                    <tr className="border-b border-[#edf0ef] text-left">
                      {[
                        "METHOD",
                        "GRADE",
                        "ECE",
                        "MCE",
                        "BRIER",
                        "RESOLUTION",
                      ].map((h, i) => (
                        <th
                          key={h}
                          className={`py-2.5 font-mono text-[9.5px] font-normal tracking-[0.08em] text-faint ${i > 1 ? "text-right" : ""}`}
                        >
                          {h}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {reports.map((r) => {
                      const picked = r.method === advisor.recommended;
                      const excluded = r.method in advisor.excluded;
                      return (
                        <tr
                          key={r.method}
                          className={`border-b border-[#f3f5f4] ${picked ? "bg-[#f2faf8]" : ""}`}
                        >
                          <td className="py-3 text-[12.5px]">
                            <span
                              className={
                                excluded
                                  ? "text-[#8b9694] line-through decoration-[#c8d2d0]"
                                  : picked
                                    ? "font-semibold"
                                    : "text-[#46534f]"
                              }
                            >
                              {r.method}
                            </span>
                            {picked && (
                              <span className="ml-2 rounded-[3px] bg-teal-500 px-1.5 py-0.5 font-mono text-[9.5px] tracking-wide text-white">
                                PICKED
                              </span>
                            )}
                          </td>
                          <td className="py-3 text-[12.5px]">
                            <Grade grade={gradeFor[r.method]} />
                          </td>
                          <td
                            className={`tabular py-3 text-right font-mono text-[12.5px] ${picked ? "font-semibold" : ""} ${excluded ? "text-[#98a4a2]" : ""}`}
                          >
                            {fmt(r.ece)}
                          </td>
                          <td
                            className={`tabular py-3 text-right font-mono text-[12.5px] ${
                              r.mce > mceDanger
                                ? "font-semibold text-[#b42318]"
                                : picked
                                  ? "font-semibold"
                                  : ""
                            }`}
                          >
                            {fmt(r.mce)}
                          </td>
                          <td
                            className={`tabular py-3 text-right font-mono text-[12.5px] ${excluded ? "text-[#98a4a2]" : ""}`}
                          >
                            {fmt(r.brier)}
                          </td>
                          <td
                            className={`tabular py-3 text-right font-mono text-[12.5px] ${
                              r.resolution_ratio < resolutionFloor
                                ? "font-semibold text-[#b42318]"
                                : ""
                            }`}
                          >
                            {fmt(r.resolution)}
                            <span className="ml-1.5 text-[10.5px] text-faint">
                              ({pct(r.resolution_ratio)})
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="flex items-center gap-2 border-t border-[#edf0ef] bg-[#fafbfa] px-5 py-3">
                <svg
                  width="13"
                  height="13"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="#8a9795"
                  strokeWidth="2"
                  strokeLinecap="round"
                >
                  <circle cx="12" cy="12" r="9" />
                  <path d="M12 11v5" />
                  <path d="M12 8h.01" />
                </svg>
                <span className="text-[11.5px] text-muted">
                  Struck-through rows were rejected by the Advisor, not by ECE
                  ranking.
                </span>
              </div>
            </Card>

            <div className="mt-3.5">
              <Card title="What am I looking at?">
                <div className="px-5 py-4 text-[12px] leading-relaxed text-muted">
                  <p>
                    <strong className="text-ink">ECE</strong> — average gap
                    between stated confidence and observed accuracy, weighted by
                    how many predictions fall in each bin. The headline number.
                  </p>
                  <p className="mt-2">
                    <strong className="text-ink">MCE</strong> — the worst single
                    bin. Catches the failure ECE averages away.
                  </p>
                  <p className="mt-2">
                    <strong className="text-ink">Resolution</strong> — how much
                    the model actually separates the classes, shown alongside
                    its ratio to the base-rate ceiling in parentheses. Near-zero{" "}
                    <em>ratio</em> means calibration cannot save it: a model
                    predicting the base rate everywhere is perfectly calibrated
                    and completely useless. (Raw resolution alone is not
                    comparable across datasets — its ceiling shrinks with class
                    imbalance, which is why the ratio is the number that
                    matters.)
                  </p>
                  <p className="mt-2">
                    <strong className="text-ink">AUC</strong> — barely moves
                    under calibration, because every method here is monotone.
                    That is the point: honest probabilities without losing
                    ranking quality.
                  </p>
                </div>
              </Card>
            </div>
          </div>
        </div>
      </div>
    </>
  );
}
