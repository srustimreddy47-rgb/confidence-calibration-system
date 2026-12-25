import { useState, useEffect } from "react";
import { api } from "../api";
import type { RunDetail, BinOut } from "../types";
import "./lab.css";

const pct = (n: number) => (n * 100).toFixed(2) + "%";
const gap = (b: BinOut) =>
  Math.abs(b.mean_confidence! - b.mean_accuracy!) * 100;
export default function ModelLab({ run }: { run: RunDetail }) {
  const reports = run.reports ?? [];
  const original = reports.find((r) => r.method === "Uncalibrated");
  const methods = reports.filter((r) => r !== original);
  const best = Math.min(...methods.map((r) => r.ece));
  const [selected, setSelected] = useState(run.summary?.advisor.recommended);
  const current =
    methods.find((r) => r.method === selected) ??
    methods.find((r) => r.ece === best);
  const [after, setAfter] = useState(true);
  const [index, pick] = useState(7);
  const [error, fail] = useState(false);
  const [pair, setPair] = useState<BinOut[][]>();
  const method = current?.method;
  useEffect(() => {
    if (!method) return;
    let active = true;
    fail(false);
    setPair(undefined);
    Promise.all([
      api.reliability(run.id, "Uncalibrated"),
      api.reliability(run.id, method),
    ])
      .then((rows) => {
        if (active) setPair(rows.map((r) => r.bins));
      })
      .catch(() => {
        if (active) fail(true);
      });
    return () => {
      active = false;
    };
  }, [run.id, method]);
  if (!original || !current) return null;
  const bins = pair?.[+after] ?? [];
  const i = Math.min(index, bins.length - 1);
  const b = bins[i];
  const beforeBin = pair?.[0][i],
    afterBin = pair?.[1][i];
  const delta = original.ece ? 100 * (current.ece / original.ece - 1) : null;
  return (
    <div className="lab">
      <section>
        <small>AVERAGE CALIBRATION ERROR</small>
        <output>
          {pct(original.ece)} <em>→</em> {pct(current.ece)}
        </output>
        <p>
          {method}
          {delta === null || delta === 0 ? (
            " compared with the original model."
          ) : (
            <>
              {" "}
              {delta < 0 ? "reduced" : "increased"} error by{" "}
              <b>{Math.abs(delta).toFixed(1)}%</b> on this test set.
            </>
          )}
        </p>
      </section>
      {pair && b ? (
        <div className="grid">
          <article>
            <div className="row">
              <h2>Prediction vs. reality</h2>
              <div className="tabs">
                {["Before", "After"].map((t, j) => (
                  <button
                    key={t}
                    aria-pressed={+after === j}
                    onClick={() => setAfter(!!j)}
                  >
                    {t}
                  </button>
                ))}
              </div>
            </div>
            <p>
              <span id="context">{after ? method : "Original model"}</span> ·
              Select a bar for details.
            </p>
            <div className="legend">
              <b>■</b> Observed rate &nbsp; <em>━</em> Mean prediction
            </div>
            <div className="plot">
              {[0, 25, 50, 75, 100].map((v) => (
                <label key={v} style={{ bottom: v + "%" }}>
                  {v}%
                </label>
              ))}
              {bins.map((r, j) => (
                <button
                  key={j}
                  aria-pressed={i === j}
                  aria-label={
                    pct(r.lower) +
                    " to " +
                    pct(r.upper) +
                    ", " +
                    r.count +
                    " cases"
                  }
                  onClick={() => pick(j)}
                >
                  {r.count > 0 && (
                    <>
                      <i style={{ height: pct(r.mean_accuracy!) }} />
                      <u style={{ bottom: pct(r.mean_confidence!) }} />
                    </>
                  )}
                  {(j % Math.ceil(bins.length / 10) ===
                    Math.ceil(bins.length / 10) - 1 ||
                    j === bins.length - 1) && (
                    <span>{Math.round(100 * r.upper)}</span>
                  )}
                </button>
              ))}
            </div>
            <div className="legend">
              Predicted probability (%) · Upper limit of each range
            </div>
            <div id="hint">
              {beforeBin?.count && afterBin?.count ? (
                <>
                  Absolute gap for this range · {gap(beforeBin).toFixed(1)} →{" "}
                  {gap(afterBin).toFixed(1)} percentage points. Cases can move
                  between ranges.
                </>
              ) : (
                "One range is empty. Select a different bar to compare."
              )}
            </div>
          </article>
          <aside aria-live="polite">
            <div className="row">
              <small>INSIDE THE GROUP</small>
              <span id="total">{b.count} cases</span>
            </div>
            <h2>
              {+(b.lower * 100).toFixed(1)}–{+(b.upper * 100).toFixed(1)}%
              probability
            </h2>
            {b.count > 0 ? (
              <>
                <div id="meters">
                  {[b.mean_confidence!, b.mean_accuracy!].map((v, k) => (
                    <div key={k}>
                      <div className="row">
                        {k ? "Observed" : "Predicted"}
                        <b>{pct(v)}</b>
                      </div>
                      <div className="meter">
                        <div
                          style={{
                            width: pct(v),
                            background: k ? "var(--purple)" : "#ef713a",
                          }}
                        />
                      </div>
                    </div>
                  ))}
                </div>
                <p>
                  {Math.round(b.mean_accuracy! * b.count)} of {b.count} cases
                  were positive. The average prediction{" "}
                  {gap(b) < 0.05
                    ? "matched the observed rate within 0.05 percentage points."
                    : "was " +
                      gap(b).toFixed(1) +
                      " percentage points " +
                      (b.mean_confidence! > b.mean_accuracy!
                        ? "above"
                        : "below") +
                      " the observed rate."}{" "}
                  {b.count < 30 && "Small groups can fluctuate more."}
                </p>
              </>
            ) : (
              <p>No cases in this range.</p>
            )}
            <details>
              <summary>Why does this matter?</summary>
              <p>
                If a model predicts 70% for many similar cases, about 70 in 100
                should be positive. Smaller gaps mean closer agreement.
              </p>
            </details>
          </aside>
        </div>
      ) : (
        <p role="status">
          {error
            ? "Chart unavailable. See the metrics below."
            : "Loading predictions…"}
        </p>
      )}
      <article>
        <h2>Compare methods</h2>
        <p>
          Select a method to update the chart. Shorter bars mean lower error.
        </p>
        <div id="choices">
          {methods.map((r) => (
            <button
              key={r.method}
              aria-pressed={method === r.method}
              onClick={() => {
                setSelected(r.method);
                setAfter(true);
              }}
            >
              {r.method}
              <b>{pct(r.ece)}</b>
              <i
                style={{
                  width: pct(
                    r.ece / Math.max(...reports.map((a) => a.ece), 1e-12),
                  ),
                }}
              />
              <span>
                {r.ece === best ? "★ Lowest adjusted error" : "Average error"}
              </span>
            </button>
          ))}
        </div>
      </article>
    </div>
  );
}
