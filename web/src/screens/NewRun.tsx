import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";

import { api } from "../api";
import { Banner, Select, Spinner } from "../components/ui";
import type { Capabilities, DatasetOut, RunSummary } from "../types";

const METHOD_LABELS: Record<string, string> = {
  platt: "Platt scaling",
  isotonic: "Isotonic regression",
  temperature: "Temperature scaling",
  beta: "Beta calibration",
};

const BUILTIN_LABELS: Record<string, string> = {
  synthetic: "Synthetic data",
  breast_cancer: "Breast Cancer Wisconsin (UCI)",
};

export default function NewRun({
  caps,
  onStarted,
}: {
  caps: Capabilities;
  onStarted: (id: string) => void;
}) {
  const [source, setSource] = useState<"builtin" | "upload">("builtin");
  const [builtin, setBuiltin] = useState(
    caps.builtin_datasets[0] ?? "synthetic",
  );
  const [nSamples, setNSamples] = useState(6000);

  const [dataset, setDataset] = useState<DatasetOut | null>(null);
  const [target, setTarget] = useState("");
  const [uploading, setUploading] = useState(false);

  const [model, setModel] = useState("random_forest");
  const [methods, setMethods] = useState<string[]>(caps.methods);
  const [nBins, setNBins] = useState(10);
  const [seed, setSeed] = useState(42);

  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [recent, setRecent] = useState<RunSummary[]>([]);
  const fileInput = useRef<HTMLInputElement>(null);

  // Default calib_size is 20% of the whole dataset (see pipeline.three_way_split).
  // That fraction isn't exposed via the API, so it's the one assumption left
  // hardcoded here -- documented, and the isotonic sample threshold itself
  // now comes from the live Advisor constant rather than being duplicated.
  const CALIB_FRACTION_DEFAULT = 0.2;
  const isotonicMinCalib =
    caps.advisor_thresholds.MIN_CALIB_SAMPLES_FOR_ISOTONIC ?? 1000;
  const isotonicMinRows = Math.ceil(isotonicMinCalib / CALIB_FRACTION_DEFAULT);

  useEffect(() => {
    api
      .listRuns()
      .then(setRecent)
      .catch(() => {});
  }, []);

  async function upload(file: File) {
    setDataset(null);
    setTarget("");
    setError(null);
    if (!file.name.toLowerCase().endsWith(".csv")) {
      setError("Choose a CSV file saved with comma separators.");
      return;
    }
    setUploading(true);
    try {
      const ds = await api.uploadDataset(file);
      setDataset(ds);
      setTarget("");
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setUploading(false);
    }
  }

  async function start() {
    setBusy(true);
    setError(null);
    try {
      const run = await api.createRun({
        dataset_id: source === "upload" ? (dataset?.id ?? null) : null,
        builtin: source === "builtin" ? builtin : null,
        target_column: source === "upload" ? target : null,
        model,
        methods,
        n_bins: nBins,
        seed,
        n_samples: synthetic ? nSamples : 5000,
      });
      onStarted(run.id);
    } catch (e) {
      setError(String((e as Error).message));
      setBusy(false);
    }
  }

  const synthetic = source === "builtin" && builtin === "synthetic";
  const rows = synthetic
    ? nSamples
    : source === "upload"
      ? dataset?.n_rows
      : builtin === "breast_cancer"
        ? 569
        : undefined;
  const valid = (n: number, min: number, max: number) =>
    Number.isInteger(n) && n >= min && n <= max;
  const issue =
    source === "upload" && !dataset
      ? "Choose a CSV to continue."
      : source === "upload" && !target
        ? "Choose the outcome column."
        : synthetic && !valid(nSamples, 200, 100000)
          ? "Enter 200 to 100,000 whole rows."
          : !methods.length
            ? "Select at least one method."
            : !valid(nBins, 3, 50)
              ? "Set bins to a whole number from 3 to 50 in Advanced settings."
              : !valid(seed, 0, 4294967295)
                ? "Set a whole seed from 0 to 4294967295 in Advanced settings."
                : "";
  const modelName = (m: string) =>
    m[0].toUpperCase() + m.slice(1).replace(/_/g, " ");
  const hints: Record<string, string> = {
    platt: "Fits a smooth S-shaped curve",
    isotonic: "Fits a flexible step curve",
    temperature: "Adjusts overall confidence",
    beta: "Corrects uneven probability shifts",
  };
  const reset = () => {
    setSource("builtin");
    setBuiltin("synthetic");
    setNSamples(6000);
    setModel("random_forest");
    setMethods(caps.methods);
    setNBins(10);
    setSeed(42);
    setError(null);
    setDataset(null);
    setTarget("");
  };
  return (
    <div className="setup">
      <header className="intro">
        <div>
          <h1>New run</h1>
          <p>
            Find out how closely your model’s probabilities match real outcomes.
          </p>
        </div>
        <button onClick={reset} disabled={busy || uploading}>
          ↺ Reset to sample
        </button>
      </header>
      <div className="columns">
        <fieldset disabled={busy || uploading} className="steps">
          <section>
            <h2>
              <b>1</b>Choose your data
            </h2>
            <div className="tabs">
              {(["builtin", "upload"] as const).map((s) => (
                <button
                  key={s}
                  aria-pressed={source === s}
                  onClick={() => {
                    setSource(s);
                    setError(null);
                  }}
                >
                  <svg
                    width="17"
                    height="17"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.8"
                    strokeLinecap="round"
                  >
                    {s === "builtin" ? (
                      <>
                        <ellipse cx="12" cy="5" rx="8" ry="3" />
                        <path d="M4 5v14a8 3 0 0 0 16 0V5M4 12a8 3 0 0 0 16 0" />
                      </>
                    ) : (
                      <path d="M12 16V3m-5 5 5-5 5 5M4 15v5h16v-5" />
                    )}
                  </svg>
                  {s === "builtin" ? "Built-in dataset" : "Upload a CSV"}
                </button>
              ))}
            </div>
            {source === "builtin" ? (
              <div className="fields">
                <Select
                  label="Dataset"
                  value={builtin}
                  onChange={setBuiltin}
                  options={caps.builtin_datasets.map((b) => ({
                    value: b,
                    label: BUILTIN_LABELS[b] ?? b,
                  }))}
                />
                {synthetic && (
                  <NumberField
                    label="Number of rows"
                    value={nSamples}
                    update={setNSamples}
                    min={200}
                    max={100000}
                  />
                )}
              </div>
            ) : (
              <>
                <button
                  className="drop"
                  onClick={() => fileInput.current?.click()}
                  onDragOver={(e) => e.preventDefault()}
                  onDrop={(e) => {
                    e.preventDefault();
                    const f = e.dataTransfer.files[0];
                    if (f && !uploading && !busy) void upload(f);
                  }}
                >
                  {dataset
                    ? dataset.name + " · Replace file"
                    : "Drop a CSV here or browse files"}
                </button>
                <input
                  ref={fileInput}
                  type="file"
                  hidden
                  accept=".csv"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) void upload(f);
                    e.target.value = "";
                  }}
                />
                <p>
                  Use a header row and one outcome column with two values, like
                  yes/no. Files are saved on the server. Avoid sensitive data.
                </p>
                {uploading && <Spinner label="Reading columns…" />}
                {dataset && (
                  <Select
                    label="Outcome column"
                    value={target}
                    onChange={setTarget}
                    options={[
                      { value: "", label: "Select the column to predict" },
                      ...dataset.columns.map((c) => ({ value: c, label: c })),
                    ]}
                  />
                )}
              </>
            )}
          </section>
          <section>
            <h2>
              <b>2</b>Set up your model
            </h2>
            <Select
              label="Classifier"
              value={model}
              onChange={setModel}
              options={caps.models.map((m) => ({
                value: m,
                label: modelName(m),
              }))}
            />
            <h3>
              Calibration methods <small>Choose one or more</small>
            </h3>
            <div className="choices">
              {caps.methods.map((m) => (
                <label key={m}>
                  <input
                    type="checkbox"
                    checked={methods.includes(m)}
                    onChange={(e) =>
                      setMethods(
                        e.target.checked
                          ? [...methods, m]
                          : methods.filter((x) => x !== m),
                      )
                    }
                  />
                  <span>
                    {METHOD_LABELS[m] ?? m}
                    <small>{hints[m]}</small>
                  </span>
                </label>
              ))}
            </div>
            {methods.includes("isotonic") && rows && rows < isotonicMinRows ? (
              <p>
                The Advisor needs about {isotonicMinRows.toLocaleString()} rows
                to recommend isotonic regression. You can still compare its
                scores.
              </p>
            ) : null}
            <details>
              <summary>Advanced settings</summary>
              <div className="fields">
                <NumberField
                  label="Reliability bins"
                  min={3}
                  max={50}
                  value={nBins}
                  update={setNBins}
                />
                <NumberField
                  label="Random seed"
                  min={0}
                  max={4294967295}
                  value={seed}
                  update={setSeed}
                />
              </div>
              <p>
                Bins group similar probabilities. Keep the same seed to repeat a
                split.
              </p>
            </details>
          </section>
        </fieldset>
        <aside>
          <section className="summary">
            <div className="landscape">
              <span>RUN SUMMARY</span>
              <h2>{modelName(model)}</h2>
              <div>
                {rows ? rows.toLocaleString() + " rows" : "Awaiting data"} ·{" "}
                {methods.length} method{methods.length === 1 ? "" : "s"}
              </div>
              <Terrain />
            </div>
            <div className="summaryBody">
              <h3>Data split</h3>
              <div className="split">
                <i />
                <i />
                <i />
              </div>
              {["Train the model", "Fit calibration", "Test predictions"].map(
                (s, i) => (
                  <div className="splitRow" key={s}>
                    <i />
                    {s}
                    <strong>{i === 0 ? 60 : 20}%</strong>
                  </div>
                ),
              )}
              {error && (
                <div role="alert">
                  <Banner tone="error">{error}</Banner>
                </div>
              )}
              <button
                className="primary"
                disabled={!!issue || busy || uploading}
                onClick={start}
              >
                {busy ? "Starting…" : "Run calibration"}
                <span aria-hidden="true"> →</span>
              </button>
              <small role="status">
                {issue || "Includes the original model for comparison"}
              </small>
            </div>
          </section>
          <details className="tip">
            <summary>Rare outcomes? Check more than ECE</summary>
            <p>
              With very few positives, a model that flags nothing still scores
              well on average error. Check the resolution ratio to see whether
              it separates the two classes.
            </p>
          </details>
          <section className="history">
            <h2>Recent runs</h2>
            {!recent.length && <p>Your experiments will appear here.</p>}
            {recent.slice(0, 5).map((r) => (
              <Link key={r.id} to={"/runs/" + r.id}>
                <span>
                  {r.dataset_name}
                  <small>
                    {modelName(r.model)} · {r.status}
                  </small>
                </span>
                ↗
              </Link>
            ))}
          </section>
        </aside>
      </div>
    </div>
  );
}

function NumberField({
  label,
  value,
  min,
  max,
  update,
}: {
  label: string;
  value: number;
  min: number;
  max: number;
  update: (n: number) => void;
}) {
  return (
    <label>
      {label}
      <input
        type="number"
        min={min}
        max={max}
        value={Number.isNaN(value) ? "" : value}
        onChange={(e) => update(e.target.valueAsNumber)}
      />
    </label>
  );
}

function Terrain() {
  return (
    <svg aria-hidden="true" viewBox="0 0 400 105" preserveAspectRatio="none">
      {Array.from({ length: 32 }, (_, i) => (
        <path
          key={i}
          fill="none"
          stroke={i < 15 ? "#bb83ff" : "#ffb884"}
          strokeWidth=".9"
          d={`M-5 ${56 + i * 2} C105 ${-26 + i * 5} 136 ${165 - i * 2} 245 ${74 + i * 0.6} S345 ${5 + i * 3} 420 ${26 + i * 2}`}
        />
      ))}
    </svg>
  );
}
