import { useEffect, useRef, useState } from "react";
import { Link } from "react-router-dom";

import { api } from "../api";
import { Banner, Button, Card, PageHeader, Select, Spinner } from "../components/ui";
import type { Capabilities, DatasetOut, RunSummary } from "../types";

const METHOD_LABELS: Record<string, string> = {
  platt: "Platt scaling",
  isotonic: "Isotonic regression",
  temperature: "Temperature scaling",
  beta: "Beta calibration",
};

const BUILTIN_LABELS: Record<string, string> = {
  synthetic: "Synthetic (built in)",
  breast_cancer: "Breast Cancer Wisconsin (UCI)",
};

export default function NewRun({ caps, onStarted }: {
  caps: Capabilities; onStarted: (id: string) => void;
}) {
  const [source, setSource] = useState<"builtin" | "upload">("builtin");
  const [builtin, setBuiltin] = useState(caps.builtin_datasets[0] ?? "synthetic");
  const [nSamples, setNSamples] = useState(5000);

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
  const isotonicMinCalib = caps.advisor_thresholds.MIN_CALIB_SAMPLES_FOR_ISOTONIC ?? 1000;
  const isotonicMinRows = Math.ceil(isotonicMinCalib / CALIB_FRACTION_DEFAULT);

  useEffect(() => { api.listRuns().then(setRecent).catch(() => {}); }, []);

  async function upload(file: File) {
    setUploading(true); setError(null);
    try {
      const ds = await api.uploadDataset(file);
      setDataset(ds);
      setTarget(ds.columns[ds.columns.length - 1] ?? "");
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setUploading(false);
    }
  }

  async function start() {
    setBusy(true); setError(null);
    try {
      const run = await api.createRun({
        dataset_id: source === "upload" ? dataset?.id ?? null : null,
        builtin: source === "builtin" ? builtin : null,
        target_column: source === "upload" ? target : null,
        model, methods, n_bins: nBins, seed, n_samples: nSamples,
      });
      onStarted(run.id);
    } catch (e) {
      setError(String((e as Error).message));
      setBusy(false);
    }
  }

  const ready = source === "builtin" || (dataset !== null && target !== "");

  return (
    <>
      <PageHeader
        title="New run"
        subtitle="Binary classification only. Categoricals are one-hot encoded and numeric gaps median-filled automatically."
      />

      <div className="flex grow items-start gap-4 p-8">
        {/* ---------------------------------------------------- left column */}
        <div className="flex w-[620px] shrink-0 flex-col gap-4">
          <Card title="Dataset">
            <div className="p-5">
              <div className="mb-4 flex gap-2">
                {(["builtin", "upload"] as const).map((s) => (
                  <button
                    key={s}
                    onClick={() => setSource(s)}
                    className={`rounded-md px-3.5 py-2 text-[12.5px] font-medium transition ${
                      source === s
                        ? "bg-teal-50 text-teal-600 ring-1 ring-teal-500"
                        : "border border-[#d9dedd] bg-white text-muted hover:bg-[#fafbfa]"
                    }`}
                  >
                    {s === "builtin" ? "Built-in dataset" : "Upload a CSV"}
                  </button>
                ))}
              </div>

              {source === "builtin" ? (
                <div className="grid grid-cols-2 gap-3.5">
                  <Select
                    label="Dataset" value={builtin} onChange={setBuiltin}
                    options={caps.builtin_datasets.map((b) => ({
                      value: b, label: BUILTIN_LABELS[b] ?? b,
                    }))}
                  />
                  {builtin === "synthetic" && (
                    <label className="block">
                      <span className="text-[12.5px] font-medium text-[#3d4a48]">Rows</span>
                      <input
                        type="number" min={200} max={100000} step={500} value={nSamples}
                        onChange={(e) => setNSamples(Number(e.target.value))}
                        className="mt-1.5 w-full rounded-md border border-[#d3d9d8] px-3 py-2.5 font-mono text-[13px] outline-none focus:border-teal-500"
                      />
                      <span className="mt-1.5 block text-[11.5px] text-[#7f8c8a]">
                        Isotonic needs {isotonicMinCalib}+ calibration samples, so ≥{isotonicMinRows.toLocaleString()} rows
                        (calibration set is ~20% of the total by default).
                      </span>
                    </label>
                  )}
                </div>
              ) : (
                <>
                  <button
                    onClick={() => fileInput.current?.click()}
                    className="flex w-full flex-col items-center gap-2 rounded-lg border-[1.5px] border-dashed border-[#b9c6c4] bg-[#fafbfa] px-6 py-7 transition hover:border-teal-500 hover:bg-teal-50"
                  >
                    <svg width="30" height="30" viewBox="0 0 24 24" fill="none" stroke="#00918a"
                         strokeWidth="1.7" strokeLinecap="round" strokeLinejoin="round">
                      <path d="M12 16V4" /><path d="M8 8l4-4 4 4" />
                      <path d="M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3" />
                    </svg>
                    <span className="text-[13.5px] font-medium">
                      Drop a CSV, or <span className="text-teal-500">browse</span>
                    </span>
                  </button>
                  <input
                    ref={fileInput} type="file" accept=".csv,.tsv" className="hidden"
                    onChange={(e) => { const f = e.target.files?.[0]; if (f) void upload(f); }}
                  />
                  {uploading && <div className="mt-3"><Spinner label="Uploading…" /></div>}

                  {dataset && (
                    <>
                      <div className="mt-3 flex items-center gap-3 rounded-md border border-teal-100 bg-[#f2faf8] px-3.5 py-3">
                        <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="#0d6d54"
                             strokeWidth="1.9" strokeLinecap="round" strokeLinejoin="round">
                          <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                          <path d="M14 2v6h6" />
                        </svg>
                        <div>
                          <div className="font-mono text-[12.5px] font-medium">{dataset.name}</div>
                          <div className="font-mono text-[11px] text-muted">
                            {dataset.n_rows.toLocaleString()} rows · {dataset.n_cols} columns
                          </div>
                        </div>
                      </div>
                      <div className="mt-4">
                        <Select
                          label="Target column" value={target} onChange={setTarget}
                          options={dataset.columns.map((c) => ({ value: c, label: c }))}
                          hint="Must have exactly two distinct values; they are coerced to 0/1."
                        />
                      </div>
                    </>
                  )}
                </>
              )}
            </div>
          </Card>

          <Card title="Model & methods">
            <div className="p-5">
              <div className="grid grid-cols-2 gap-3.5">
                <Select label="Classifier" value={model} onChange={setModel}
                        options={caps.models.map((m) => ({ value: m, label: m }))} />
                <label className="block">
                  <span className="text-[12.5px] font-medium text-[#3d4a48]">Reliability bins</span>
                  <input
                    type="number" min={3} max={50} value={nBins}
                    onChange={(e) => setNBins(Number(e.target.value))}
                    className="mt-1.5 w-full rounded-md border border-[#d3d9d8] px-3 py-2.5 font-mono text-[13px] outline-none focus:border-teal-500"
                  />
                </label>
              </div>

              <div className="mt-4">
                <span className="text-[12.5px] font-medium text-[#3d4a48]">
                  Calibration methods to compare
                </span>
                <div className="mt-2 flex flex-wrap gap-2">
                  {caps.methods.map((m) => {
                    const on = methods.includes(m);
                    return (
                      <button
                        key={m}
                        onClick={() => setMethods(on ? methods.filter((x) => x !== m) : [...methods, m])}
                        className={`flex items-center gap-2 rounded-md px-3 py-2 text-[12.5px] transition ${
                          on
                            ? "border border-teal-500 bg-teal-50 font-medium text-teal-600"
                            : "border border-[#d9dedd] bg-white text-muted"
                        }`}
                      >
                        {on ? (
                          <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="#00918a"
                               strokeWidth="2.6" strokeLinecap="round" strokeLinejoin="round">
                            <path d="M4 12l5 5L20 6" />
                          </svg>
                        ) : (
                          <span className="h-[13px] w-[13px] rounded-[3px] border-[1.6px] border-[#c2cbc9]" />
                        )}
                        {METHOD_LABELS[m] ?? m}
                      </button>
                    );
                  })}
                </div>
              </div>

              <div className="mt-4 w-1/2">
                <label className="block">
                  <span className="text-[12.5px] font-medium text-[#3d4a48]">Seed</span>
                  <input
                    type="number" value={seed} onChange={(e) => setSeed(Number(e.target.value))}
                    className="mt-1.5 w-full rounded-md border border-[#d3d9d8] px-3 py-2.5 font-mono text-[13px] outline-none focus:border-teal-500"
                  />
                </label>
              </div>
            </div>
          </Card>
        </div>

        {/* --------------------------------------------------- right column */}
        <div className="flex min-w-0 grow flex-col gap-4">
          <Card title="Three-way split">
            <div className="p-5">
              <p className="text-[12px] leading-relaxed text-muted">
                The calibrator never sees the training data the model memorised, and never sees
                the test set at all. Every number reported afterwards comes from that untouched
                test split.
              </p>
              <div className="mt-4 flex h-[42px] gap-0.5 overflow-hidden rounded-md">
                <div className="flex w-[60%] items-center justify-center bg-teal-500">
                  <span className="font-mono text-[11.5px] font-medium text-white">TRAIN 60%</span>
                </div>
                <div className="flex w-[20%] items-center justify-center bg-[#4fb0a8]">
                  <span className="font-mono text-[11.5px] font-medium text-white">CALIB 20%</span>
                </div>
                <div className="flex w-[20%] items-center justify-center bg-teal-900">
                  <span className="font-mono text-[11.5px] font-medium text-white">TEST 20%</span>
                </div>
              </div>
              <div className="mt-3.5 grid grid-cols-3 gap-3 text-ink">
                {[["FITS THE MODEL", "train"], ["FITS THE CALIBRATOR", "calibration"],
                  ["SCORES EVERYTHING", "test"]].map(([label]) => (
                  <div key={label}>
                    <div className="font-mono text-[9.5px] tracking-[0.08em] text-faint">
                      {label}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </Card>

          <Banner tone="warn" title="If your data is heavily imbalanced">
            At a 0.17% positive rate, a model that flags nothing still scores ECE 0.0017 — an A.
            ECE alone cannot catch that. Watch the <strong>resolution ratio</strong> (resolution as
            a fraction of the base-rate ceiling) rather than raw resolution — near zero means the
            model is useless regardless of how calibrated it looks, at any base rate. The Advisor
            guards against this, but read the reasoning rather than the grade.
          </Banner>

          {error && <Banner tone="error" title="Could not start the run">{error}</Banner>}

          <div className="flex gap-2.5">
            <Button onClick={start} disabled={!ready || busy || methods.length === 0}>
              {busy ? "Starting…" : "Run calibration"}
            </Button>
            {methods.length === 0 && (
              <span className="self-center text-[12px] text-muted">
                Pick at least one method.
              </span>
            )}
          </div>

          {recent.length > 0 && (
            <Card title="Recent runs">
              <ul className="divide-y divide-[#f3f5f4]">
                {recent.slice(0, 6).map((r) => (
                  <li key={r.id}>
                    <Link to={`/runs/${r.id}`}
                          className="flex items-center gap-3 px-5 py-3 transition hover:bg-[#fafbfa]">
                      <span className="min-w-0 grow truncate text-[12.5px]">{r.dataset_name}</span>
                      <span className="font-mono text-[11px] text-muted">{r.model}</span>
                      <span className={`font-mono text-[10px] tracking-wide ${
                        r.status === "done" ? "text-teal-600"
                          : r.status === "error" ? "text-[#b42318]" : "text-faint"
                      }`}>
                        {r.status.toUpperCase()}
                      </span>
                    </Link>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      </div>
    </>
  );
}
