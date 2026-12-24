import type {
  Capabilities, ConformalOut, DatasetOut, ErrorAnalysisOut, LeaderboardOut, NarrativeOut,
  ReliabilityOut, RunCreate, RunDetail, RunSummary, ThresholdOut,
} from "./types";

/** Empty in dev (Vite proxies /api); set VITE_API_URL for a split deploy. */
const BASE = (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/$/, "") ?? "";

export class ApiError extends Error {
  constructor(public status: number, message: string) {
    super(message);
    this.name = "ApiError";
  }
}

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: init?.body instanceof FormData
      ? init?.headers
      : { "content-type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      // FastAPI puts the message in `detail`; validation errors make it a list.
      detail = typeof body.detail === "string"
        ? body.detail
        : Array.isArray(body.detail)
          ? body.detail.map((d: { msg?: string }) => d.msg ?? "invalid").join("; ")
          : JSON.stringify(body);
    } catch { /* keep statusText */ }
    throw new ApiError(res.status, detail);
  }
  return res.status === 204 ? (undefined as T) : ((await res.json()) as T);
}

const qs = (params: Record<string, string | number | undefined | null>) => {
  const p = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== "") p.set(k, String(v));
  }
  const s = p.toString();
  return s ? `?${s}` : "";
};

export const api = {
  capabilities: () => req<Capabilities>("/api/capabilities"),

  listDatasets: () => req<DatasetOut[]>("/api/datasets"),
  uploadDataset: (file: File) => {
    const fd = new FormData();
    fd.append("file", file);
    return req<DatasetOut>("/api/datasets", { method: "POST", body: fd });
  },

  createRun: (spec: RunCreate) =>
    req<RunSummary>("/api/runs", { method: "POST", body: JSON.stringify(spec) }),
  listRuns: () => req<RunSummary[]>("/api/runs"),
  getRun: (id: string) => req<RunDetail>(`/api/runs/${id}`),
  deleteRun: (id: string) => req<void>(`/api/runs/${id}`, { method: "DELETE" }),

  reliability: (id: string, method?: string) =>
    req<ReliabilityOut>(`/api/runs/${id}/reliability${qs({ method })}`),
  threshold: (id: string, method: string | undefined, t: number) =>
    req<ThresholdOut>(`/api/runs/${id}/threshold${qs({ method, t })}`),
  errors: (id: string, method?: string) =>
    req<ErrorAnalysisOut>(`/api/runs/${id}/errors${qs({ method })}`),

  conformal: (id: string, opts: { alpha?: number; conformal_method?: "lac" | "aps"; mondrian?: boolean }) =>
    req<ConformalOut>(`/api/runs/${id}/conformal${qs({
      alpha: opts.alpha,
      conformal_method: opts.conformal_method,
      mondrian: opts.mondrian === undefined ? undefined : String(opts.mondrian),
    })}`),

  narrative: (id: string, domain: string) =>
    req<NarrativeOut>(`/api/runs/${id}/narrative`, {
      method: "POST", body: JSON.stringify({ domain }),
    }),

  leaderboard: (spec: RunCreate & { models: string[] }) =>
    req<LeaderboardOut>("/api/leaderboard", {
      method: "POST", body: JSON.stringify(spec),
    }),

  metricsCsvUrl: (id: string) => `${BASE}/api/runs/${id}/metrics.csv`,
  reportPdfUrl: (id: string) => `${BASE}/api/runs/${id}/report.pdf`,
};

/** Runs are async. Poll until terminal, with a ceiling so a wedged job can't
 *  spin forever. */
export async function waitForRun(
  id: string,
  onTick?: (r: RunDetail) => void,
  { intervalMs = 900, timeoutMs = 15 * 60_000 } = {},
): Promise<RunDetail> {
  const deadline = Date.now() + timeoutMs;
  for (;;) {
    const run = await api.getRun(id);
    onTick?.(run);
    if (run.status === "done" || run.status === "error") return run;
    if (Date.now() > deadline) throw new ApiError(504, "This run timed out.");
    await new Promise((r) => setTimeout(r, intervalMs));
  }
}
