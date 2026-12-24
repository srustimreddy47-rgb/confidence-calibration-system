import { useState } from "react";
import { useOutletContext } from "react-router-dom";

import { api } from "../api";
import { Banner, Button, Card, PageHeader, Select, Spinner } from "../components/ui";
import type { Capabilities, NarrativeOut, RunDetail } from "../types";

const DOMAIN_LABELS: Record<string, string> = {
  general: "General business",
  fraud: "Fraud detection",
  medical: "Medical triage",
  lending: "Credit / lending",
  moderation: "Trust & safety",
};

const STEPS = [
  {
    title: "The rule engine decides",
    body: "Named, documented thresholds pick the method and record why each rejection happened. Deterministic and unit-tested.",
  },
  {
    title: "Its output becomes the prompt",
    body: "Metrics, exclusions and warnings go across as structured JSON — never the raw dataset.",
  },
  {
    title: "The model only writes prose",
    body: "It cannot change the recommendation. With no API key configured, the deterministic explanation is shown instead.",
  },
];

export default function Report({ caps }: { caps: Capabilities }) {
  const run = useOutletContext<RunDetail>();
  const [domain, setDomain] = useState("general");
  const [narrative, setNarrative] = useState<NarrativeOut | null>(run.narrative);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);

  async function generate() {
    setBusy(true); setError(null);
    try {
      setNarrative(await api.narrative(run.id, domain));
    } catch (e) {
      setError(String((e as Error).message));
    } finally {
      setBusy(false);
    }
  }

  async function copy() {
    if (!narrative) return;
    try {
      await navigator.clipboard.writeText(narrative.text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1600);
    } catch { /* clipboard can be blocked; the text is selectable anyway */ }
  }

  return (
    <>
      <PageHeader
        title="Report"
        subtitle="A written summary for people who will never open a reliability diagram."
      >
        <div className="w-[200px]">
          <Select value={domain} onChange={setDomain}
                  options={caps.domains.map((d) => ({ value: d, label: DOMAIN_LABELS[d] ?? d }))} />
        </div>
        <Button onClick={generate} disabled={busy}>
          {busy ? "Writing…" : narrative ? "Regenerate" : "Generate"}
        </Button>
      </PageHeader>

      <div className="flex items-start gap-4 p-8">
        <div className="w-[736px] shrink-0">
          <Card
            title="Executive summary"
            right={narrative && (
              <span className={`rounded px-2 py-1 font-mono text-[10px] tracking-wide ${
                narrative.source === "llm"
                  ? "bg-teal-50 text-teal-600"
                  : "bg-[#eef1f0] text-muted"
              }`}>
                {narrative.source === "llm" ? `GENERATED · ${narrative.model}` : "DETERMINISTIC"}
              </span>
            )}
          >
            <div className="px-6 pb-6 pt-5">
              {busy && <Spinner label="Asking the model…" />}

              {!busy && !narrative && (
                <p className="py-8 text-center text-[13px] text-muted">
                  Pick an audience and press Generate.
                </p>
              )}

              {!busy && narrative && (
                <>
                  <div className="whitespace-pre-wrap text-[14.5px] leading-[1.72] text-[#26332f]">
                    {narrative.text}
                  </div>

                  {narrative.source === "fallback" && (
                    <div className="mt-5">
                      <Banner tone="info" title="No language model was used">
                        {narrative.error ?? "Falling back to the Advisor's own explanation."}
                        {" "}This is the deterministic text — the page works without an API key,
                        which is why the fallback exists.
                      </Banner>
                    </div>
                  )}

                  <div className="mt-5 flex items-center gap-2.5 border-t border-[#edf0ef] pt-4">
                    <Button variant="ghost" onClick={copy}>{copied ? "Copied" : "Copy"}</Button>
                    <a href={api.reportPdfUrl(run.id)}
                       className="rounded-md bg-teal-500 px-4 py-2 text-[13px] font-medium text-white transition hover:bg-[#007c76]">
                      Download PDF
                    </a>
                  </div>
                </>
              )}

              {error && <div className="mt-4"><Banner tone="error">{error}</Banner></div>}
            </div>
          </Card>
        </div>

        <div className="flex min-w-0 grow flex-col gap-3.5">
          <Card title="How this was written">
            <div className="px-5 pb-5 pt-3.5">
              {STEPS.map((s, i) => (
                <div key={s.title} className="flex gap-3">
                  <div className="flex shrink-0 flex-col items-center">
                    <div className="flex h-[26px] w-[26px] items-center justify-center rounded-full border-[1.5px] border-teal-500 bg-teal-50">
                      <span className="font-mono text-[11px] font-semibold text-teal-600">
                        {i + 1}
                      </span>
                    </div>
                    {i < STEPS.length - 1 && <div className="my-1 w-[1.5px] grow bg-line" />}
                  </div>
                  <div className={i < STEPS.length - 1 ? "pb-4" : ""}>
                    <div className="text-[12.5px] font-semibold">{s.title}</div>
                    <div className="mt-1 text-[12px] leading-relaxed text-muted">{s.body}</div>
                  </div>
                </div>
              ))}
            </div>
          </Card>

          <Card title="Provider">
            <div className="px-5 pb-4 pt-3.5">
              {caps.narrative_provider ? (
                <p className="font-mono text-[12px] text-ink">{caps.narrative_provider}</p>
              ) : (
                <p className="text-[12px] leading-relaxed text-muted">
                  No API key configured. Set <span className="font-mono">ANTHROPIC_API_KEY</span> or{" "}
                  <span className="font-mono">OPENAI_API_KEY</span> and restart the API to enable
                  generated summaries. Everything else works without one.
                </p>
              )}
            </div>
          </Card>

          <Card title="Export">
            <div className="flex flex-col gap-2 px-5 pb-5 pt-3.5">
              <a href={api.reportPdfUrl(run.id)}
                 className="flex items-center gap-3 rounded-md border border-line px-3.5 py-3 transition hover:bg-[#fafbfa]">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#b42318"
                     strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <path d="M14 2v6h6" />
                </svg>
                <span className="grow text-[12.5px] font-medium">calibration_report.pdf</span>
              </a>
              <a href={api.metricsCsvUrl(run.id)}
                 className="flex items-center gap-3 rounded-md border border-line px-3.5 py-3 transition hover:bg-[#fafbfa]">
                <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#0d6d54"
                     strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                  <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z" />
                  <path d="M14 2v6h6" />
                </svg>
                <span className="grow text-[12.5px] font-medium">metrics.csv</span>
              </a>
            </div>
          </Card>
        </div>
      </div>
    </>
  );
}
