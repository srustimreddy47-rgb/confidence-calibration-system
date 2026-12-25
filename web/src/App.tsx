import { useEffect, useState } from "react";
import {
  Navigate,
  Outlet,
  Route,
  Routes,
  useNavigate,
  useParams,
  useLocation,
} from "react-router-dom";

import { api, waitForRun } from "./api";
import { Banner, Rail, Spinner } from "./components/ui";
import type { Capabilities, RunDetail } from "./types";

import NewRun from "./screens/NewRun";
import Overview from "./screens/Overview";
import BeforeAfter from "./screens/BeforeAfter";
import Threshold from "./screens/Threshold";
import Errors from "./screens/Errors";
import Conformal from "./screens/Conformal";
import Report from "./screens/Report";
import Leaderboard from "./screens/Leaderboard";

/** Loads the run named in the URL and keeps polling until it is terminal, so a
 *  deep link to a still-running job resolves on its own. */
function RunShell() {
  const { runId = "" } = useParams();
  const [run, setRun] = useState<RunDetail | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let alive = true;
    setRun(null);
    setError(null);
    waitForRun(runId, (r) => {
      if (alive) setRun(r);
    })
      .then((r) => {
        if (alive) setRun(r);
      })
      .catch((e) => {
        if (alive) setError(String(e.message ?? e));
      });
    return () => {
      alive = false;
    };
  }, [runId]);

  if (error) {
    return (
      <Layout run={null}>
        <div className="p-8">
          <Banner tone="error" title="Could not load this run">
            {error}
          </Banner>
        </div>
      </Layout>
    );
  }
  if (!run || run.status === "queued" || run.status === "running") {
    return (
      <Layout run={run}>
        <div className="flex min-h-[60vh] items-center justify-center">
          <Spinner label={run ? `Run is ${run.status}…` : "Loading run…"} />
        </div>
      </Layout>
    );
  }
  if (run.status === "error") {
    return (
      <Layout run={run}>
        <div className="p-8">
          <Banner tone="error" title="This run failed">
            {run.error}
          </Banner>
        </div>
      </Layout>
    );
  }
  return (
    <Layout run={run}>
      <Outlet context={run} />
    </Layout>
  );
}

function Layout({
  run,
  children,
}: {
  run: RunDetail | null;
  children: React.ReactNode;
}) {
  const { pathname } = useLocation();
  useEffect(() => {
    window.scrollTo(0, 0);
  }, [pathname]);
  return (
    <div className="workspace">
      <Rail run={run} />
      <main className="min-w-0">{children}</main>
    </div>
  );
}

function StandaloneLayout() {
  return (
    <Layout run={null}>
      <Outlet />
    </Layout>
  );
}

export default function App() {
  const [caps, setCaps] = useState<Capabilities | null>(null);
  const [capsError, setCapsError] = useState<string | null>(null);
  const navigate = useNavigate();

  useEffect(() => {
    api
      .capabilities()
      .then(setCaps)
      .catch((e) => setCapsError(String(e.message ?? e)));
  }, []);

  if (capsError) {
    return (
      <Layout run={null}>
        <div className="p-8">
          <Banner tone="error" title="Cannot reach the API">
            {capsError}
            <div className="mt-2 font-mono text-[11.5px]">
              Check that the calibration service is running.{" "}
              <button
                className="underline"
                onClick={() => window.location.reload()}
              >
                Try again
              </button>
            </div>
          </Banner>
        </div>
      </Layout>
    );
  }
  if (!caps) {
    return (
      <Layout run={null}>
        <div className="flex min-h-[60vh] items-center justify-center">
          <Spinner label="Connecting…" />
        </div>
      </Layout>
    );
  }

  return (
    <Routes>
      <Route element={<StandaloneLayout />}>
        <Route
          path="/"
          element={
            <NewRun caps={caps} onStarted={(id) => navigate(`/runs/${id}`)} />
          }
        />
        <Route path="/leaderboard" element={<Leaderboard caps={caps} />} />
      </Route>
      <Route path="/runs/:runId" element={<RunShell />}>
        <Route index element={<Overview caps={caps} />} />
        <Route path="before-after" element={<BeforeAfter />} />
        <Route path="threshold" element={<Threshold />} />
        <Route path="errors" element={<Errors caps={caps} />} />
        <Route path="conformal" element={<Conformal />} />
        <Route path="report" element={<Report caps={caps} />} />
      </Route>
      <Route path="*" element={<Navigate to="/" replace />} />
    </Routes>
  );
}
