import React, { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ApiError, getResult, getStatus } from "../api/client";
import type { JobResultResponse, JobStatusResponse } from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
import { ProgressBar } from "../components/ProgressBar";
import { ResultsTabs } from "../components/ResultsTabs";
import { SummaryCard } from "../components/SummaryCard";

const POLL_INTERVAL_MS = 1500;

export const JobPage: React.FC = () => {
  const { id } = useParams<{ id: string }>();
  const navigate = useNavigate();

  const [status, setStatus] = useState<JobStatusResponse | null>(null);
  const [result, setResult] = useState<JobResultResponse | null>(null);
  const [connectionError, setConnectionError] = useState<string | null>(null);

  useEffect(() => {
    if (!id) return;

    let cancelled = false;
    let timerId: number | undefined;

    const poll = async () => {
      try {
        const nextStatus = await getStatus(id);
        if (cancelled) return;
        setConnectionError(null);
        setStatus(nextStatus);

        if (nextStatus.stage === "done") {
          const res = await getResult(id);
          if (!cancelled) {
            setResult(res);
          }
          return;
        }
        if (nextStatus.stage === "failed") {
          return;
        }
        timerId = window.setTimeout(poll, POLL_INTERVAL_MS);
      } catch (err) {
        if (cancelled) return;
        const msg =
          err instanceof ApiError || err instanceof Error
            ? err.message
            : "Lost connection to the MeasureScan server.";
        setConnectionError(msg);
      }
    };

    void poll();
    return () => {
      cancelled = true;
      if (timerId !== undefined) {
        window.clearTimeout(timerId);
      }
    };
  }, [id]);

  if (!id) {
    return (
      <main className="container">
        <ErrorBanner
          message="No job ID provided."
          actionLabel="Back to upload"
          onAction={() => navigate("/")}
        />
      </main>
    );
  }

  const isDone = status?.stage === "done" && result !== null;
  const isFetchingResult = status?.stage === "done" && result === null && !connectionError;

  return (
    <main className={`container ${isDone ? "container--wide" : ""}`}>
      <div className="topbar">
        <Link to="/" className="btn btn--secondary btn--sm">&larr; New scan</Link>
        <span className="job-id">Job <code>{id}</code></span>
      </div>

      <section className="panel">
        <h1>Scan Progress</h1>

        {connectionError && (
          <ErrorBanner
            message={connectionError}
            actionLabel="Try again"
            onAction={() => navigate("/")}
          />
        )}

        {status ? (
          <ProgressBar
            stage={status.stage}
            progress={status.progress}
            elapsedS={status.elapsed_s}
            etaS={status.eta_s}
          />
        ) : (
          !connectionError && (
            <div className="skeleton-stack" aria-label="Loading job status">
              <div className="skeleton skeleton--title" />
              <div className="skeleton skeleton--bar" />
              <div className="skeleton skeleton--meta" />
            </div>
          )
        )}

        {status?.stage === "failed" && (
          <div style={{ marginTop: "16px" }}>
            <ErrorBanner
              message={status.error || "Processing failed. Please try a slower video with good lighting."}
              actionLabel="Try again"
              onAction={() => navigate("/")}
            />
          </div>
        )}
      </section>

      {isFetchingResult && (
        <section className="panel" aria-label="Loading results">
          <div className="skeleton-stack">
            <div className="skeleton skeleton--title" />
            <div className="skeleton skeleton--bar" />
            <div className="skeleton skeleton--canvas" />
          </div>
        </section>
      )}

      {isDone && result && (
        <section className="panel results-panel" aria-label="Results">
          <SummaryCard result={result} />
          <ResultsTabs result={result} />
        </section>
      )}
    </main>
  );
};
