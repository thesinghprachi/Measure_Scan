import React, { useEffect, useState } from "react";
import { Link, useNavigate, useParams } from "react-router-dom";
import { ApiError, fileUrl, getResult, getStatus } from "../api/client";
import type { JobResultResponse, JobStatusResponse } from "../api/types";
import { ErrorBanner } from "../components/ErrorBanner";
import { ProgressBar } from "../components/ProgressBar";
import { PointCloudViewer } from "../components/viewer/PointCloudViewer";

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

  return (
    <main className={`container ${isDone ? "container--wide" : ""}`}>
      <div className="topbar">
        <Link to="/" className="back-link">&larr; New Scan</Link>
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
          !connectionError && <p className="muted">Connecting to job status...</p>
        )}

        {status?.stage === "failed" && (
          <div style={{ marginTop: "16px" }}>
            <ErrorBanner
              message={status.error || "Processing failed. Please try another video."}
              actionLabel="Try again"
              onAction={() => navigate("/")}
            />
          </div>
        )}
      </section>

      {status?.stage === "done" && result && (
        <section className="panel results-panel" aria-label="Results">
          <div className="results-head">
            <h2>Results</h2>
            <span className={`flag-pill flag-pill--${result.flag.toLowerCase()}`}>
              {result.flag} Confidence ({result.confidence.toFixed(1)}/100)
            </span>
          </div>

          <p className="muted">{result.explanation}</p>

          <div className="stats-grid">
            <div className="stat-box">
              <span className="stat-label">Global Scale (s*)</span>
              <strong className="stat-value">{result.global_scale.toFixed(5)}</strong>
            </div>
            <div className="stat-box">
              <span className="stat-label">Rel. Scale Uncertainty (&sigma;<sub>s</sub>)</span>
              <strong className="stat-value">{(result.rel_uncertainty * 100).toFixed(2)}%</strong>
            </div>
            <div className="stat-box">
              <span className="stat-label">Aligned Frames</span>
              <strong className="stat-value">{result.per_frame.length}</strong>
            </div>
          </div>

          <div className="actions" style={{ marginTop: "16px", marginBottom: "20px" }}>
            <a
              className="btn btn--secondary"
              href={fileUrl(result.files.pointcloud)}
              download="pointcloud.ply"
            >
              Download Point Cloud (.ply)
            </a>
            <a
              className="btn btn--secondary"
              href={fileUrl(result.files.cameras)}
              download="cameras.json"
            >
              Download Cameras (.json)
            </a>
          </div>

          <PointCloudViewer
            jobId={result.job_id}
            pointcloudUrl={fileUrl(result.files.pointcloud)}
            camerasUrl={fileUrl(result.files.cameras)}
          />
        </section>
      )}
    </main>
  );
};
