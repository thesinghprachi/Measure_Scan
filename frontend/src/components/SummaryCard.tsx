import React, { useState } from "react";
import { fileUrl } from "../api/client";
import type { JobResultResponse } from "../api/types";
import {
  ConfidenceBadge,
  LOW_CONFIDENCE_TIPS,
  getLowConfidenceWarning,
} from "./ConfidenceBadge";
import { ConfidenceBreakdown } from "./ConfidenceBreakdown";

interface SummaryCardProps {
  result: JobResultResponse;
}

export const SummaryCard: React.FC<SummaryCardProps> = ({ result }) => {
  const [expanded, setExpanded] = useState<boolean>(false);
  const lowWarning = getLowConfidenceWarning(result.flag);
  const clampedScore = Math.max(0, Math.min(100, result.confidence));
  const gaugeTone =
    result.flag === "High"
      ? "gauge-fill--high"
      : result.flag === "Medium"
        ? "gauge-fill--medium"
        : "gauge-fill--low";

  return (
    <section className="summary-card" aria-label="Reconstruction Summary">
      {result.is_demo && (
        <div className="demo-banner" role="status">
          <strong>Demo scene, precomputed</strong> &mdash; Loaded instantly from cached sample
          outputs. Upload your own 20&ndash;30 s video via <em>New scan</em> to test a real recording.
        </div>
      )}

      <div className="results-head">
        <div>
          <h2>Results Summary</h2>
          <p className="muted" style={{ margin: "4px 0 0" }}>
            {result.explanation}
          </p>
        </div>
        <ConfidenceBadge flag={result.flag} score={result.confidence} />
      </div>

      <div className="confidence-gauge" aria-label={`Confidence score ${clampedScore.toFixed(1)} out of 100`}>
        <div className="confidence-gauge__labels">
          <span>Alignment Confidence</span>
          <strong>{clampedScore.toFixed(1)} / 100</strong>
        </div>
        <div className="confidence-gauge__track">
          <div
            className={`confidence-gauge__fill ${gaugeTone}`}
            style={{ width: `${clampedScore}%` }}
          />
        </div>
      </div>

      {lowWarning && (
        <div className="low-warning-box" role="alert">
          <strong>{lowWarning}</strong>
          <ul>
            {LOW_CONFIDENCE_TIPS.map((tip) => (
              <li key={tip}>{tip}</li>
            ))}
          </ul>
        </div>
      )}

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

      <div className="summary-actions">
        <div className="actions" style={{ marginTop: 0 }}>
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

        {result.confidence_breakdown && (
          <button
            type="button"
            className="btn btn--secondary"
            aria-expanded={expanded}
            onClick={() => setExpanded((prev) => !prev)}
          >
            {expanded ? "Hide score breakdown" : "Why this score?"}
          </button>
        )}
      </div>

      {expanded && result.confidence_breakdown && (
        <div className="breakdown-panel">
          <ConfidenceBreakdown breakdown={result.confidence_breakdown} />
        </div>
      )}
    </section>
  );
};
