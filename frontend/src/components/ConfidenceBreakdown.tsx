import React from "react";
import type { ConfidenceBreakdownData, ConfidenceFactor } from "../api/types";

interface ConfidenceBreakdownProps {
  breakdown: ConfidenceBreakdownData;
}

interface FactorConfig {
  key: keyof ConfidenceBreakdownData;
  title: string;
  formatValue: (val: number) => string;
}

const FACTORS: ReadonlyArray<FactorConfig> = [
  {
    key: "scale_variation",
    title: "Cross-Frame Scale Stability",
    formatValue: (v) => `${(v * 100).toFixed(1)}% spread`,
  },
  {
    key: "mean_inlier_ratio",
    title: "Depth–SfM Inlier Agreement",
    formatValue: (v) => `${(v * 100).toFixed(0)}% inliers`,
  },
  {
    key: "matched_points",
    title: "Matched 3D Support",
    formatValue: (v) => `${Math.round(v).toLocaleString()} pts`,
  },
  {
    key: "parallax",
    title: "Camera Baseline Parallax",
    formatValue: (v) => `${v.toFixed(1)}\u00B0 median`,
  },
];

function scoreTierClass(score: number): string {
  if (score >= 0.75) return "subscore-fill--high";
  if (score >= 0.45) return "subscore-fill--medium";
  return "subscore-fill--low";
}

export const ConfidenceBreakdown: React.FC<ConfidenceBreakdownProps> = ({
  breakdown,
}) => {
  return (
    <div className="breakdown-grid">
      {FACTORS.map((cfg) => {
        const factor: ConfidenceFactor = breakdown[cfg.key];
        const pct = Math.max(0, Math.min(100, Math.round(factor.score * 100)));
        return (
          <div key={cfg.key} className="breakdown-item">
            <div className="breakdown-item__head">
              <span className="breakdown-item__title">{cfg.title}</span>
              <span className="breakdown-item__val">{cfg.formatValue(factor.value)}</span>
            </div>
            <div className="subscore-track" aria-label={`${cfg.title}: ${pct}%`}>
              <div
                className={`subscore-fill ${scoreTierClass(factor.score)}`}
                style={{ width: `${pct}%` }}
              />
            </div>
            <div className="breakdown-item__meta">
              <span className="breakdown-item__desc">{factor.explanation}</span>
              <strong className="breakdown-item__pct">{pct}%</strong>
            </div>
          </div>
        );
      })}
    </div>
  );
};
