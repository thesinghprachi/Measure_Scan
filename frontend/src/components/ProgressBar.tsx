import React, { useId } from "react";
import { mapStageProgress } from "../api/client";
import type { JobStage } from "../api/types";

interface ProgressBarProps {
  stage: JobStage;
  progress: number;
  elapsedS: number;
  etaS: number | null;
}

function formatDuration(seconds: number): string {
  const s = Math.max(0, Math.round(seconds));
  const mins = Math.floor(s / 60);
  const rem = s % 60;
  return mins > 0 ? `${mins}m ${rem}s` : `${rem}s`;
}

export const ProgressBar: React.FC<ProgressBarProps> = ({
  stage,
  progress,
  elapsedS,
  etaS,
}) => {
  const progressId = useId();
  const { percent, steps, activeLabel } = mapStageProgress(stage, progress);
  const isIndeterminate = stage === "queued";

  return (
    <div className="progress-card">
      <div className="progress-header">
        <label htmlFor={progressId} className="progress-title" role="status" aria-live="polite">
          Stage: <strong>{activeLabel}</strong>
        </label>
        <span className="progress-percent">
          {isIndeterminate ? "Waiting in queue..." : `${percent.toFixed(0)}%`}
        </span>
      </div>

      <progress
        id={progressId}
        className={`progress-bar ${stage === "failed" ? "progress-bar--failed" : ""}`}
        max={100}
        value={isIndeterminate ? undefined : percent}
      />

      <ol className="stepper" aria-label="Pipeline stages">
        {steps.map((step, index) => (
          <li key={step.key} className={`stepper__item stepper__item--${step.status}`}>
            <span className="stepper__dot" aria-hidden="true">
              {step.status === "completed" ? "\u2713" : step.status === "failed" ? "!" : index + 1}
            </span>
            <span className="stepper__label">{step.label}</span>
          </li>
        ))}
      </ol>

      <div className="progress-meta">
        <span>Elapsed: <strong>{formatDuration(elapsedS)}</strong></span>
        {etaS !== null && stage !== "done" && stage !== "failed" && (
          <span>Estimated remaining: <strong>~{formatDuration(etaS)}</strong></span>
        )}
        {stage === "done" && <span>Processing complete</span>}
      </div>
    </div>
  );
};
