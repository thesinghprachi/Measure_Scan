import React from "react";
import type { ConfidenceFlag } from "../api/types";

export interface BadgeTone {
  className: string;
  icon: string;
  label: string;
}

export function getBadgeTone(flag: ConfidenceFlag): BadgeTone {
  switch (flag) {
    case "High":
      return {
        className: "flag-pill flag-pill--high",
        icon: "\u2713",
        label: "High Confidence",
      };
    case "Medium":
      return {
        className: "flag-pill flag-pill--medium",
        icon: "\u25C6",
        label: "Medium Confidence",
      };
    case "Low":
      return {
        className: "flag-pill flag-pill--low",
        icon: "!",
        label: "Low Confidence",
      };
  }
}

export const LOW_CONFIDENCE_WARNING =
  "Measurements may be unreliable. Try a slower video with more camera movement.";

export const LOW_CONFIDENCE_TIPS: ReadonlyArray<string> = [
  "Pan and translate slowly (20–30 s) instead of rotating in place so COLMAP has strong camera parallax.",
  "Keep textured surfaces (edges, furniture, patterns) in view and avoid blank walls or harsh glare.",
  "Maintain steady lighting and avoid rapid shakes that cause motion blur.",
];

export function getLowConfidenceWarning(flag: ConfidenceFlag): string | null {
  return flag === "Low" ? LOW_CONFIDENCE_WARNING : null;
}

interface ConfidenceBadgeProps {
  flag: ConfidenceFlag;
  score?: number;
}

export const ConfidenceBadge: React.FC<ConfidenceBadgeProps> = ({ flag, score }) => {
  const tone = getBadgeTone(flag);
  return (
    <span className={tone.className}>
      <span aria-hidden="true">{tone.icon}</span>{" "}
      {tone.label}
      {score !== undefined ? ` (${score.toFixed(1)}/100)` : ""}
    </span>
  );
};
