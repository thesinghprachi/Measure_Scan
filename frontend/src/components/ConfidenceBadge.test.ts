import { describe, expect, it } from "vitest";
import {
  LOW_CONFIDENCE_WARNING,
  getBadgeTone,
  getLowConfidenceWarning,
} from "./ConfidenceBadge";

describe("ConfidenceBadge helpers", () => {
  it("maps High, Medium, and Low flags to distinct badge tones and labels", () => {
    expect(getBadgeTone("High")).toEqual({
      className: "flag-pill flag-pill--high",
      icon: "\u2713",
      label: "High Confidence",
    });
    expect(getBadgeTone("Medium")).toEqual({
      className: "flag-pill flag-pill--medium",
      icon: "\u25C6",
      label: "Medium Confidence",
    });
    expect(getBadgeTone("Low")).toEqual({
      className: "flag-pill flag-pill--low",
      icon: "!",
      label: "Low Confidence",
    });
  });

  it("returns the plain-language warning only when flag is Low", () => {
    expect(getLowConfidenceWarning("High")).toBeNull();
    expect(getLowConfidenceWarning("Medium")).toBeNull();
    expect(getLowConfidenceWarning("Low")).toBe(LOW_CONFIDENCE_WARNING);
    expect(getLowConfidenceWarning("Low")).toContain("Measurements may be unreliable");
  });
});
