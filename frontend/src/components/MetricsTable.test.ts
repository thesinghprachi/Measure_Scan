import { describe, expect, it } from "vitest";
import type { PerFrameMetric } from "../api/types";
import { buildDepthFramePairs } from "./DepthGallery";
import {
  buildMetricsCsv,
  computeRobustScaleSd,
  isOutlierFrame,
  sortMetrics,
} from "./MetricsTable";

const SAMPLE_ROWS: PerFrameMetric[] = [
  {
    frame: "0001.jpg",
    s_i: 2.5,
    inlier_ratio: 0.85,
    abs_rel: 0.08,
    rmse: 0.22,
    n_points: 120,
    residual_spread: 0.04,
    parallax_deg: 6.2,
  },
  {
    frame: "0002.jpg",
    s_i: 2.52,
    inlier_ratio: 0.82,
    abs_rel: 0.09,
    rmse: 0.25,
    n_points: 95,
    residual_spread: 0.05,
    parallax_deg: 5.9,
  },
  {
    frame: "0003.jpg",
    s_i: 2.48,
    inlier_ratio: 0.78,
    abs_rel: 0.11,
    rmse: 0.3,
    n_points: 150,
    residual_spread: 0.06,
    parallax_deg: 6.5,
  },
  {
    frame: "0004.jpg",
    s_i: 4.1, // > 2 robust SDs away from s*=2.5
    inlier_ratio: 0.75,
    abs_rel: 0.45,
    rmse: 1.8,
    n_points: 60,
    residual_spread: 0.12,
    parallax_deg: 4.1,
  },
  {
    frame: "0005.jpg",
    s_i: 2.49,
    inlier_ratio: 0.35, // below 0.50 inlier threshold
    abs_rel: 0.31,
    rmse: 0.9,
    n_points: 40,
    residual_spread: 0.21,
    parallax_deg: 3.5,
  },
];

describe("MetricsTable pure helpers", () => {
  it("flags outlier frames by robust SD distance and inlier ratio threshold", () => {
    const sStar = 2.5;
    const robustSd = computeRobustScaleSd(SAMPLE_ROWS, sStar, 0.03);
    expect(robustSd).toBeGreaterThan(0);

    const statuses = SAMPLE_ROWS.map((r) => isOutlierFrame(r, sStar, robustSd));
    expect(statuses).toEqual([false, false, false, true, true]);
  });

  it("sorts columns ascending/descending and keeps null values last", () => {
    const withNull: PerFrameMetric[] = [
      ...SAMPLE_ROWS,
      {
        frame: "0010.jpg",
        s_i: null,
        inlier_ratio: null,
        abs_rel: null,
        rmse: null,
        n_points: 0,
        residual_spread: null,
        parallax_deg: null,
      },
    ];

    const bySiDesc = sortMetrics(withNull, "s_i", "desc");
    expect(bySiDesc[0].frame).toBe("0004.jpg");
    expect(bySiDesc[bySiDesc.length - 1].frame).toBe("0010.jpg");

    const byPtsAsc = sortMetrics(SAMPLE_ROWS, "n_points", "asc");
    expect(byPtsAsc.map((r) => r.n_points)).toEqual([40, 60, 95, 120, 150]);

    const byFrameDesc = sortMetrics(withNull, "frame", "desc");
    expect(byFrameDesc[0].frame).toBe("0010.jpg");
    expect(byFrameDesc[byFrameDesc.length - 1].frame).toBe("0001.jpg");
  });

  it("generates CSV with expected headers, values, and outlier column", () => {
    const csv = buildMetricsCsv(SAMPLE_ROWS, 2.5, 0.03);
    const lines = csv.split("\n");
    expect(lines).toHaveLength(SAMPLE_ROWS.length + 1);
    expect(lines[0]).toBe(
      "frame,s_i,inlier_ratio,abs_rel,rmse,n_points,residual_spread,parallax_deg,is_outlier",
    );
    expect(lines[1]).toBe("0001.jpg,2.5,0.85,0.08,0.22,120,0.04,6.2,false");
    expect(lines[4]).toContain("0004.jpg,4.1,");
    expect(lines[4].endsWith(",true")).toBe(true);
    expect(lines[5].endsWith(",true")).toBe(true);
  });
});

describe("DepthGallery pair builder", () => {
  it("matches frames, colorized depth maps, and per-frame metrics by filename stem", () => {
    const pairs = buildDepthFramePairs(
      ["/files/job1/frames/0001.jpg", "/files/job1/frames/0002.jpg"],
      ["/files/job1/depth/depth_0001.png", "/files/job1/depth/depth_0002.png"],
      [SAMPLE_ROWS[0]],
    );
    expect(pairs).toHaveLength(2);
    expect(pairs[0].filename).toBe("0001.jpg");
    expect(pairs[0].depthUrl).toBe("/api/files/job1/depth/depth_0001.png");
    expect(pairs[0].metric?.s_i).toBe(2.5);
    expect(pairs[1].metric).toBeNull();
  });
});
