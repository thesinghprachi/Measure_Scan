import React, { useMemo, useState } from "react";
import type { PerFrameMetric } from "../api/types";

export type MetricsSortKey =
  | "frame"
  | "s_i"
  | "inlier_ratio"
  | "abs_rel"
  | "rmse"
  | "n_points";

export type SortDirection = "asc" | "desc";

export const DEFAULT_MIN_INLIER_RATIO = 0.5;

/** Compute robust scale spread (1.4826 * median(|s_i - s*|)) across valid frames. */
export function computeRobustScaleSd(
  rows: ReadonlyArray<PerFrameMetric>,
  globalScale: number,
  relUncertainty: number = 0,
): number {
  const validS = rows
    .map((r) => r.s_i)
    .filter((v): v is number => typeof v === "number" && Number.isFinite(v) && v > 0);
  if (validS.length < 3) {
    return Math.max(1e-6, Math.abs(globalScale) * Math.max(relUncertainty, 0.05));
  }
  const devs = validS.map((v) => Math.abs(v - globalScale)).sort((a, b) => a - b);
  const mid = Math.floor(devs.length / 2);
  const medDev =
    devs.length % 2 === 1 ? devs[mid] : 0.5 * (devs[mid - 1] + devs[mid]);
  const madSd = 1.4826 * medDev;
  const fallbackSd = Math.abs(globalScale) * Math.max(relUncertainty, 0.02);
  return Math.max(madSd, fallbackSd * 0.5, 1e-6);
}

/**
 * Flag a frame as an outlier if |s_i - s*| > 2 * robustSd OR inlier_ratio < minInlierRatio.
 */
export function isOutlierFrame(
  row: PerFrameMetric,
  globalScale: number,
  robustSd: number,
  minInlierRatio: number = DEFAULT_MIN_INLIER_RATIO,
): boolean {
  const lowInliers =
    row.inlier_ratio !== null &&
    row.inlier_ratio !== undefined &&
    row.inlier_ratio < minInlierRatio;
  const farScale =
    row.s_i !== null &&
    row.s_i !== undefined &&
    Number.isFinite(row.s_i) &&
    robustSd > 0 &&
    Math.abs(row.s_i - globalScale) > 2 * robustSd;
  return Boolean(lowInliers || farScale);
}

const FRAME_COLLATOR = new Intl.Collator(undefined, { numeric: true, sensitivity: "base" });

/** Sort per-frame metrics stably, placing null/missing values at the end. */
export function sortMetrics(
  rows: ReadonlyArray<PerFrameMetric>,
  sortKey: MetricsSortKey,
  direction: SortDirection,
): PerFrameMetric[] {
  const factor = direction === "asc" ? 1 : -1;
  return [...rows].sort((a, b) => {
    if (sortKey === "frame") {
      return factor * FRAME_COLLATOR.compare(a.frame, b.frame);
    }
    const va = a[sortKey];
    const vb = b[sortKey];
    const aValid = typeof va === "number" && Number.isFinite(va);
    const bValid = typeof vb === "number" && Number.isFinite(vb);
    if (!aValid && !bValid) return 0;
    if (!aValid) return 1;
    if (!bValid) return -1;
    return factor * ((va as number) - (vb as number));
  });
}

function csvCell(val: string | number | boolean | null | undefined): string {
  if (val === null || val === undefined) return "";
  const str = String(val);
  if (/[",\n\r]/.test(str)) {
    return `"${str.replace(/"/g, '""')}"`;
  }
  return str;
}

/** Generate RFC-4180 CSV text for per-frame alignment metrics. */
export function buildMetricsCsv(
  rows: ReadonlyArray<PerFrameMetric>,
  globalScale: number,
  relUncertainty: number,
): string {
  const robustSd = computeRobustScaleSd(rows, globalScale, relUncertainty);
  const header = [
    "frame",
    "s_i",
    "inlier_ratio",
    "abs_rel",
    "rmse",
    "n_points",
    "residual_spread",
    "parallax_deg",
    "is_outlier",
  ].join(",");

  const lines = rows.map((row) => {
    const outlier = isOutlierFrame(row, globalScale, robustSd);
    return [
      csvCell(row.frame),
      csvCell(row.s_i),
      csvCell(row.inlier_ratio),
      csvCell(row.abs_rel),
      csvCell(row.rmse),
      csvCell(row.n_points),
      csvCell(row.residual_spread),
      csvCell(row.parallax_deg),
      csvCell(outlier),
    ].join(",");
  });

  return [header, ...lines].join("\n");
}

interface MetricsTableProps {
  jobId: string;
  perFrame: PerFrameMetric[];
  globalScale: number;
  relUncertainty: number;
  selectedFrameName?: string | null;
  onSelectFrame?: (frameName: string) => void;
}

export const MetricsTable: React.FC<MetricsTableProps> = ({
  jobId,
  perFrame,
  globalScale,
  relUncertainty,
  selectedFrameName,
  onSelectFrame,
}) => {
  const [sortKey, setSortKey] = useState<MetricsSortKey>("frame");
  const [sortDir, setSortDir] = useState<SortDirection>("asc");
  const [statusMsg, setStatusMsg] = useState<string>("");

  const robustSd = useMemo(
    () => computeRobustScaleSd(perFrame, globalScale, relUncertainty),
    [perFrame, globalScale, relUncertainty],
  );

  const sortedRows = useMemo(
    () => sortMetrics(perFrame, sortKey, sortDir),
    [perFrame, sortKey, sortDir],
  );

  const outlierCount = useMemo(
    () =>
      perFrame.filter((row) => isOutlierFrame(row, globalScale, robustSd)).length,
    [perFrame, globalScale, robustSd],
  );

  const handleSort = (key: MetricsSortKey, label: string) => {
    const nextDir: SortDirection =
      sortKey === key ? (sortDir === "asc" ? "desc" : "asc") : "asc";
    setSortKey(key);
    setSortDir(nextDir);
    setStatusMsg(`Sorted by ${label}, ${nextDir}ending, ${sortedRows.length} rows`);
  };

  const handleDownloadCsv = () => {
    const csv = buildMetricsCsv(sortedRows, globalScale, relUncertainty);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = `measurescan_${jobId}_metrics.csv`;
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    URL.revokeObjectURL(url);
  };

  if (perFrame.length === 0) {
    return (
      <div className="empty-state" role="status">
        No per-frame alignment metrics were recorded for this scan.
      </div>
    );
  }

  const columns: ReadonlyArray<{ key: MetricsSortKey; label: string }> = [
    { key: "frame", label: "Frame" },
    { key: "s_i", label: "s_i" },
    { key: "inlier_ratio", label: "Inlier Ratio" },
    { key: "abs_rel", label: "Abs Rel" },
    { key: "rmse", label: "RMSE" },
    { key: "n_points", label: "n_points" },
  ];

  return (
    <div className="metrics-table-section">
      <div className="metrics-table-head">
        <div>
          <h3>Per-Frame Alignment Metrics</h3>
          <p className="muted" style={{ margin: "4px 0 0", fontSize: "0.84rem" }}>
            Outliers highlighted ({outlierCount} of {perFrame.length} frames): |s<sub>i</sub> &minus; s*| &gt; 2&sigma;<sub>MAD</sub> ({(2 * robustSd).toFixed(4)}) or inlier ratio &lt; 50%.
          </p>
        </div>
        <button
          type="button"
          className="btn btn--secondary"
          onClick={handleDownloadCsv}
        >
          Download CSV
        </button>
      </div>

      <span className="sr-only" role="status">
        {statusMsg}
      </span>

      <div
        className="table-scroll"
        role="region"
        aria-labelledby="metrics-table-caption"
        tabIndex={0}
      >
        <table className="metrics-table">
          <caption id="metrics-table-caption" className="sr-only">
            Per-frame scale alignment and depth error metrics
          </caption>
          <thead>
            <tr>
              {columns.map((col) => {
                const isSorted = sortKey === col.key;
                const ariaSort = isSorted
                  ? sortDir === "asc"
                    ? "ascending"
                    : "descending"
                  : undefined;
                return (
                  <th key={col.key} scope="col" aria-sort={ariaSort}>
                    <button
                      type="button"
                      className="sort-btn"
                      aria-description="Sortable"
                      onClick={() => handleSort(col.key, col.label)}
                    >
                      <span>{col.label}</span>
                      <span className="sort-indicator" aria-hidden="true" />
                    </button>
                  </th>
                );
              })}
              <th scope="col">Status</th>
            </tr>
          </thead>
          <tbody>
            {sortedRows.map((row) => {
              const outlier = isOutlierFrame(row, globalScale, robustSd);
              const isSelected = selectedFrameName === row.frame;
              return (
                <tr
                  key={row.frame}
                  className={`${outlier ? "row--outlier" : ""} ${isSelected ? "row--selected" : ""}`}
                >
                  <td>
                    {onSelectFrame ? (
                      <button
                        type="button"
                        className="frame-jump-btn"
                        onClick={() => onSelectFrame(row.frame)}
                      >
                        {row.frame}
                      </button>
                    ) : (
                      row.frame
                    )}
                  </td>
                  <td>{row.s_i !== null && row.s_i !== undefined ? row.s_i.toFixed(5) : "—"}</td>
                  <td>
                    {row.inlier_ratio !== null && row.inlier_ratio !== undefined
                      ? `${(row.inlier_ratio * 100).toFixed(1)}%`
                      : "—"}
                  </td>
                  <td>
                    {row.abs_rel !== null && row.abs_rel !== undefined
                      ? row.abs_rel.toFixed(3)
                      : "—"}
                  </td>
                  <td>
                    {row.rmse !== null && row.rmse !== undefined ? row.rmse.toFixed(2) : "—"}
                  </td>
                  <td>{row.n_points}</td>
                  <td>
                    {outlier ? (
                      <span className="flag-pill flag-pill--low">Outlier</span>
                    ) : (
                      <span className="flag-pill flag-pill--high">Inlier</span>
                    )}
                  </td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
};
