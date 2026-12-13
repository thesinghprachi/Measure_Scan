import React, { useMemo, useRef, useState } from "react";
import { fileUrl } from "../api/client";
import type { JobResultResponse } from "../api/types";
import { DepthGallery, buildDepthFramePairs } from "./DepthGallery";
import { MetricsTable } from "./MetricsTable";
import { ScaleChart } from "./ScaleChart";
import { PointCloudViewer } from "./viewer/PointCloudViewer";

export type ResultTabId = "viewer" | "depth" | "metrics";

interface ResultsTabsProps {
  result: JobResultResponse;
}

const TAB_ITEMS: ReadonlyArray<{ id: ResultTabId; label: string }> = [
  { id: "viewer", label: "3D & Measure" },
  { id: "depth", label: "Depth" },
  { id: "metrics", label: "Metrics" },
];

export const ResultsTabs: React.FC<ResultsTabsProps> = ({ result }) => {
  const [activeTab, setActiveTab] = useState<ResultTabId>("viewer");
  const [selectedFrameIndex, setSelectedFrameIndex] = useState<number>(0);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const pairs = useMemo(
    () =>
      buildDepthFramePairs(
        result.files.frames,
        result.files.depth_images,
        result.per_frame,
      ),
    [result.files.frames, result.files.depth_images, result.per_frame],
  );

  const selectedFrameName = pairs[selectedFrameIndex]?.filename ?? null;

  const jumpToFrameByName = (frameName: string) => {
    const idx = pairs.findIndex((p) => p.filename === frameName);
    if (idx >= 0) {
      setSelectedFrameIndex(idx);
    }
    setActiveTab("depth");
  };

  const handleTabKeyDown = (evt: React.KeyboardEvent<HTMLDivElement>) => {
    const curIdx = TAB_ITEMS.findIndex((t) => t.id === activeTab);
    if (evt.key === "ArrowRight") {
      evt.preventDefault();
      const next = (curIdx + 1) % TAB_ITEMS.length;
      setActiveTab(TAB_ITEMS[next].id);
      tabRefs.current[next]?.focus();
    } else if (evt.key === "ArrowLeft") {
      evt.preventDefault();
      const prev = (curIdx - 1 + TAB_ITEMS.length) % TAB_ITEMS.length;
      setActiveTab(TAB_ITEMS[prev].id);
      tabRefs.current[prev]?.focus();
    } else if (evt.key === "Home") {
      evt.preventDefault();
      setActiveTab(TAB_ITEMS[0].id);
      tabRefs.current[0]?.focus();
    } else if (evt.key === "End") {
      evt.preventDefault();
      const last = TAB_ITEMS.length - 1;
      setActiveTab(TAB_ITEMS[last].id);
      tabRefs.current[last]?.focus();
    }
  };

  return (
    <div className="results-tabs">
      <div
        className="tablist"
        role="tablist"
        aria-label="Scan result views"
        onKeyDown={handleTabKeyDown}
      >
        {TAB_ITEMS.map((tab, idx) => {
          const isSelected = activeTab === tab.id;
          return (
            <button
              key={tab.id}
              ref={(el) => {
                tabRefs.current[idx] = el;
              }}
              type="button"
              role="tab"
              id={`tab-${tab.id}`}
              aria-selected={isSelected}
              tabIndex={isSelected ? 0 : -1}
              className="tab-btn"
              onClick={() => setActiveTab(tab.id)}
            >
              {tab.label}
            </button>
          );
        })}
      </div>

      {/* Keep PointCloudViewer mounted so WebGL state and measurements persist across tab switches */}
      <div
        role="tabpanel"
        aria-labelledby="tab-viewer"
        hidden={activeTab !== "viewer"}
      >
        <PointCloudViewer
          jobId={result.job_id}
          pointcloudUrl={fileUrl(result.files.pointcloud)}
          camerasUrl={fileUrl(result.files.cameras)}
        />
      </div>

      <div
        role="tabpanel"
        aria-labelledby="tab-depth"
        hidden={activeTab !== "depth"}
      >
        {activeTab === "depth" && (
          <DepthGallery
            frames={result.files.frames}
            depthImages={result.files.depth_images}
            perFrame={result.per_frame}
            selectedIndex={selectedFrameIndex}
            onSelectIndex={setSelectedFrameIndex}
          />
        )}
      </div>

      <div
        role="tabpanel"
        aria-labelledby="tab-metrics"
        hidden={activeTab !== "metrics"}
      >
        {activeTab === "metrics" && (
          <div className="metrics-tab-stack">
            <ScaleChart
              perFrame={result.per_frame}
              globalScale={result.global_scale}
              relUncertainty={result.rel_uncertainty}
              selectedFrameName={selectedFrameName}
              onSelectFrame={jumpToFrameByName}
            />
            <MetricsTable
              jobId={result.job_id}
              perFrame={result.per_frame}
              globalScale={result.global_scale}
              relUncertainty={result.rel_uncertainty}
              selectedFrameName={selectedFrameName}
              onSelectFrame={jumpToFrameByName}
            />
          </div>
        )}
      </div>
    </div>
  );
};
