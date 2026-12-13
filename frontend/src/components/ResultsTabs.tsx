import React, { useEffect, useMemo, useRef, useState } from "react";
import { fileUrl } from "../api/client";
import type { JobResultResponse } from "../api/types";
import { DepthGallery, buildDepthFramePairs } from "./DepthGallery";
import { MetricsTable } from "./MetricsTable";
import { ScaleChart } from "./ScaleChart";
import { PointCloudViewer } from "./viewer/PointCloudViewer";

export type ResultTabId = "viewer" | "depth" | "metrics" | "3dgs";

interface ResultsTabsProps {
  result: JobResultResponse;
}

function isVideoMedia(url: string): boolean {
  const clean = url.split("?")[0].toLowerCase();
  return clean.endsWith(".mp4") || clean.endsWith(".webm");
}

export const ResultsTabs: React.FC<ResultsTabsProps> = ({ result }) => {
  const gsMedia = result.files.gs_media ?? [];
  const has3dgs = gsMedia.length > 0;

  const tabItems = useMemo<ReadonlyArray<{ id: ResultTabId; label: string }>>(() => {
    const base: Array<{ id: ResultTabId; label: string }> = [
      { id: "viewer", label: "3D & Measure" },
      { id: "depth", label: "Depth" },
      { id: "metrics", label: "Metrics" },
    ];
    if (has3dgs) {
      base.push({ id: "3dgs", label: "3DGS" });
    }
    return base;
  }, [has3dgs]);

  const [activeTab, setActiveTab] = useState<ResultTabId>("viewer");
  const [selectedFrameIndex, setSelectedFrameIndex] = useState<number>(0);
  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);

  useEffect(() => {
    if (activeTab === "3dgs" && !has3dgs) {
      setActiveTab("viewer");
    }
  }, [activeTab, has3dgs]);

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
    const curIdx = tabItems.findIndex((t) => t.id === activeTab);
    if (evt.key === "ArrowRight") {
      evt.preventDefault();
      const next = (curIdx + 1) % tabItems.length;
      setActiveTab(tabItems[next].id);
      tabRefs.current[next]?.focus();
    } else if (evt.key === "ArrowLeft") {
      evt.preventDefault();
      const prev = (curIdx - 1 + tabItems.length) % tabItems.length;
      setActiveTab(tabItems[prev].id);
      tabRefs.current[prev]?.focus();
    } else if (evt.key === "Home") {
      evt.preventDefault();
      setActiveTab(tabItems[0].id);
      tabRefs.current[0]?.focus();
    } else if (evt.key === "End") {
      evt.preventDefault();
      const last = tabItems.length - 1;
      setActiveTab(tabItems[last].id);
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
        {tabItems.map((tab, idx) => {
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

      {has3dgs && (
        <div
          role="tabpanel"
          aria-labelledby="tab-3dgs"
          hidden={activeTab !== "3dgs"}
        >
          {activeTab === "3dgs" && (
            <div className="gs-preview-grid">
              {gsMedia.map((mediaPath) => {
                const resolved = fileUrl(mediaPath);
                const fname = mediaPath.split("/").pop() ?? "3dgs";
                return (
                  <figure key={mediaPath} className="depth-figure">
                    <figcaption>3D Gaussian Splatting Render ({fname})</figcaption>
                    {isVideoMedia(mediaPath) ? (
                      <video
                        className="gs-media-el"
                        src={resolved}
                        controls
                        loop
                        playsInline
                      />
                    ) : (
                      <img
                        className="gs-media-el"
                        src={resolved}
                        alt={`3DGS preview ${fname}`}
                      />
                    )}
                  </figure>
                );
              })}
            </div>
          )}
        </div>
      )}
    </div>
  );
};
