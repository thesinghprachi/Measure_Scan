import React, { useEffect, useMemo, useState } from "react";
import { fileUrl } from "../api/client";
import type { PerFrameMetric } from "../api/types";

export interface DepthFramePair {
  index: number;
  filename: string;
  frameUrl: string;
  depthUrl: string | null;
  metric: PerFrameMetric | null;
}

interface DepthGalleryProps {
  frames: string[];
  depthImages: string[];
  perFrame: PerFrameMetric[];
  selectedIndex: number;
  onSelectIndex: (index: number) => void;
}

function basename(urlOrPath: string): string {
  const clean = urlOrPath.split("?")[0];
  const idx = clean.lastIndexOf("/");
  return idx >= 0 ? clean.slice(idx + 1) : clean;
}

function stem(filename: string): string {
  const dot = filename.lastIndexOf(".");
  return dot >= 0 ? filename.slice(0, dot) : filename;
}

export function buildDepthFramePairs(
  frames: string[],
  depthImages: string[],
  perFrame: PerFrameMetric[],
): DepthFramePair[] {
  const metricByName = new Map<string, PerFrameMetric>();
  for (const row of perFrame) {
    metricByName.set(row.frame, row);
  }

  const depthByStem = new Map<string, string>();
  for (const dUrl of depthImages) {
    const dName = basename(dUrl);
    const dStem = stem(dName).replace(/^depth_/, "");
    depthByStem.set(dStem, dUrl);
  }

  return frames.map((fUrl, idx) => {
    const fname = basename(fUrl);
    const fStem = stem(fname);
    const matchedDepth = depthByStem.get(fStem) ?? depthImages[idx] ?? null;
    return {
      index: idx,
      filename: fname,
      frameUrl: fileUrl(fUrl),
      depthUrl: matchedDepth ? fileUrl(matchedDepth) : null,
      metric: metricByName.get(fname) ?? null,
    };
  });
}

export const DepthGallery: React.FC<DepthGalleryProps> = ({
  frames,
  depthImages,
  perFrame,
  selectedIndex,
  onSelectIndex,
}) => {
  const [viewMode, setViewMode] = useState<"side-by-side" | "overlay">("side-by-side");
  const [opacity, setOpacity] = useState<number>(0.6);
  const [imgLoaded, setImgLoaded] = useState<{ frame: boolean; depth: boolean }>({
    frame: false,
    depth: false,
  });
  const [imgError, setImgError] = useState<string | null>(null);

  const pairs = useMemo(
    () => buildDepthFramePairs(frames, depthImages, perFrame),
    [frames, depthImages, perFrame],
  );

  const clampedIndex =
    pairs.length > 0 ? Math.max(0, Math.min(selectedIndex, pairs.length - 1)) : 0;
  const current = pairs[clampedIndex] ?? null;

  useEffect(() => {
    if (pairs.length > 0 && clampedIndex !== selectedIndex) {
      onSelectIndex(clampedIndex);
    }
  }, [clampedIndex, selectedIndex, pairs.length, onSelectIndex]);

  // Reset per-image load/error markers when switching frames.
  useEffect(() => {
    setImgLoaded({ frame: false, depth: false });
    setImgError(null);
  }, [current?.frameUrl, current?.depthUrl]);

  // Preload adjacent frames & depth maps so scrubbing stays smooth.
  useEffect(() => {
    if (pairs.length === 0) return;
    const offsets = [-2, -1, 1, 2];
    for (const offset of offsets) {
      const target = pairs[clampedIndex + offset];
      if (!target) continue;
      const preFrame = new Image();
      preFrame.src = target.frameUrl;
      if (target.depthUrl) {
        const preDepth = new Image();
        preDepth.src = target.depthUrl;
      }
    }
  }, [pairs, clampedIndex]);

  const handleContainerKeyDown = (evt: React.KeyboardEvent<HTMLDivElement>) => {
    if (pairs.length === 0) return;
    const tag = (evt.target as HTMLElement | null)?.tagName;
    if (tag === "INPUT") return; // Native <input type="range"> already handles arrows.
    if (evt.key === "ArrowLeft") {
      evt.preventDefault();
      onSelectIndex(Math.max(0, clampedIndex - 1));
    } else if (evt.key === "ArrowRight") {
      evt.preventDefault();
      onSelectIndex(Math.min(pairs.length - 1, clampedIndex + 1));
    } else if (evt.key === "Home") {
      evt.preventDefault();
      onSelectIndex(0);
    } else if (evt.key === "End") {
      evt.preventDefault();
      onSelectIndex(pairs.length - 1);
    }
  };

  if (pairs.length === 0) {
    return (
      <div className="empty-state" role="status">
        No extracted keyframes or depth maps were found for this job.
      </div>
    );
  }

  const sVal = current?.metric?.s_i;
  const isWaitingImages = !imgLoaded.frame && !imgError;

  return (
    <div
      className="depth-gallery"
      tabIndex={0}
      onKeyDown={handleContainerKeyDown}
      aria-label="Keyframe and depth map gallery"
    >
      <div className="depth-toolbar">
        <div className="depth-mode-group" role="group" aria-label="Depth comparison mode">
          <button
            type="button"
            className={`btn ${viewMode === "side-by-side" ? "btn--primary" : "btn--secondary"}`}
            onClick={() => setViewMode("side-by-side")}
          >
            Side by side
          </button>
          <button
            type="button"
            className={`btn ${viewMode === "overlay" ? "btn--primary" : "btn--secondary"}`}
            onClick={() => setViewMode("overlay")}
          >
            Overlay
          </button>
        </div>

        {viewMode === "overlay" && (
          <label className="toolbar-slider">
            <span>Depth opacity ({Math.round(opacity * 100)}%)</span>
            <input
              type="range"
              min={0}
              max={1}
              step={0.05}
              value={opacity}
              onChange={(e) => setOpacity(parseFloat(e.target.value))}
            />
          </label>
        )}

        <div className="depth-nav-buttons">
          <button
            type="button"
            className="btn btn--secondary"
            disabled={clampedIndex <= 0}
            onClick={() => onSelectIndex(Math.max(0, clampedIndex - 1))}
          >
            &larr; Prev
          </button>
          <button
            type="button"
            className="btn btn--secondary"
            disabled={clampedIndex >= pairs.length - 1}
            onClick={() => onSelectIndex(Math.min(pairs.length - 1, clampedIndex + 1))}
          >
            Next &rarr;
          </button>
        </div>
      </div>

      <div className="depth-slider-row">
        <label htmlFor="depth-frame-slider" className="muted">
          Frame {clampedIndex + 1} of {pairs.length}
        </label>
        <input
          id="depth-frame-slider"
          type="range"
          min={0}
          max={pairs.length - 1}
          step={1}
          value={clampedIndex}
          onChange={(e) => onSelectIndex(parseInt(e.target.value, 10))}
          aria-label="Select frame index"
        />
      </div>

      {imgError && (
        <div className="error-banner" role="alert">
          <div className="error-banner__content">
            <strong className="error-banner__title">Image load error</strong>
            <p className="error-banner__message">{imgError}</p>
          </div>
        </div>
      )}

      {viewMode === "side-by-side" ? (
        <div className="depth-side-grid">
          <figure className="depth-figure">
            <figcaption>Original Keyframe ({current.filename})</figcaption>
            <div className="depth-img-box">
              {isWaitingImages && <span className="depth-loading">Loading frame...</span>}
              <img
                src={current.frameUrl}
                alt={`Keyframe ${current.filename}`}
                onLoad={() => setImgLoaded((p) => ({ ...p, frame: true }))}
                onError={() => setImgError(`Could not load keyframe image ${current.filename}.`)}
              />
            </div>
          </figure>

          <figure className="depth-figure">
            <figcaption>Colorized Metric Depth (Depth Anything V2)</figcaption>
            <div className="depth-img-box">
              {current.depthUrl ? (
                <>
                  {!imgLoaded.depth && !imgError && (
                    <span className="depth-loading">Loading depth map...</span>
                  )}
                  <img
                    src={current.depthUrl}
                    alt={`Depth map for ${current.filename}`}
                    onLoad={() => setImgLoaded((p) => ({ ...p, depth: true }))}
                    onError={() =>
                      setImgError(`Could not load depth map for ${current.filename}.`)
                    }
                  />
                </>
              ) : (
                <div className="empty-state">Depth map unavailable for this frame.</div>
              )}
            </div>
          </figure>
        </div>
      ) : (
        <figure className="depth-figure depth-overlay-wrap">
          <figcaption>
            Overlay: {current.filename} (Depth opacity {Math.round(opacity * 100)}%)
          </figcaption>
          <div className="depth-overlay-stage">
            <img
              className="depth-overlay-base"
              src={current.frameUrl}
              alt={`Keyframe ${current.filename}`}
              onLoad={() => setImgLoaded((p) => ({ ...p, frame: true }))}
              onError={() => setImgError(`Could not load keyframe image ${current.filename}.`)}
            />
            {current.depthUrl && (
              <img
                className="depth-overlay-top"
                src={current.depthUrl}
                alt={`Depth overlay for ${current.filename}`}
                style={{ opacity }}
                onLoad={() => setImgLoaded((p) => ({ ...p, depth: true }))}
                onError={() =>
                  setImgError(`Could not load depth map for ${current.filename}.`)
                }
              />
            )}
          </div>
        </figure>
      )}

      <div className="depth-caption">
        <span>
          Frame <strong>#{clampedIndex + 1}</strong> (<code>{current.filename}</code>)
        </span>
        <span>
          Per-frame scale s<sub>i</sub>:{" "}
          <strong>{sVal !== null && sVal !== undefined ? sVal.toFixed(5) : "Unregistered"}</strong>
        </span>
        {current.metric && (
          <span>
            Inliers: <strong>{((current.metric.inlier_ratio ?? 0) * 100).toFixed(0)}%</strong>
            {" · "}
            Matched points: <strong>{current.metric.n_points}</strong>
          </span>
        )}
      </div>
    </div>
  );
};
