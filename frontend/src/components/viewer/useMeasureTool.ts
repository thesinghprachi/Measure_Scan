import { useCallback, useEffect, useState } from "react";
import { ApiError, measure } from "../../api/client";
import type { ConfidenceFlag } from "../../api/types";

export type Vec3 = [number, number, number];

export interface MeasurementItem {
  id: string;
  index: number;
  p1: Vec3;
  p2: Vec3;
  distance_m: number;
  error_m: number;
  error_pct: number;
  flag: ConfidenceFlag;
  warning: string | null;
  midpoint: Vec3;
}

export interface BoundingBoxLike {
  min: Vec3;
  max: Vec3;
}

export interface SpatialPointIndex {
  min: Vec3;
  max: Vec3;
  cellSize: number;
  cells: Map<string, number[]>;
}

/** Format measurement text like `0.91 m ± 0.02 m (2%)`. */
export function formatMeasurementValue(
  distanceM: number,
  errorM: number,
  errorPct: number,
): string {
  const pct = Math.round(errorPct);
  return `${distanceM.toFixed(2)} m \u00B1 ${errorM.toFixed(2)} m (${pct}%)`;
}

/** Format full midpoint label text like `Distance: 0.91 m ± 0.02 m (2%)`. */
export function formatMeasurementLabel(
  distanceM: number,
  errorM: number,
  errorPct: number,
): string {
  return `Distance: ${formatMeasurementValue(distanceM, errorM, errorPct)}`;
}

/** Remove a measurement by ID and renumber remaining items 1..N. */
export function removeMeasurementById(
  items: MeasurementItem[],
  id: string,
): MeasurementItem[] {
  return items
    .filter((item) => item.id !== id)
    .map((item, idx) => ({ ...item, index: idx + 1 }));
}

function cellKey(ix: number, iy: number, iz: number): string {
  return `${ix},${iy},${iz}`;
}

/**
 * Build a uniform 3D voxel hash grid for fast ray-to-point picking on 100k+ point clouds.
 */
export function buildSpatialPointIndex(
  positions: Float32Array,
  bounds: BoundingBoxLike,
  targetDivisions: number = 28,
): SpatialPointIndex {
  const dx = bounds.max[0] - bounds.min[0];
  const dy = bounds.max[1] - bounds.min[1];
  const dz = bounds.max[2] - bounds.min[2];
  const maxSpan = Math.max(dx, dy, dz, 1e-3);
  const cellSize = Math.max(maxSpan / Math.max(4, targetDivisions), 1e-3);
  const invCell = 1.0 / cellSize;

  const cells = new Map<string, number[]>();
  const count = Math.floor(positions.length / 3);
  for (let i = 0; i < count; i++) {
    const x = positions[i * 3];
    const y = positions[i * 3 + 1];
    const z = positions[i * 3 + 2];
    const ix = Math.floor((x - bounds.min[0]) * invCell);
    const iy = Math.floor((y - bounds.min[1]) * invCell);
    const iz = Math.floor((z - bounds.min[2]) * invCell);
    const key = cellKey(ix, iy, iz);
    let bucket = cells.get(key);
    if (!bucket) {
      bucket = [];
      cells.set(key, bucket);
    }
    bucket.push(i);
  }

  return {
    min: bounds.min,
    max: bounds.max,
    cellSize,
    cells,
  };
}

function intersectRayBox(
  origin: Vec3,
  dir: Vec3,
  min: Vec3,
  max: Vec3,
  pad: number,
): [number, number] | null {
  let tMin = 0;
  let tMax = Infinity;

  for (let axis = 0; axis < 3; axis++) {
    const lo = min[axis] - pad;
    const hi = max[axis] + pad;
    const d = dir[axis];
    const o = origin[axis];
    if (Math.abs(d) < 1e-12) {
      if (o < lo || o > hi) return null;
    } else {
      let t1 = (lo - o) / d;
      let t2 = (hi - o) / d;
      if (t1 > t2) {
        const tmp = t1;
        t1 = t2;
        t2 = tmp;
      }
      tMin = Math.max(tMin, t1);
      tMax = Math.min(tMax, t2);
      if (tMin > tMax) return null;
    }
  }
  return [tMin, tMax];
}

export interface PickHit {
  index: number;
  point: Vec3;
  distToRay: number;
  rayT: number;
}

/**
 * Pick the nearest 3D point to a ray within `threshold`.
 * Uses the spatial voxel grid when provided to avoid scanning all 100k+ points.
 */
export function pickNearestPointToRay(
  positions: Float32Array,
  rayOrigin: Vec3,
  rayDir: Vec3,
  threshold: number,
  spatialIndex?: SpatialPointIndex,
): PickHit | null {
  const dirLen = Math.hypot(rayDir[0], rayDir[1], rayDir[2]);
  if (dirLen < 1e-12 || threshold <= 0) return null;
  const dx = rayDir[0] / dirLen;
  const dy = rayDir[1] / dirLen;
  const dz = rayDir[2] / dirLen;

  let best: PickHit | null = null;
  const threshSq = threshold * threshold;

  const evalCandidate = (idx: number) => {
    const px = positions[idx * 3];
    const py = positions[idx * 3 + 1];
    const pz = positions[idx * 3 + 2];
    const vx = px - rayOrigin[0];
    const vy = py - rayOrigin[1];
    const vz = pz - rayOrigin[2];
    const t = vx * dx + vy * dy + vz * dz;
    if (t < 0) return;

    const cx = rayOrigin[0] + t * dx - px;
    const cy = rayOrigin[1] + t * dy - py;
    const cz = rayOrigin[2] + t * dz - pz;
    const distSq = cx * cx + cy * cy + cz * cz;
    if (distSq > threshSq) return;

    const distToRay = Math.sqrt(distSq);
    if (
      best === null ||
      distToRay < best.distToRay - 1e-5 ||
      (Math.abs(distToRay - best.distToRay) <= 1e-5 && t < best.rayT)
    ) {
      best = {
        index: idx,
        point: [px, py, pz],
        distToRay,
        rayT: t,
      };
    }
  };

  if (!spatialIndex) {
    const count = Math.floor(positions.length / 3);
    for (let i = 0; i < count; i++) {
      evalCandidate(i);
    }
    return best;
  }

  const slab = intersectRayBox(
    rayOrigin,
    [dx, dy, dz],
    spatialIndex.min,
    spatialIndex.max,
    threshold + spatialIndex.cellSize,
  );
  if (!slab) return null;

  const [tStart, tEnd] = slab;
  const invCell = 1.0 / spatialIndex.cellSize;
  const neighborRadius = Math.max(1, Math.ceil(threshold * invCell));
  const stepSize = spatialIndex.cellSize * 0.5;
  const visitedCells = new Set<string>();

  for (let t = tStart; t <= tEnd + stepSize; t += stepSize) {
    const clampedT = Math.min(t, tEnd);
    const rx = rayOrigin[0] + clampedT * dx;
    const ry = rayOrigin[1] + clampedT * dy;
    const rz = rayOrigin[2] + clampedT * dz;

    const baseIx = Math.floor((rx - spatialIndex.min[0]) * invCell);
    const baseIy = Math.floor((ry - spatialIndex.min[1]) * invCell);
    const baseIz = Math.floor((rz - spatialIndex.min[2]) * invCell);

    for (let ox = -neighborRadius; ox <= neighborRadius; ox++) {
      for (let oy = -neighborRadius; oy <= neighborRadius; oy++) {
        for (let oz = -neighborRadius; oz <= neighborRadius; oz++) {
          const k = cellKey(baseIx + ox, baseIy + oy, baseIz + oz);
          if (visitedCells.has(k)) continue;
          visitedCells.add(k);
          const bucket = spatialIndex.cells.get(k);
          if (!bucket) continue;
          for (let b = 0; b < bucket.length; b++) {
            evalCandidate(bucket[b]);
          }
        }
      }
    }
  }

  return best;
}

export function useMeasureTool(jobId: string) {
  const [measureMode, setMeasureMode] = useState<boolean>(false);
  const [pendingPoint, setPendingPoint] = useState<Vec3 | null>(null);
  const [measuring, setMeasuring] = useState<boolean>(false);
  const [measureError, setMeasureError] = useState<string | null>(null);
  const [measurements, setMeasurements] = useState<MeasurementItem[]>([]);
  const [hoveredId, setHoveredId] = useState<string | null>(null);

  const cancelPending = useCallback(() => {
    setPendingPoint(null);
    setMeasureError(null);
  }, []);

  useEffect(() => {
    const onKeyDown = (evt: KeyboardEvent) => {
      if (evt.key === "Escape") {
        setPendingPoint(null);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  const handlePointPicked = useCallback(
    async (point: Vec3) => {
      if (!measureMode || measuring) return;
      setMeasureError(null);

      if (!pendingPoint) {
        setPendingPoint(point);
        return;
      }

      const p1 = pendingPoint;
      const p2 = point;
      setPendingPoint(null);
      setMeasuring(true);

      try {
        const res = await measure(jobId, { p1, p2 });
        const midpoint: Vec3 = [
          (p1[0] + p2[0]) * 0.5,
          (p1[1] + p2[1]) * 0.5,
          (p1[2] + p2[2]) * 0.5,
        ];
        setMeasurements((prev) => [
          ...prev,
          {
            id: `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`,
            index: prev.length + 1,
            p1,
            p2,
            distance_m: res.distance_m,
            error_m: res.error_m,
            error_pct: res.error_pct,
            flag: res.flag,
            warning: res.warning,
            midpoint,
          },
        ]);
      } catch (err) {
        const msg =
          err instanceof ApiError || err instanceof Error
            ? err.message
            : "Could not compute distance measurement.";
        setMeasureError(msg);
      } finally {
        setMeasuring(false);
      }
    },
    [jobId, measureMode, measuring, pendingPoint],
  );

  const deleteMeasurement = useCallback((id: string) => {
    setMeasurements((prev) => removeMeasurementById(prev, id));
    setHoveredId((prev) => (prev === id ? null : prev));
  }, []);

  const toggleMeasureMode = useCallback(() => {
    setMeasureMode((prev) => {
      const next = !prev;
      if (!next) {
        setPendingPoint(null);
      }
      return next;
    });
    setMeasureError(null);
  }, []);

  return {
    measureMode,
    toggleMeasureMode,
    pendingPoint,
    measuring,
    measureError,
    measurements,
    hoveredId,
    setHoveredId,
    handlePointPicked,
    cancelPending,
    deleteMeasurement,
  };
}
