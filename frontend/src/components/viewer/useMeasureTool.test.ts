import { describe, expect, it } from "vitest";
import {
  type MeasurementItem,
  buildSpatialPointIndex,
  formatMeasurementLabel,
  formatMeasurementValue,
  pickNearestPointToRay,
  removeMeasurementById,
} from "./useMeasureTool";

describe("useMeasureTool pure helpers", () => {
  it("formats distance labels with uncertainty and percentage", () => {
    expect(formatMeasurementValue(0.91, 0.02, 2.2)).toBe("0.91 m \u00B1 0.02 m (2%)");
    expect(formatMeasurementLabel(0.91, 0.02, 2.2)).toBe(
      "Distance: 0.91 m \u00B1 0.02 m (2%)",
    );
  });

  it("picks the nearest point to a ray and ignores behind/out-of-threshold points", () => {
    const positions = new Float32Array([
      0.0, 0.0, -3.0, // behind ray origin
      0.0, 0.35, 2.0, // further from ray
      0.0, 0.03, 5.0, // closest to ray
      1.5, 1.5, 4.0, // outside threshold
    ]);
    const index = buildSpatialPointIndex(positions, {
      min: [-1, -1, -4],
      max: [2, 2, 6],
    });

    const hit = pickNearestPointToRay(positions, [0, 0, 0], [0, 0, 1], 0.4, index);
    expect(hit).not.toBeNull();
    expect(hit?.index).toBe(2);
    expect(hit?.point[0]).toBeCloseTo(0);
    expect(hit?.point[1]).toBeCloseTo(0.03);
    expect(hit?.point[2]).toBeCloseTo(5.0);

    const miss = pickNearestPointToRay(positions, [10, 10, 0], [0, 0, 1], 0.2, index);
    expect(miss).toBeNull();
  });

  it("picks accurately and quickly on 120k+ points via spatial index", () => {
    const n = 120_000;
    const positions = new Float32Array(n * 3);
    for (let i = 0; i < n; i++) {
      let x = ((i * 73) % 1000) / 100.0 - 5.0;
      const y = ((i * 137) % 1000) / 100.0 - 5.0;
      const z = ((i * 251) % 1000) / 100.0;
      if (Math.abs(x) < 0.08 && Math.abs(y) < 0.08) {
        x += 0.25;
      }
      positions[i * 3] = x;
      positions[i * 3 + 1] = y;
      positions[i * 3 + 2] = z;
    }
    // Inject exact target point right on the test ray.
    const targetIdx = 54_321;
    positions[targetIdx * 3] = 0.005;
    positions[targetIdx * 3 + 1] = -0.004;
    positions[targetIdx * 3 + 2] = 4.25;

    const index = buildSpatialPointIndex(positions, {
      min: [-5, -5, 0],
      max: [5, 5, 10],
    });
    const t0 = performance.now();
    const hit = pickNearestPointToRay(positions, [0, 0, -1], [0, 0, 1], 0.1, index);
    const elapsedMs = performance.now() - t0;

    expect(hit).not.toBeNull();
    expect(hit?.index).toBe(targetIdx);
    expect(elapsedMs).toBeLessThan(100);
  });

  it("deletes a measurement and re-indexes remaining items", () => {
    const mk = (id: string, index: number, dist: number): MeasurementItem => ({
      id,
      index,
      p1: [0, 0, 0],
      p2: [dist, 0, 0],
      distance_m: dist,
      error_m: 0.02,
      error_pct: 2,
      flag: "High",
      warning: null,
      midpoint: [dist * 0.5, 0, 0],
    });

    const items = [mk("a", 1, 0.5), mk("b", 2, 0.91), mk("c", 3, 1.4)];
    const after = removeMeasurementById(items, "b");
    expect(after.map((m) => [m.id, m.index, m.distance_m])).toEqual([
      ["a", 1, 0.5],
      ["c", 2, 1.4],
    ]);
  });
});
