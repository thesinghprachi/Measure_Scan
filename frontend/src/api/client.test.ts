import { afterEach, describe, expect, it, vi } from "vitest";
import {
  ApiError,
  fileUrl,
  getResult,
  getStatus,
  loadDemo,
  mapStageProgress,
  measure,
  uploadVideo,
} from "./client";

describe("mapStageProgress", () => {
  it("marks all steps pending for queued", () => {
    const res = mapStageProgress("queued", 0);
    expect(res.percent).toBe(0);
    expect(res.activeLabel).toBe("Queued");
    expect(res.steps.map((s) => s.status)).toEqual([
      "pending",
      "pending",
      "pending",
      "pending",
      "pending",
    ]);
  });

  it("maps extracting, colmap, depth, scaling, and done sequentially", () => {
    const depth = mapStageProgress("depth", 0.55);
    expect(depth.percent).toBe(55);
    expect(depth.activeLabel).toBe("Depth");
    expect(depth.steps.map((s) => s.status)).toEqual([
      "completed",
      "completed",
      "active",
      "pending",
      "pending",
    ]);

    const done = mapStageProgress("done", 0.99);
    expect(done.percent).toBe(100);
    expect(done.steps.every((s) => s.status === "completed")).toBe(true);
  });

  it("marks the stage where a failure occurred", () => {
    const failed = mapStageProgress("failed", 0.42);
    expect(failed.activeLabel).toBe("Failed");
    expect(failed.steps.map((s) => s.status)).toEqual([
      "completed",
      "completed",
      "failed",
      "pending",
      "pending",
    ]);
  });
});

describe("API client", () => {
  const originalFetch = globalThis.fetch;

  afterEach(() => {
    globalThis.fetch = originalFetch;
    vi.restoreAllMocks();
  });

  it("builds file URLs cleanly", () => {
    expect(fileUrl("/files/abc/pointcloud.ply", "/api")).toBe("/api/files/abc/pointcloud.ply");
    expect(fileUrl("files/abc/cameras.json", "http://localhost:8000")).toBe(
      "http://localhost:8000/files/abc/cameras.json",
    );
    expect(fileUrl("/api/files/abc/0001.jpg", "/api")).toBe("/api/files/abc/0001.jpg");
  });

  it("calls upload, status, result, demo, and measure endpoints", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (url.endsWith("/upload")) {
        expect(init?.method).toBe("POST");
        expect(init?.body).toBeInstanceOf(FormData);
        return new Response(JSON.stringify({ job_id: "job123" }), { status: 200 });
      }
      if (url.endsWith("/status/job123")) {
        return new Response(
          JSON.stringify({
            job_id: "job123",
            stage: "depth",
            progress: 0.6,
            error: null,
            elapsed_s: 12.5,
            eta_s: 8.3,
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/result/job123")) {
        return new Response(
          JSON.stringify({
            job_id: "job123",
            global_scale: 0.083,
            rel_uncertainty: 0.09,
            confidence: 85.5,
            flag: "High",
            explanation: "Looks good",
            per_frame: [],
            files: {
              pointcloud: "/files/job123/pointcloud.ply",
              cameras: "/files/job123/cameras.json",
              depth_images: [],
              frames: [],
            },
          }),
          { status: 200 },
        );
      }
      if (url.endsWith("/demo")) {
        expect(init?.method).toBe("POST");
        return new Response(JSON.stringify({ job_id: "demo1" }), { status: 200 });
      }
      if (url.endsWith("/measure/job123")) {
        expect(init?.method).toBe("POST");
        return new Response(
          JSON.stringify({
            distance_m: 0.5,
            error_m: 0.05,
            error_pct: 10,
            flag: "High",
            warning: null,
          }),
          { status: 200 },
        );
      }
      return new Response("Not Found", { status: 404 });
    });

    globalThis.fetch = fetchMock as unknown as typeof fetch;

    const fakeFile = new File(["abc"], "room.mp4", { type: "video/mp4" });
    const up = await uploadVideo(fakeFile, "/api");
    expect(up.job_id).toBe("job123");

    const st = await getStatus("job123", "/api");
    expect(st.stage).toBe("depth");
    expect(st.progress).toBe(0.6);

    const res = await getResult("job123", "/api");
    expect(res.flag).toBe("High");

    const demo = await loadDemo("/api");
    expect(demo.job_id).toBe("demo1");

    const meas = await measure("job123", { p1: [0, 0, 0], p2: [0.3, 0.4, 0] }, "/api");
    expect(meas.distance_m).toBe(0.5);
  });

  it("surfaces plain-language API and connection errors", async () => {
    globalThis.fetch = vi.fn(async () =>
      new Response(JSON.stringify({ detail: "Unsupported file type '.txt'." }), { status: 400 }),
    ) as unknown as typeof fetch;

    await expect(
      uploadVideo(new File(["hi"], "notes.txt", { type: "text/plain" }), "/api"),
    ).rejects.toMatchObject({
      name: "ApiError",
      status: 400,
      message: "Unsupported file type '.txt'.",
    });

    globalThis.fetch = vi.fn(async () => {
      throw new TypeError("Failed to fetch");
    }) as unknown as typeof fetch;

    await expect(getStatus("job123", "/api")).rejects.toThrow(
      /Cannot reach the MeasureScan server/,
    );

    globalThis.fetch = vi.fn(async () =>
      new Response("", { status: 500 }),
    ) as unknown as typeof fetch;

    await expect(getStatus("job123", "/api")).rejects.toThrow(/Lost connection/);

    globalThis.fetch = vi.fn(async () =>
      new Response("Bad Gateway", { status: 502 }),
    ) as unknown as typeof fetch;

    await expect(getStatus("job123", "/api")).rejects.toBeInstanceOf(ApiError);
  });
});
