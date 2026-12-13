import type {
  JobResultResponse,
  JobStage,
  JobStatusResponse,
  MeasureRequest,
  MeasureResponse,
  UploadResponse,
} from "./types";

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

export interface StageStep {
  key: Exclude<JobStage, "queued" | "failed">;
  label: string;
  status: "pending" | "active" | "completed" | "failed";
}

export const PIPELINE_STAGES: ReadonlyArray<{
  key: Exclude<JobStage, "queued" | "failed">;
  label: string;
  minProgress: number;
}> = [
  { key: "extracting", label: "Extracting", minProgress: 0.0 },
  { key: "colmap", label: "COLMAP", minProgress: 0.07 },
  { key: "depth", label: "Depth", minProgress: 0.3 },
  { key: "scaling", label: "Scaling", minProgress: 0.98 },
  { key: "done", label: "Done", minProgress: 1.0 },
];

/**
 * Map a backend job stage + raw 0..1 progress into a clamped percentage (0..100)
 * and ordered stepper statuses for Extracting -> COLMAP -> Depth -> Scaling -> Done.
 */
export function mapStageProgress(
  stage: JobStage,
  progress: number,
): { percent: number; steps: StageStep[]; activeLabel: string } {
  const safeProgress = Number.isFinite(progress)
    ? Math.max(0, Math.min(1, progress))
    : 0;
  const percent =
    stage === "done" ? 100 : Math.round(safeProgress * 1000) / 10;

  if (stage === "queued") {
    return {
      percent: 0,
      activeLabel: "Queued",
      steps: PIPELINE_STAGES.map((s) => ({
        key: s.key,
        label: s.label,
        status: "pending",
      })),
    };
  }

  if (stage === "failed") {
    // Infer the stage where failure occurred from progress threshold.
    let failIdx = 0;
    for (let i = 0; i < PIPELINE_STAGES.length - 1; i++) {
      if (safeProgress >= PIPELINE_STAGES[i].minProgress) {
        failIdx = i;
      }
    }
    return {
      percent,
      activeLabel: "Failed",
      steps: PIPELINE_STAGES.map((s, idx) => ({
        key: s.key,
        label: s.label,
        status: idx < failIdx ? "completed" : idx === failIdx ? "failed" : "pending",
      })),
    };
  }

  const activeIdx = PIPELINE_STAGES.findIndex((s) => s.key === stage);
  return {
    percent,
    activeLabel: PIPELINE_STAGES[activeIdx]?.label ?? stage,
    steps: PIPELINE_STAGES.map((s, idx) => {
      if (stage === "done") {
        return { key: s.key, label: s.label, status: "completed" };
      }
      if (idx < activeIdx) {
        return { key: s.key, label: s.label, status: "completed" };
      }
      if (idx === activeIdx) {
        return { key: s.key, label: s.label, status: "active" };
      }
      return { key: s.key, label: s.label, status: "pending" };
    }),
  };
}

export function getApiBase(): string {
  const envBase =
    typeof import.meta !== "undefined" &&
    import.meta.env &&
    typeof import.meta.env.VITE_API_BASE === "string"
      ? import.meta.env.VITE_API_BASE.trim()
      : "";
  if (envBase) {
    return envBase.replace(/\/+$/, "");
  }
  return "/api";
}

export function fileUrl(relativeFilePath: string, base: string = getApiBase()): string {
  const cleanPath = relativeFilePath.startsWith("/")
    ? relativeFilePath
    : `/${relativeFilePath}`;
  if (!base) {
    return cleanPath;
  }
  if (cleanPath.startsWith(`${base}/`)) {
    return cleanPath;
  }
  return `${base}${cleanPath}`;
}

async function requestJson<T>(
  path: string,
  init: RequestInit = {},
  timeoutMs: number = 15000,
  base: string = getApiBase(),
): Promise<T> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);

  let resp: Response;
  try {
    resp = await fetch(`${base}${path}`, {
      ...init,
      signal: controller.signal,
    });
  } catch (err) {
    clearTimeout(timer);
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiError(
        "Request timed out while contacting the MeasureScan server. Please check if the back end is still running.",
        0,
      );
    }
    throw new ApiError(
      "Cannot reach the MeasureScan server. Make sure the back end is running on port 8000 and try again.",
      0,
    );
  } finally {
    clearTimeout(timer);
  }

  if (resp.status === 502 || resp.status === 503 || resp.status === 504) {
    throw new ApiError(
      "Lost connection to the MeasureScan server (the back end appears offline). Restart it and refresh.",
      resp.status,
    );
  }

  const text = await resp.text();
  let parsed: unknown = null;
  if (text) {
    try {
      parsed = JSON.parse(text);
    } catch {
      parsed = null;
    }
  }

  if (!resp.ok) {
    const detail =
      parsed && typeof parsed === "object" && "detail" in parsed && typeof (parsed as { detail?: unknown }).detail === "string"
        ? (parsed as { detail: string }).detail
        : null;
    if (detail) {
      throw new ApiError(detail, resp.status);
    }
    if (resp.status >= 500 && !text) {
      throw new ApiError(
        "Lost connection to the MeasureScan server (the back end appears offline). Restart it and refresh.",
        resp.status,
      );
    }
    throw new ApiError(text || `Server returned HTTP ${resp.status}.`, resp.status);
  }

  return parsed as T;
}

export async function uploadVideo(
  file: File,
  base: string = getApiBase(),
): Promise<UploadResponse> {
  const form = new FormData();
  form.append("file", file, file.name);
  return requestJson<UploadResponse>(
    "/upload",
    { method: "POST", body: form },
    120_000,
    base,
  );
}

export async function getStatus(
  jobId: string,
  base: string = getApiBase(),
): Promise<JobStatusResponse> {
  return requestJson<JobStatusResponse>(
    `/status/${encodeURIComponent(jobId)}`,
    { method: "GET" },
    10_000,
    base,
  );
}

export async function getResult(
  jobId: string,
  base: string = getApiBase(),
): Promise<JobResultResponse> {
  return requestJson<JobResultResponse>(
    `/result/${encodeURIComponent(jobId)}`,
    { method: "GET" },
    15_000,
    base,
  );
}

export async function loadDemo(
  base: string = getApiBase(),
): Promise<UploadResponse> {
  return requestJson<UploadResponse>(
    "/demo",
    { method: "POST" },
    15_000,
    base,
  );
}

export async function measure(
  jobId: string,
  body: MeasureRequest,
  base: string = getApiBase(),
): Promise<MeasureResponse> {
  return requestJson<MeasureResponse>(
    `/measure/${encodeURIComponent(jobId)}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
    15_000,
    base,
  );
}
