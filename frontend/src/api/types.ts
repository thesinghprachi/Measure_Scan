/** TypeScript types mirroring backend/app/schemas.py */

export type JobStage =
  | "queued"
  | "extracting"
  | "colmap"
  | "depth"
  | "scaling"
  | "done"
  | "failed";

export type ConfidenceFlag = "High" | "Medium" | "Low";

export interface UploadResponse {
  job_id: string;
}

export interface JobStatusResponse {
  job_id: string;
  stage: JobStage;
  progress: number;
  error: string | null;
  elapsed_s: number;
  eta_s: number | null;
}

export interface PerFrameMetric {
  frame: string;
  s_i: number | null;
  inlier_ratio: number | null;
  abs_rel: number | null;
  rmse: number | null;
  n_points: number;
  residual_spread: number | null;
  parallax_deg: number | null;
}

export interface ResultFiles {
  pointcloud: string;
  cameras: string;
  depth_images: string[];
  frames: string[];
  gs_media?: string[];
}

export interface ConfidenceFactor {
  value: number;
  score: number;
  explanation: string;
}

export interface ConfidenceBreakdownData {
  scale_variation: ConfidenceFactor;
  mean_inlier_ratio: ConfidenceFactor;
  matched_points: ConfidenceFactor;
  parallax: ConfidenceFactor;
}

export interface JobResultResponse {
  job_id: string;
  global_scale: number;
  rel_uncertainty: number;
  confidence: number;
  flag: ConfidenceFlag;
  explanation: string;
  is_demo?: boolean;
  confidence_breakdown?: ConfidenceBreakdownData;
  per_frame: PerFrameMetric[];
  files: ResultFiles;
}

export interface MeasureRequest {
  p1: [number, number, number];
  p2: [number, number, number];
}

export interface MeasureResponse {
  distance_m: number;
  error_m: number;
  error_pct: number;
  flag: ConfidenceFlag;
  warning: string | null;
}
