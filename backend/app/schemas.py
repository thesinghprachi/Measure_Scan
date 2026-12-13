"""Pydantic request and response schemas for the MeasureScan FastAPI backend."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator


JobStage = Literal[
    "queued",
    "extracting",
    "colmap",
    "depth",
    "scaling",
    "done",
    "failed",
]


class UploadResponse(BaseModel):
    job_id: str


class JobStatusResponse(BaseModel):
    job_id: str
    stage: JobStage
    progress: float = Field(ge=0.0, le=1.0)
    error: str | None = None
    elapsed_s: float = Field(ge=0.0)
    eta_s: float | None = None


class PerFrameMetric(BaseModel):
    frame: str
    s_i: float | None = None
    inlier_ratio: float | None = None
    abs_rel: float | None = None
    rmse: float | None = None
    n_points: int
    residual_spread: float | None = None
    parallax_deg: float | None = None


class ResultFiles(BaseModel):
    pointcloud: str
    cameras: str
    depth_images: list[str]
    frames: list[str]
    gs_media: list[str] = Field(default_factory=list)


class ConfidenceFactorSchema(BaseModel):
    value: float
    score: float = Field(ge=0.0, le=1.0)
    explanation: str


class ConfidenceBreakdownSchema(BaseModel):
    scale_variation: ConfidenceFactorSchema
    mean_inlier_ratio: ConfidenceFactorSchema
    matched_points: ConfidenceFactorSchema
    parallax: ConfidenceFactorSchema


class JobResultResponse(BaseModel):
    job_id: str
    global_scale: float
    rel_uncertainty: float
    confidence: float
    flag: Literal["High", "Medium", "Low"]
    explanation: str
    is_demo: bool = False
    confidence_breakdown: ConfidenceBreakdownSchema
    per_frame: list[PerFrameMetric]
    files: ResultFiles


class MeasureRequest(BaseModel):
    p1: list[float] = Field(..., min_length=3, max_length=3)
    p2: list[float] = Field(..., min_length=3, max_length=3)

    @field_validator("p1", "p2")
    @classmethod
    def _validate_finite_xyz(cls, coords: list[float]) -> list[float]:
        import math

        if len(coords) != 3 or any(not math.isfinite(float(v)) for v in coords):
            raise ValueError("Point coordinates must be 3 finite numbers [x, y, z].")
        return [float(v) for v in coords]


class MeasureResponse(BaseModel):
    distance_m: float
    error_m: float
    error_pct: float
    flag: Literal["High", "Medium", "Low"]
    warning: str | None = None
