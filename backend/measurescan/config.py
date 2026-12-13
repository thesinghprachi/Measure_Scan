"""Configuration for MeasureScan."""

from __future__ import annotations

import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path

DEV_MAX_FRAMES = 30
PROD_MAX_FRAMES = 100
SIFT_MAX_IMAGE_SIZE = 1280
SIFT_MAX_NUM_FEATURES = 4000


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def detect_dev_mode() -> bool:
    """Return True when DEV_MODE is enabled (defaults to True during pytest runs)."""
    for env_key in ("DEV_MODE", "MEASURESCAN_DEV_MODE"):
        env_val = os.environ.get(env_key)
        if env_val is not None:
            return env_val.strip().lower() in {"1", "true", "yes", "on"}
    return "pytest" in sys.modules or os.environ.get("PYTEST_CURRENT_TEST") is not None


def detect_cuda_available() -> bool:
    """CPU-only configuration: always returns False unless explicitly overridden."""
    env_override = os.environ.get("MEASURESCAN_USE_GPU")
    if env_override is not None:
        return env_override.strip().lower() in {"1", "true", "yes", "on"}
    return False


def resolve_colmap_binary(explicit: str | Path | None = None) -> Path | None:
    """Locate the COLMAP executable from explicit arg, COLMAP_BIN env var, PATH, or known install."""
    if explicit is not None:
        explicit_path = Path(explicit)
        return explicit_path if explicit_path.is_file() else None

    candidates: list[Path] = []
    for env_key in ("COLMAP_BIN", "MEASURESCAN_COLMAP_BIN"):
        env_bin = os.environ.get(env_key)
        if env_bin:
            candidates.append(Path(env_bin))
    which_bin = shutil.which("colmap")
    if which_bin:
        candidates.append(Path(which_bin))

    # Known local Windows installation path documented in CONTEXT.md.
    candidates.extend(
        [
            Path(r"C:\Users\singh\Downloads\colmap-x64-windows-cuda\bin\colmap.exe"),
            Path(r"C:\Program Files\COLMAP\bin\colmap.exe"),
            Path("/usr/local/bin/colmap"),
            Path("/usr/bin/colmap"),
        ]
    )

    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


@dataclass
class Settings:
    """Runtime settings for frame extraction, SfM, and workspace paths."""

    repo_root: Path = field(default_factory=_default_repo_root)
    data_dir: Path = field(init=False)
    samples_dir: Path = field(init=False)
    jobs_dir: Path = field(init=False)
    demo_dir: Path = field(init=False)

    colmap_bin: Path | None = field(default_factory=resolve_colmap_binary)
    dev_mode: bool = field(default_factory=detect_dev_mode)
    use_gpu: bool = False

    # Frame extraction defaults (max_image_size=1280; DEV_MODE caps at 30, PROD max 100).
    max_image_size: int = SIFT_MAX_IMAGE_SIZE
    dev_max_frames: int = DEV_MAX_FRAMES
    prod_max_frames: int = PROD_MAX_FRAMES
    target_frames_min: int = 50
    target_frames_max: int = 100
    max_frames: int = PROD_MAX_FRAMES
    blur_threshold: float = 40.0
    min_motion_px: float = 6.0
    jpeg_quality: int = 92

    # COLMAP CPU-only SIFT defaults.
    colmap_camera_model: str = "SIMPLE_RADIAL"
    colmap_single_camera: bool = True
    sift_max_image_size: int = SIFT_MAX_IMAGE_SIZE
    sift_max_num_features: int = SIFT_MAX_NUM_FEATURES
    colmap_overlap: int = 20
    colmap_loop_detection: bool = False
    colmap_num_threads: int = -1
    colmap_timeout_sec: int = 900

    # Reconstruction quality gates.
    min_registration_ratio: float = 0.70
    min_points3d: int = 500

    # Depth inference defaults (CPU-friendly Depth Anything V2 Metric Small).
    depth_model_id: str = "depth-anything/Depth-Anything-V2-Metric-Indoor-Small-hf"
    depth_infer_max_size: int = 518
    depth_min_meters: float = 0.05
    depth_max_meters: float = 100.0

    # Per-frame and global scale alignment thresholds.
    scale_min_points_per_frame: int = 10
    scale_ransac_min_points: int = 15
    scale_ransac_iters: int = 64
    scale_inlier_rel_tol: float = 0.20
    scale_min_colmap_depth: float = 1e-3
    scale_huber_delta: float = 0.15
    scale_huber_iters: int = 10
    scale_min_valid_frames: int = 3

    # Confidence scoring weights & trust-flag thresholds (0-100).
    confidence_high_min: float = 75.0
    confidence_medium_min: float = 45.0
    confidence_target_spread: float = 0.25
    confidence_target_inlier_ratio: float = 0.75
    confidence_target_points_per_frame: float = 40.0
    confidence_target_parallax_deg: float = 5.0
    confidence_min_frames_for_high: int = 10
    confidence_min_inlier_for_high: float = 0.50
    confidence_weight_spread: float = 0.35
    confidence_weight_inliers: float = 0.30
    confidence_weight_points: float = 0.20
    confidence_weight_parallax: float = 0.15

    # API upload & long-running job limits.
    max_upload_bytes: int = 500 * 1024 * 1024  # 500 MB
    max_video_duration_sec: float = 40.0
    job_timeout_sec: int = 1800  # 30 minutes
    uncertainty_k_neighbors: int = 8

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root)
        self.data_dir = Path(os.environ.get("MEASURESCAN_DATA_DIR", self.repo_root / "data"))
        self.samples_dir = self.data_dir / "samples"
        self.jobs_dir = self.data_dir / "jobs"
        self.demo_dir = Path(os.environ.get("MEASURESCAN_DEMO_DIR", self.data_dir / "demo"))
        if self.colmap_bin is not None:
            self.colmap_bin = Path(self.colmap_bin)
        if self.dev_mode:
            self.max_frames = min(self.max_frames, self.dev_max_frames)
            self.target_frames_min = 20
            self.target_frames_max = self.dev_max_frames
        else:
            self.max_frames = min(self.max_frames, self.prod_max_frames)
            self.target_frames_min = 50
            self.target_frames_max = self.prod_max_frames


def get_settings() -> Settings:
    """Build a fresh Settings instance reflecting current environment variables."""
    return Settings()
