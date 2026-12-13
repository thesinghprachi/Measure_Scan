"""Configuration for MeasureScan."""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[2]


def detect_cuda_available() -> bool:
    """Return True when an NVIDIA CUDA GPU is usable on this host."""
    env_override = os.environ.get("MEASURESCAN_USE_GPU")
    if env_override is not None:
        return env_override.strip().lower() in {"1", "true", "yes", "on"}

    if shutil.which("nvidia-smi"):
        try:
            proc = subprocess.run(
                ["nvidia-smi", "-L"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0 and "GPU " in proc.stdout:
                return True
        except OSError:
            pass

    try:
        import torch  # type: ignore

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def resolve_colmap_binary(explicit: str | Path | None = None) -> Path | None:
    """Locate the COLMAP executable from an explicit path, env var, PATH, or known install."""
    candidates: list[Path] = []
    if explicit is not None:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("MEASURESCAN_COLMAP_BIN")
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

    colmap_bin: Path | None = field(default_factory=resolve_colmap_binary)
    use_gpu: bool = field(default_factory=detect_cuda_available)

    # Frame extraction defaults (max_image_size reused from C:\FINAL_YEAR_PROJECT\resize_images.py).
    max_image_size: int = 1024
    target_frames_min: int = 50
    target_frames_max: int = 100
    max_frames: int = 100
    blur_threshold: float = 40.0
    min_motion_px: float = 6.0
    jpeg_quality: int = 92

    # COLMAP defaults.
    colmap_camera_model: str = "SIMPLE_RADIAL"
    colmap_single_camera: bool = True
    colmap_overlap: int = 20
    colmap_loop_detection: bool = False
    colmap_num_threads: int = -1
    colmap_timeout_sec: int = 900

    # Reconstruction quality gates.
    min_registration_ratio: float = 0.70
    min_points3d: int = 500

    def __post_init__(self) -> None:
        self.repo_root = Path(self.repo_root)
        self.data_dir = Path(os.environ.get("MEASURESCAN_DATA_DIR", self.repo_root / "data"))
        self.samples_dir = self.data_dir / "samples"
        self.jobs_dir = self.data_dir / "jobs"
        if self.colmap_bin is not None:
            self.colmap_bin = Path(self.colmap_bin)


def get_settings() -> Settings:
    """Build a fresh Settings instance reflecting current environment variables."""
    return Settings()
