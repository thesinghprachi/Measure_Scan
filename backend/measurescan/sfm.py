"""COLMAP Structure-from-Motion runner with plain-language diagnostics."""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .colmap_io import SparseModel, read_model
from .config import get_settings, resolve_colmap_binary


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


class SfMError(RuntimeError):
    """Plain-language error raised when COLMAP Structure-from-Motion fails."""


@dataclass
class SfMResult:
    """Outputs and summary metrics from a COLMAP sparse reconstruction."""

    workspace_dir: Path
    database_path: Path
    sparse_dir: Path
    model_dir: Path
    num_input_images: int
    num_registered_images: int
    registration_ratio: float
    num_points3d: int
    model: SparseModel
    logs: dict[str, str] = field(default_factory=dict)
    log_file: Path | None = None


def _colmap_env(colmap_bin: Path) -> dict[str, str]:
    """Build subprocess environment so COLMAP finds its bundled DLLs and Qt plugins."""
    env = os.environ.copy()
    bin_dir = str(colmap_bin.parent)
    env["PATH"] = f"{bin_dir}{os.pathsep}{env.get('PATH', '')}"
    plugins_dir = colmap_bin.parent.parent / "plugins"
    if plugins_dir.is_dir():
        existing_qt = env.get("QT_PLUGIN_PATH", "")
        env["QT_PLUGIN_PATH"] = (
            f"{plugins_dir}{os.pathsep}{existing_qt}" if existing_qt else str(plugins_dir)
        )
    return env


@lru_cache(maxsize=8)
def _uses_colmap4_feature_flags(colmap_bin_str: str) -> bool:
    """Detect whether COLMAP uses v4 FeatureExtraction/FeatureMatching option namespaces."""
    colmap_bin = Path(colmap_bin_str)
    try:
        proc = subprocess.run(
            [str(colmap_bin), "feature_extractor", "--help"],
            env=_colmap_env(colmap_bin),
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        help_text = (proc.stdout or "") + (proc.stderr or "")
        return "--FeatureExtraction.use_gpu" in help_text
    except Exception:
        return False


def _run_colmap_step(
    colmap_bin: Path,
    args: list[str],
    step_name: str,
    env: dict[str, str],
    timeout_sec: int,
    log_file: Path | None = None,
) -> str:
    cmd = [str(colmap_bin), *args]
    collected: list[str] = []
    timed_out = False

    def _on_timeout(proc: subprocess.Popen[str]) -> None:
        nonlocal timed_out
        timed_out = True
        try:
            proc.kill()
        except OSError:
            pass

    try:
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except OSError as exc:
        raise SfMError(
            f"Could not launch COLMAP ({colmap_bin}) during {step_name}: {exc}"
        ) from exc

    timer = threading.Timer(timeout_sec, _on_timeout, args=(proc,))
    timer.start()
    try:
        log_handle = open(log_file, "a", encoding="utf-8") if log_file is not None else None
        try:
            if log_handle is not None:
                log_handle.write(f"=== {step_name}: {' '.join(cmd)} ===\n")
                log_handle.flush()
            assert proc.stdout is not None
            for line in proc.stdout:
                collected.append(line)
                if log_handle is not None:
                    log_handle.write(line)
                    log_handle.flush()
        finally:
            if log_handle is not None:
                log_handle.close()
        returncode = proc.wait()
    finally:
        timer.cancel()

    if timed_out:
        raise SfMError(
            f"3D reconstruction timed out during {step_name} after {timeout_sec}s; "
            "try using fewer frames or a shorter video."
        )

    combined_log = "".join(collected)
    if returncode != 0:
        tail = "\n".join(combined_log.strip().splitlines()[-12:])
        raise SfMError(
            f"COLMAP failed during {step_name} (exit code {returncode}). "
            f"Details:\n{tail}"
        )
    return combined_log


def _pick_largest_model(sparse_dir: Path) -> tuple[Path, SparseModel]:
    candidates = [p for p in sorted(sparse_dir.iterdir()) if p.is_dir()]
    best_dir: Path | None = None
    best_model: SparseModel | None = None
    best_key = (-1, -1)

    for candidate in candidates:
        try:
            model = read_model(candidate)
        except (FileNotFoundError, EOFError, ValueError):
            continue
        key = (len(model.images), len(model.points3d))
        if key > best_key:
            best_key = key
            best_dir = candidate
            best_model = model

    if best_dir is None or best_model is None:
        raise SfMError(
            "Not enough overlapping frames; COLMAP could not initialize a 3D model. "
            "Try moving the camera more slowly and keeping steady overlap between frames."
        )
    return best_dir, best_model


def run_colmap(
    frames_dir: Path | str,
    workdir: Path | str,
    colmap_bin: Path | str | None = None,
    *,
    use_gpu: bool | None = None,
    camera_model: str | None = None,
    single_camera: bool | None = None,
    max_image_size: int | None = None,
    overlap: int | None = None,
    loop_detection: bool | None = None,
    num_threads: int | None = None,
    min_registration_ratio: float | None = None,
    min_points3d: int | None = None,
    timeout_sec: int | None = None,
) -> SfMResult:
    """Run COLMAP feature extraction, sequential matching, and sparse mapping."""
    settings = get_settings()
    frames_p = Path(frames_dir)
    work_p = Path(workdir)

    if not frames_p.is_dir():
        raise SfMError(f"Keyframes directory not found: {frames_p}")

    image_files = [
        p for p in sorted(frames_p.iterdir()) if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    num_input = len(image_files)
    if num_input < 3:
        raise SfMError(
            f"Need at least 3 sharp frames for 3D reconstruction, but found {num_input}. "
            "Try recording a slightly longer or sharper video."
        )

    resolved_bin = resolve_colmap_binary(colmap_bin) if colmap_bin is not None else settings.colmap_bin
    if resolved_bin is None or not resolved_bin.is_file():
        raise SfMError(
            "COLMAP executable was not found. Install COLMAP or set the COLMAP_BIN environment variable."
        )

    eff_gpu = settings.use_gpu if use_gpu is None else bool(use_gpu)
    gpu_flag = "1" if eff_gpu else "0"
    eff_model = camera_model or settings.colmap_camera_model
    eff_single_cam = "1" if (settings.colmap_single_camera if single_camera is None else single_camera) else "0"
    eff_max_img = settings.sift_max_image_size if max_image_size is None else int(max_image_size)
    eff_max_features = settings.sift_max_num_features
    eff_overlap = settings.colmap_overlap if overlap is None else int(overlap)
    eff_loop = "1" if (settings.colmap_loop_detection if loop_detection is None else loop_detection) else "0"
    eff_threads = settings.colmap_num_threads if num_threads is None else int(num_threads)
    eff_min_ratio = (
        settings.min_registration_ratio if min_registration_ratio is None else float(min_registration_ratio)
    )
    eff_min_pts = settings.min_points3d if min_points3d is None else int(min_points3d)
    eff_timeout = settings.colmap_timeout_sec if timeout_sec is None else int(timeout_sec)

    work_p.mkdir(parents=True, exist_ok=True)
    db_path = work_p / "database.db"
    if db_path.exists():
        db_path.unlink()
    sparse_dir = work_p / "sparse"
    if sparse_dir.exists():
        shutil.rmtree(sparse_dir)
    sparse_dir.mkdir(parents=True, exist_ok=True)
    log_path = work_p / "colmap.log"
    if log_path.exists():
        log_path.unlink()

    env = _colmap_env(resolved_bin)
    logs: dict[str, str] = {}
    v4_flags = _uses_colmap4_feature_flags(str(resolved_bin))
    extract_prefix = "FeatureExtraction" if v4_flags else "SiftExtraction"
    match_prefix = "FeatureMatching" if v4_flags else "SiftMatching"

    logs["feature_extractor"] = _run_colmap_step(
        resolved_bin,
        [
            "feature_extractor",
            "--database_path",
            str(db_path),
            "--image_path",
            str(frames_p),
            "--ImageReader.camera_model",
            eff_model,
            "--ImageReader.single_camera",
            eff_single_cam,
            f"--{extract_prefix}.use_gpu",
            gpu_flag,
            f"--{extract_prefix}.max_image_size",
            str(eff_max_img),
            "--SiftExtraction.max_num_features",
            str(eff_max_features),
            f"--{extract_prefix}.num_threads",
            str(eff_threads),
        ],
        "feature extraction",
        env,
        eff_timeout,
        log_file=log_path,
    )

    logs["sequential_matcher"] = _run_colmap_step(
        resolved_bin,
        [
            "sequential_matcher",
            "--database_path",
            str(db_path),
            f"--{match_prefix}.use_gpu",
            gpu_flag,
            f"--{match_prefix}.guided_matching",
            "1",
            f"--{match_prefix}.num_threads",
            str(eff_threads),
            "--SequentialMatching.overlap",
            str(eff_overlap),
            "--SequentialMatching.quadratic_overlap",
            "1",
            "--SequentialMatching.loop_detection",
            eff_loop,
        ],
        "sequential feature matching",
        env,
        eff_timeout,
        log_file=log_path,
    )

    logs["mapper"] = _run_colmap_step(
        resolved_bin,
        [
            "mapper",
            "--database_path",
            str(db_path),
            "--image_path",
            str(frames_p),
            "--output_path",
            str(sparse_dir),
            "--Mapper.ba_use_gpu",
            gpu_flag,
            "--Mapper.num_threads",
            str(eff_threads),
        ],
        "sparse mapping",
        env,
        eff_timeout,
        log_file=log_path,
    )

    model_dir, model = _pick_largest_model(sparse_dir)
    num_reg = len(model.images)
    reg_ratio = num_reg / float(num_input)
    num_pts = len(model.points3d)

    if reg_ratio < eff_min_ratio:
        raise SfMError(
            f"Not enough overlapping frames: only {num_reg} of {num_input} frames "
            f"({reg_ratio:.0%}) aligned in 3D (need at least {eff_min_ratio:.0%}). "
            "Try moving the camera more slowly and keeping steady overlap between frames."
        )

    if num_pts < eff_min_pts:
        raise SfMError(
            f"3D reconstruction produced too few points ({num_pts} < {eff_min_pts}). "
            "Try scanning areas with richer visual texture and avoid plain featureless walls."
        )

    return SfMResult(
        workspace_dir=work_p,
        database_path=db_path,
        sparse_dir=sparse_dir,
        model_dir=model_dir,
        num_input_images=num_input,
        num_registered_images=num_reg,
        registration_ratio=reg_ratio,
        num_points3d=num_pts,
        model=model,
        logs=logs,
        log_file=log_path,
    )
