"""End-to-end MeasureScan processing pipeline."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Callable

import numpy as np

from .config import Settings, get_settings
from .depth import run_depth
from .frames import extract_keyframes
from .metrics import write_metrics_json
from .pointcloud import export_cameras_json, write_metric_ply
from .scale import (
    FrameScale,
    compute_frame_parallax,
    frame_scale,
    global_scale,
    sfm_only,
    single_global_fit,
)
from .sfm import SfMError, run_colmap


class PipelineError(RuntimeError):
    """Plain-language error raised when any pipeline stage fails."""


def _notify(progress_cb: Callable[[str, float], None] | None, stage: str, fraction: float) -> None:
    if progress_cb is not None:
        progress_cb(stage, float(min(1.0, max(0.0, fraction))))


def run_pipeline(
    video_path: Path | str,
    job_dir: Path | str,
    progress_cb: Callable[[str, float], None] | None = None,
    *,
    settings: Settings | None = None,
) -> dict:
    """Run the full MeasureScan pipeline from phone video to metric PLY + metrics.json."""
    cfg = settings or get_settings()
    video_p = Path(video_path)
    job_p = Path(job_dir)
    job_p.mkdir(parents=True, exist_ok=True)

    frames_dir = job_p / "frames"
    depth_dir = job_p / "depth"
    ply_path = job_p / "pointcloud.ply"
    cameras_path = job_p / "cameras.json"
    metrics_path = job_p / "metrics.json"
    timings_path = job_p / "timings.json"

    timings: dict[str, float] = {}
    t_pipeline_start = time.perf_counter()

    # 1. Frame extraction
    try:
        _notify(progress_cb, "extracting", 0.0)
        t0 = time.perf_counter()
        frames = extract_keyframes(video_p, frames_dir)
        timings["extracting"] = round(time.perf_counter() - t0, 3)
        _notify(progress_cb, "extracting", 1.0)
    except Exception as exc:
        raise PipelineError(f"Frame extraction failed: {exc}") from exc

    # 2. COLMAP Structure-from-Motion
    try:
        _notify(progress_cb, "colmap", 0.0)
        t0 = time.perf_counter()
        sfm_result = run_colmap(frames_dir, job_p)
        timings["colmap"] = round(time.perf_counter() - t0, 3)
        _notify(progress_cb, "colmap", 1.0)
    except SfMError as exc:
        raise PipelineError(str(exc)) from exc
    except Exception as exc:
        raise PipelineError(f"3D reconstruction failed unexpectedly: {exc}") from exc

    # 3. Monocular ViT metric depth
    try:
        _notify(progress_cb, "depth", 0.0)
        t0 = time.perf_counter()

        def _depth_progress(done_count: int, total_count: int) -> None:
            frac = done_count / float(max(total_count, 1))
            _notify(progress_cb, "depth", frac)

        depth_results = run_depth(
            frames,
            depth_dir,
            device="auto",
            progress_cb=_depth_progress,
            settings=cfg,
        )
        timings["depth"] = round(time.perf_counter() - t0, 3)
        _notify(progress_cb, "depth", 1.0)
    except Exception as exc:
        raise PipelineError(
            f"Depth estimation failed: {exc}. Ensure the depth model weights are reachable or cached."
        ) from exc

    # 4. Per-frame & global uncertainty-aware scale alignment + exports
    try:
        _notify(progress_cb, "scaling", 0.0)
        t0 = time.perf_counter()

        depth_by_name = {dr.frame_path.name: dr for dr in depth_results}
        parallax_by_name = compute_frame_parallax(sfm_result.model)

        frame_scales: list[FrameScale] = []
        registered_poses = sorted(sfm_result.model.images.values(), key=lambda p: p.name)
        for pose in registered_poses:
            dr = depth_by_name.get(pose.name)
            if dr is None or not dr.npy_path.is_file():
                continue
            depth_map = np.load(dr.npy_path)
            cam = sfm_result.model.cameras[pose.camera_id]
            fs = frame_scale(
                sfm_result.model.points3d,
                cam,
                pose,
                depth_map,
                parallax_deg=parallax_by_name.get(pose.name, 0.0),
                settings=cfg,
            )
            frame_scales.append(fs)

        if not frame_scales:
            raise PipelineError(
                "Could not align scale because none of the registered COLMAP frames matched depth maps."
            )

        global_res = global_scale(frame_scales, parallax_by_name, settings=cfg)
        baseline_single = single_global_fit(frame_scales)
        baseline_sfm = sfm_only()

        pts_xyz = sfm_result.model.points_xyz()
        pts_rgb = sfm_result.model.points_rgb()
        write_metric_ply(pts_xyz, pts_rgb, global_res.s_star, ply_path)
        export_cameras_json(
            sfm_result.model,
            global_res.s_star,
            cameras_path,
            frame_scales=frame_scales,
        )
        metrics_payload = write_metrics_json(
            global_res,
            frame_scales,
            metrics_path,
            baseline_sfm_only=baseline_sfm,
            baseline_single_global=baseline_single,
        )

        timings["scaling"] = round(time.perf_counter() - t0, 3)
        timings["total"] = round(time.perf_counter() - t_pipeline_start, 3)
        timings_path.write_text(json.dumps(timings, indent=2), encoding="utf-8")
        _notify(progress_cb, "scaling", 1.0)
    except PipelineError:
        raise
    except Exception as exc:
        raise PipelineError(f"Scale alignment and metric export failed: {exc}") from exc

    _notify(progress_cb, "done", 1.0)
    return {
        "job_dir": str(job_p),
        "num_frames": len(frames),
        "num_registered_frames": sfm_result.num_registered_images,
        "num_points3d": sfm_result.num_points3d,
        "metrics": metrics_payload,
        "timings": timings,
        "outputs": {
            "frames_dir": str(frames_dir),
            "sparse_dir": str(sfm_result.sparse_dir),
            "depth_dir": str(depth_dir),
            "pointcloud_ply": str(ply_path),
            "cameras_json": str(cameras_path),
            "metrics_json": str(metrics_path),
            "timings_json": str(timings_path),
        },
    }
