"""Unit and integration tests for depth, scale alignment, point cloud export, and pipeline."""

from __future__ import annotations

import json
import struct
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from measurescan.colmap_io import Camera, ImagePose, Point3D, SparseModel
from measurescan.config import get_settings
from measurescan.depth import run_depth
from measurescan.metrics import write_metrics_json
from measurescan.pipeline import PipelineError, run_pipeline
from measurescan.pointcloud import export_cameras_json, write_metric_ply
from measurescan.scale import (
    FrameScale,
    frame_scale,
    global_scale,
    sfm_only,
    single_global_fit,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = REPO_ROOT / "data" / "samples" / "sample.mp4"


def _make_synthetic_camera_and_pose(width: int = 640, height: int = 480) -> tuple[Camera, ImagePose]:
    cam = Camera(
        id=1,
        model="PINHOLE",
        width=width,
        height=height,
        params=np.array([500.0, 500.0, width / 2.0, height / 2.0], dtype=np.float64),
    )
    pose = ImagePose(
        id=1,
        qvec=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        tvec=np.array([0.0, 0.0, 0.0], dtype=np.float64),
        camera_id=1,
        name="0001.jpg",
        xys=np.empty((0, 2), dtype=np.float64),
        point3D_ids=np.empty((0,), dtype=np.int64),
    )
    return cam, pose


def test_frame_scale_recovers_true_scale_with_outliers_and_downscaled_depth() -> None:
    rng = np.random.default_rng(123)
    true_s = 2.5
    cam, pose = _make_synthetic_camera_and_pose(640, 480)

    # Create 80 visible points guaranteed inside frustum + 10 behind camera + 10 out of frustum.
    xs = rng.uniform(-1.0, 1.0, size=80)
    ys = rng.uniform(-0.8, 0.8, size=80)
    zs = rng.uniform(2.5, 6.0, size=80)
    pts_visible = np.column_stack([xs, ys, zs])
    pts_behind = np.column_stack([rng.uniform(-1, 1, 10), rng.uniform(-1, 1, 10), -rng.uniform(1, 3, 10)])
    pts_outside = np.column_stack([rng.uniform(10, 20, 10), rng.uniform(10, 20, 10), rng.uniform(2, 4, 10)])
    all_pts = np.vstack([pts_visible, pts_behind, pts_outside])

    # Downscaled depth map (half resolution: 240x320) with smooth true depth field:
    # Actually encode exact per-pixel true depth for projected visible pixels, with 20% outliers + 2% noise.
    depth_map = np.full((240, 320), 10.0, dtype=np.float32)
    K = cam.K
    for idx, p in enumerate(pts_visible):
        u = int(round((K[0, 0] * (p[0] / p[2]) + K[0, 2]) * 0.5))
        v = int(round((K[1, 1] * (p[1] / p[2]) + K[1, 2]) * 0.5))
        if 0 <= u < 320 and 0 <= v < 240:
            val = p[2] * true_s * (1.0 + rng.normal(0.0, 0.02))
            if idx < 16:  # 20% strong outliers
                val *= 3.8 if idx % 2 == 0 else 0.25
            # Stamp small 3x3 patch so bilinear sampling hits the local depth cleanly.
            depth_map[max(0, v - 1) : min(240, v + 2), max(0, u - 1) : min(320, u + 2)] = val

    fs = frame_scale(all_pts, cam, pose, depth_map)
    assert fs.n_points == 80
    assert abs(fs.s_i - true_s) / true_s < 0.05
    assert 0.70 <= fs.inlier_ratio <= 0.88


def test_global_scale_robust_recovery_and_confidence_flags() -> None:
    rng = np.random.default_rng(99)
    true_s = 2.5

    # Clean case: 12 frames, 20% outlier frames, small noise on inlier frames.
    clean_frames: list[FrameScale] = []
    parallax_clean: dict[str, float] = {}
    for i in range(12):
        name = f"{i + 1:04d}.jpg"
        if i in (2, 9):
            s_i = 7.5 if i == 2 else 0.4
            inlier_r = 0.25
            n_pts = 15
            parallax_clean[name] = 1.0
        else:
            s_i = true_s * float(1.0 + rng.normal(0.0, 0.02))
            inlier_r = 0.85
            n_pts = 50
            parallax_clean[name] = 7.0
        clean_frames.append(
            FrameScale(
                s_i=s_i,
                inlier_ratio=inlier_r,
                residual_spread=0.03,
                n_points=n_pts,
                frame_name=name,
                parallax_deg=parallax_clean[name],
                ratios=np.full(n_pts, s_i, dtype=np.float64),
            )
        )

    gs_clean = global_scale(clean_frames, parallax_clean)
    assert abs(gs_clean.s_star - true_s) / true_s < 0.05
    assert gs_clean.flag == "High"
    assert gs_clean.confidence_score >= 75.0
    assert gs_clean.breakdown is not None
    for factor in (
        gs_clean.breakdown.scale_variation,
        gs_clean.breakdown.mean_inlier_ratio,
        gs_clean.breakdown.matched_points,
        gs_clean.breakdown.parallax,
    ):
        assert 0.0 <= factor.score <= 1.0
        assert len(factor.explanation) > 5
    assert gs_clean.breakdown.mean_inlier_ratio.score >= 0.75
    assert sfm_only() == 1.0
    assert abs(single_global_fit(clean_frames) - true_s) / true_s < 0.08

    # Medium case: moderate point count / parallax / spread -> Medium flag (45..74.9).
    medium_frames = [
        FrameScale(
            s_i=true_s * (1.0 + (0.08 if idx % 2 == 0 else -0.08)),
            inlier_ratio=0.55,
            residual_spread=0.12,
            n_points=22,
            frame_name=f"{idx + 1:04d}.jpg",
            parallax_deg=3.0,
        )
        for idx in range(8)
    ]
    gs_med = global_scale(medium_frames, {f.frame_name: 3.0 for f in medium_frames})
    assert gs_med.flag == "Medium"
    assert 45.0 <= gs_med.confidence_score < 75.0
    assert gs_med.breakdown is not None
    for factor in (
        gs_med.breakdown.scale_variation,
        gs_med.breakdown.mean_inlier_ratio,
        gs_med.breakdown.matched_points,
        gs_med.breakdown.parallax,
    ):
        assert 0.0 <= factor.score <= 1.0

    # Noisy / low-inlier case -> Low confidence flag.
    noisy_frames = [
        FrameScale(
            s_i=true_s * mult,
            inlier_ratio=0.20,
            residual_spread=0.45,
            n_points=8,
            frame_name=f"{idx + 1:04d}.jpg",
            parallax_deg=0.8,
        )
        for idx, mult in enumerate([0.5, 1.8, 0.7, 2.3, 1.1])
    ]
    gs_noisy = global_scale(noisy_frames, {f.frame_name: 0.8 for f in noisy_frames})
    assert gs_noisy.flag == "Low"
    assert gs_noisy.confidence_score < 45.0
    assert gs_noisy.breakdown is not None
    for factor in (
        gs_noisy.breakdown.scale_variation,
        gs_noisy.breakdown.mean_inlier_ratio,
        gs_noisy.breakdown.matched_points,
        gs_noisy.breakdown.parallax,
    ):
        assert 0.0 <= factor.score <= 1.0
    assert gs_noisy.breakdown.mean_inlier_ratio.score < 0.40


def test_pointcloud_cameras_and_metrics_export(tmp_path: Path) -> None:
    cam, pose = _make_synthetic_camera_and_pose()
    pts = np.array([[1.0, 2.0, 3.0], [-1.0, 0.5, 4.0]], dtype=np.float64)
    cols = np.array([[255, 10, 20], [0, 128, 255]], dtype=np.uint8)
    s_star = 2.5

    ply_path = write_metric_ply(pts, cols, s_star, tmp_path / "pointcloud.ply")
    raw = ply_path.read_bytes()
    header_end = raw.index(b"end_header\n") + len(b"end_header\n")
    body = raw[header_end:]
    assert len(body) == 2 * 15  # 3 floats (12B) + 3 uint8 (3B)
    x0, y0, z0, r0, g0, b0 = struct.unpack("<fffBBB", body[:15])
    assert np.allclose([x0, y0, z0], [2.5, 5.0, 7.5])
    assert (r0, g0, b0) == (255, 10, 20)

    model = SparseModel(
        cameras={1: cam},
        images={1: pose},
        points3d={
            1: Point3D(
                id=1,
                xyz=pts[0],
                rgb=cols[0],
                error=0.2,
                image_ids=np.array([1], dtype=np.int64),
                point2D_idxs=np.array([0], dtype=np.int64),
            )
        },
    )
    cam_path = export_cameras_json(model, s_star, tmp_path / "cameras.json")
    cam_data = json.loads(cam_path.read_text(encoding="utf-8"))
    assert cam_data["scale_s_star"] == pytest.approx(2.5)
    assert cam_data["num_cameras"] == 1

    fs = [FrameScale(s_i=2.5, inlier_ratio=0.9, residual_spread=0.02, n_points=45, frame_name="0001.jpg", abs_rel=0.04, rmse=0.12, parallax_deg=6.0)]
    gs = global_scale(fs, {"0001.jpg": 6.0})
    m_payload = write_metrics_json(gs, fs, tmp_path / "metrics.json")
    assert m_payload["global_scale"] == pytest.approx(2.5)
    assert len(m_payload["per_frame"]) == 1
    assert m_payload["per_frame"][0]["abs_rel"] == pytest.approx(0.04)


def test_run_depth_resume_skips_cached_npy(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    depth_dir = tmp_path / "depth"
    frames_dir.mkdir()
    depth_dir.mkdir()

    frame_path = frames_dir / "0001.jpg"
    cv2.imwrite(str(frame_path), np.zeros((64, 64, 3), dtype=np.uint8))
    np.save(depth_dir / "depth_0001.npy", np.full((64, 64), 2.0, dtype=np.float32))

    seen: list[tuple[int, int]] = []
    results = run_depth(
        [frame_path],
        depth_dir,
        device="cpu",
        progress_cb=lambda done, total: seen.append((done, total)),
    )
    assert len(results) == 1
    assert results[0].skipped is True
    assert results[0].png_path.is_file()
    assert seen == [(1, 1)]


def test_run_pipeline_wraps_missing_video_in_pipeline_error(tmp_path: Path) -> None:
    with pytest.raises(PipelineError, match="Frame extraction failed"):
        run_pipeline(tmp_path / "does_not_exist.mp4", tmp_path / "job")


@pytest.mark.slow
def test_run_pipeline_end_to_end_sample_video(tmp_path: Path) -> None:
    assert SAMPLE_VIDEO.is_file(), f"Missing sample video at {SAMPLE_VIDEO}"
    settings = get_settings()
    assert settings.dev_mode is True

    events: list[tuple[str, float]] = []
    t0 = time.perf_counter()
    summary = run_pipeline(
        SAMPLE_VIDEO,
        tmp_path / "sample_job",
        progress_cb=lambda stage, frac: events.append((stage, frac)),
    )
    total_elapsed = time.perf_counter() - t0
    print(f"\n[PIPELINE CPU] total={total_elapsed:.2f}s | timings={summary['timings']}")

    job_dir = Path(summary["job_dir"])
    assert (job_dir / "frames").is_dir()
    assert (job_dir / "sparse").is_dir()
    assert (job_dir / "depth").is_dir()
    assert (job_dir / "pointcloud.ply").is_file()
    assert (job_dir / "cameras.json").is_file()
    assert (job_dir / "metrics.json").is_file()
    assert (job_dir / "timings.json").is_file()

    npy_files = list((job_dir / "depth").glob("depth_*.npy"))
    png_files = list((job_dir / "depth").glob("depth_*.png"))
    assert len(npy_files) == summary["num_frames"]
    assert len(png_files) == summary["num_frames"]

    metrics = json.loads((job_dir / "metrics.json").read_text(encoding="utf-8"))
    assert metrics["global_scale"] > 0.0
    assert metrics["rel_uncertainty"] >= 0.0
    assert 0.0 <= metrics["confidence"] <= 100.0
    assert metrics["flag"] in {"High", "Medium", "Low"}
    assert isinstance(metrics["explanation"], str) and len(metrics["explanation"]) > 10
    assert len(metrics["per_frame"]) > 0
    first_row = metrics["per_frame"][0]
    for key in ("frame", "s_i", "inlier_ratio", "abs_rel", "rmse", "n_points"):
        assert key in first_row

    stages_seen = {stage for stage, _ in events}
    assert {"extracting", "colmap", "depth", "scaling", "done"} <= stages_seen
    depth_updates = [frac for stage, frac in events if stage == "depth"]
    assert len(depth_updates) >= summary["num_frames"]
