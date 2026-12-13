"""Tests for MeasureScan frame extraction, COLMAP SfM, and COLMAP I/O."""

from __future__ import annotations

import struct
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from measurescan.colmap_io import (
    CAMERA_MODEL_NAMES,
    read_model,
)
from measurescan.config import get_settings
from measurescan.frames import extract_keyframes
from measurescan.sfm import SfMError, run_colmap


REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = REPO_ROOT / "data" / "samples" / "sample.mp4"


def _write_synthetic_colmap_text(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "cameras.txt").write_text(
        "# Camera list\n1 PINHOLE 640 480 500.0 500.0 320.0 240.0\n",
        encoding="utf-8",
    )
    (model_dir / "images.txt").write_text(
        "# Image list\n"
        "1 1.0 0.0 0.0 0.0 0.1 -0.2 1.5 1 0001.jpg\n"
        "100.0 120.0 10 200.0 220.0 -1\n",
        encoding="utf-8",
    )
    (model_dir / "points3D.txt").write_text(
        "# 3D point list\n"
        "10 0.5 -0.25 3.0 120 130 140 0.42 1 0\n",
        encoding="utf-8",
    )


def _write_synthetic_colmap_binary(model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    model_id, _ = CAMERA_MODEL_NAMES["SIMPLE_RADIAL"]
    with open(model_dir / "cameras.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<iiQQ", 1, model_id, 576, 1024))
        f.write(struct.pack("<4d", 1000.0, 288.0, 512.0, -0.05))

    with open(model_dir / "images.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<idddddddi", 1, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 2.0, 1))
        f.write(b"0001.jpg\x00")
        f.write(struct.pack("<Q", 2))
        f.write(struct.pack("<ddq", 288.0, 512.0, 42))
        f.write(struct.pack("<ddq", 10.0, 20.0, -1))

    with open(model_dir / "points3D.bin", "wb") as f:
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<QdddBBBd", 42, 0.0, 0.0, 2.0, 10, 20, 30, 0.15))
        f.write(struct.pack("<Q", 1))
        f.write(struct.pack("<ii", 1, 0))


def test_colmap_io_text_and_binary(tmp_path: Path) -> None:
    txt_dir = tmp_path / "txt_model"
    _write_synthetic_colmap_text(txt_dir)
    txt_model = read_model(txt_dir)
    assert len(txt_model.cameras) == 1
    assert np.allclose(txt_model.cameras[1].K, [[500.0, 0.0, 320.0], [0.0, 500.0, 240.0], [0.0, 0.0, 1.0]])
    pose = txt_model.images[1]
    assert pose.name == "0001.jpg"
    assert np.allclose(pose.T_wc @ pose.T_cw, np.eye(4))
    assert np.allclose(pose.camera_center, np.array([-0.1, 0.2, -1.5]))
    assert pose.point3D_ids.tolist() == [10, -1]
    assert txt_model.points_xyz().shape == (1, 3)
    assert txt_model.points_rgb().tolist() == [[120, 130, 140]]

    bin_dir = tmp_path / "bin_model"
    _write_synthetic_colmap_binary(bin_dir)
    bin_model = read_model(bin_dir)
    assert bin_model.cameras[1].model == "SIMPLE_RADIAL"
    assert bin_model.images[1].point3D_ids.tolist() == [42, -1]
    assert np.allclose(bin_model.points3d[42].xyz, [0.0, 0.0, 2.0])


def test_extract_keyframes_filters_blur_and_static(tmp_path: Path) -> None:
    video_path = tmp_path / "synthetic.mp4"
    out_dir = tmp_path / "frames"
    w, h = 640, 360
    writer = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    rng = np.random.default_rng(7)
    base = np.zeros((h, w, 3), dtype=np.uint8)
    for y in range(20, h - 20, 32):
        for x in range(20, w - 20, 32):
            color = tuple(int(c) for c in rng.integers(80, 255, size=3))
            cv2.rectangle(base, (x, y), (x + 18, y + 18), color, -1)

    try:
        # 5 sharp moving frames, 3 static repeats, 3 blurry frames.
        for shift in range(5):
            shifted = np.roll(base, shift * 20, axis=1)
            writer.write(shifted)
            if shift == 2:
                # Static duplicates
                writer.write(shifted)
                writer.write(shifted)
                # Blurry frame
                writer.write(cv2.GaussianBlur(shifted, (31, 31), 10.0))
    finally:
        writer.release()

    kept = extract_keyframes(
        video_path,
        out_dir,
        target=(4, 5),
        max_frames=5,
        blur_threshold=50.0,
        min_motion_px=8.0,
    )
    assert 4 <= len(kept) <= 5
    assert all(f.blur_score >= 50.0 for f in kept)
    assert all(f.path.is_file() for f in kept)


def test_run_colmap_plain_error_on_empty_dir(tmp_path: Path) -> None:
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    with pytest.raises(SfMError, match="at least 3"):
        run_colmap(empty_dir, tmp_path / "sfm")


def test_run_colmap_missing_binary_mentions_colmap_bin(tmp_path: Path) -> None:
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    for i in range(1, 4):
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.imwrite(str(frames_dir / f"{i:04d}.jpg"), img)
    with pytest.raises(SfMError, match="COLMAP_BIN"):
        run_colmap(frames_dir, tmp_path / "sfm", colmap_bin=tmp_path / "missing_colmap.exe")


def test_dev_mode_defaults_and_caps() -> None:
    settings = get_settings()
    assert settings.dev_mode is True
    assert settings.use_gpu is False
    assert settings.max_frames == 30
    assert settings.sift_max_image_size == 1280
    assert settings.sift_max_num_features == 4000


@pytest.mark.slow
def test_sample_video_frames_and_sfm(tmp_path: Path) -> None:
    assert SAMPLE_VIDEO.is_file(), f"Missing sample video at {SAMPLE_VIDEO}"
    settings = get_settings()
    assert settings.dev_mode is True

    frames_dir = tmp_path / "keyframes"
    sfm_dir = tmp_path / "sfm"

    frames = extract_keyframes(
        SAMPLE_VIDEO,
        frames_dir,
    )
    assert 20 <= len(frames) <= 30
    assert all(f.blur_score >= settings.blur_threshold for f in frames)

    first_img = cv2.imread(str(frames[0].path))
    assert first_img is not None
    assert max(first_img.shape[:2]) <= 1280

    t0 = time.perf_counter()
    sfm_result = run_colmap(frames_dir, sfm_dir)
    elapsed = time.perf_counter() - t0
    print(
        f"\n[COLMAP CPU] elapsed={elapsed:.2f}s | "
        f"registered={sfm_result.num_registered_images}/{sfm_result.num_input_images} "
        f"({sfm_result.registration_ratio:.1%}) | points3D={sfm_result.num_points3d}"
    )

    assert sfm_result.log_file is not None and sfm_result.log_file.is_file()
    assert sfm_result.log_file.stat().st_size > 0
    assert len(sfm_result.model.cameras) == 1
    assert next(iter(sfm_result.model.cameras.values())).model == "SIMPLE_RADIAL"
    assert sfm_result.registration_ratio >= 0.70
    assert sfm_result.num_points3d > 500
    assert len(sfm_result.model.images) == sfm_result.num_registered_images
    assert len(sfm_result.model.points3d) == sfm_result.num_points3d
