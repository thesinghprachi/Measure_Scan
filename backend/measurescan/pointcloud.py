"""Metric PLY point cloud and scaled camera pose exports."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Sequence

import numpy as np

from .colmap_io import SparseModel
from .scale import FrameScale


def write_metric_ply(
    points: np.ndarray,
    colors: np.ndarray,
    s_star: float,
    path: Path | str,
) -> Path:
    """Write scaled 3D points (points * s_star) and RGB colors to a binary little-endian PLY."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3) * np.float32(s_star)
    cols = np.clip(np.asarray(colors, dtype=np.float64), 0, 255).astype(np.uint8).reshape(-1, 3)
    if len(pts) != len(cols):
        raise ValueError(f"Point count ({len(pts)}) does not match color count ({len(cols)})")

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(pts)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "end_header\n"
    ).encode("ascii")

    vertex_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    structured = np.empty(len(pts), dtype=vertex_dtype)
    if len(pts) > 0:
        structured["x"] = pts[:, 0]
        structured["y"] = pts[:, 1]
        structured["z"] = pts[:, 2]
        structured["red"] = cols[:, 0]
        structured["green"] = cols[:, 1]
        structured["blue"] = cols[:, 2]

    with open(out_path, "wb") as fid:
        fid.write(header)
        if len(pts) > 0:
            fid.write(structured.tobytes())
    return out_path


def export_cameras_json(
    model: SparseModel,
    s_star: float,
    path: Path | str,
    frame_scales: Sequence[FrameScale] | None = None,
) -> Path:
    """Export metric-scaled camera centers, orientations, and intrinsics to JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    scale_by_name = {fs.frame_name: fs for fs in (frame_scales or []) if fs.frame_name}
    cameras_payload = []
    for pose in sorted(model.images.values(), key=lambda p: p.name):
        cam = model.cameras[pose.camera_id]
        center_metric = (pose.camera_center * float(s_star)).tolist()
        fs = scale_by_name.get(pose.name)
        cameras_payload.append(
            {
                "image_id": int(pose.id),
                "frame": pose.name,
                "camera_id": int(pose.camera_id),
                "camera_model": cam.model,
                "width": int(cam.width),
                "height": int(cam.height),
                "K": cam.K.tolist(),
                "center_m": [round(float(v), 6) for v in center_metric],
                "R_cw": pose.R.tolist(),
                "tvec_scaled": (pose.tvec * float(s_star)).tolist(),
                "s_i": None if fs is None or not np.isfinite(fs.s_i) else round(float(fs.s_i), 6),
            }
        )

    payload = {
        "scale_s_star": float(s_star),
        "num_cameras": len(cameras_payload),
        "cameras": cameras_payload,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path
