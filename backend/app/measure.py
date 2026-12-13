"""3D distance measurement and uncertainty computation on reconstructed PLY point clouds."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree

from measurescan.config import get_settings
from measurescan.uncertainty import (
    build_points_tree,
    estimate_scene_scale,
    local_noise,
    measurement_error,
)

from .schemas import MeasureResponse


# Simple mtime-validated cache of (cKDTree, scene_scale) per job directory.
_TREE_CACHE: dict[str, tuple[float, cKDTree, float]] = {}


def read_ply_points(ply_path: Path) -> np.ndarray:
    """Read (N, 3) float64 XYZ coordinates from an ASCII or binary_little_endian PLY file."""
    with open(ply_path, "rb") as fid:
        header_lines: list[str] = []
        while True:
            raw_line = fid.readline()
            if not raw_line:
                raise ValueError(f"Malformed PLY header in {ply_path}")
            line = raw_line.decode("ascii", errors="strict").strip()
            header_lines.append(line)
            if line == "end_header":
                break
        body_offset = fid.tell()

    fmt = "ascii"
    vertex_count = 0
    in_vertex = False
    properties: list[tuple[str, str]] = []

    type_map = {
        "float": ("<f4", 4),
        "float32": ("<f4", 4),
        "double": ("<f8", 8),
        "float64": ("<f8", 8),
        "uchar": ("u1", 1),
        "uint8": ("u1", 1),
        "char": ("i1", 1),
        "int8": ("i1", 1),
        "short": ("<i2", 2),
        "int16": ("<i2", 2),
        "ushort": ("<u2", 2),
        "uint16": ("<u2", 2),
        "int": ("<i4", 4),
        "int32": ("<i4", 4),
        "uint": ("<u4", 4),
        "uint32": ("<u4", 4),
    }

    for line in header_lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "format" and len(parts) >= 2:
            fmt = parts[1]
        elif parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                vertex_count = int(parts[2])
        elif parts[0] == "property" and in_vertex and len(parts) >= 3:
            if parts[1] == "list":
                raise ValueError("Unsupported list property in PLY vertex element.")
            properties.append((parts[2], parts[1]))

    if vertex_count == 0:
        return np.empty((0, 3), dtype=np.float64)

    if fmt == "binary_little_endian":
        dtype_fields = []
        for prop_name, prop_type in properties:
            if prop_type not in type_map:
                raise ValueError(f"Unsupported PLY property type: {prop_type}")
            dtype_fields.append((prop_name, type_map[prop_type][0]))
        vertex_dtype = np.dtype(dtype_fields)
        with open(ply_path, "rb") as fid:
            fid.seek(body_offset)
            raw = fid.read(vertex_count * vertex_dtype.itemsize)
        arr = np.frombuffer(raw, dtype=vertex_dtype, count=vertex_count)
        return np.column_stack([arr["x"], arr["y"], arr["z"]]).astype(np.float64)

    if fmt == "ascii":
        prop_names = [name for name, _ in properties]
        ix, iy, iz = prop_names.index("x"), prop_names.index("y"), prop_names.index("z")
        pts = np.empty((vertex_count, 3), dtype=np.float64)
        with open(ply_path, "rb") as fid:
            fid.seek(body_offset)
            for idx in range(vertex_count):
                tokens = fid.readline().decode("ascii").split()
                pts[idx, 0] = float(tokens[ix])
                pts[idx, 1] = float(tokens[iy])
                pts[idx, 2] = float(tokens[iz])
        return pts

    raise ValueError(f"Unsupported PLY format: {fmt}")


def _get_tree_and_scale(job_dir: Path) -> tuple[cKDTree, float]:
    ply_path = job_dir / "pointcloud.ply"
    if not ply_path.is_file():
        raise FileNotFoundError(f"Point cloud not found for job {job_dir.name}")

    mtime = ply_path.stat().st_mtime
    cache_key = str(ply_path.resolve())
    cached = _TREE_CACHE.get(cache_key)
    if cached is not None and cached[0] == mtime:
        return cached[1], cached[2]

    points = read_ply_points(ply_path)
    tree = build_points_tree(points)
    scene_scale = estimate_scene_scale(points)
    _TREE_CACHE[cache_key] = (mtime, tree, scene_scale)
    return tree, scene_scale


def measure_points(
    job_dir: Path,
    p1: Sequence[float],
    p2: Sequence[float],
    *,
    k: int | None = None,
) -> MeasureResponse:
    """Measure Euclidean distance and uncertainty between two 3D metric points."""
    settings = get_settings()
    metrics_path = job_dir / "metrics.json"
    if not metrics_path.is_file():
        raise FileNotFoundError(f"Metrics file not found for job {job_dir.name}")

    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    sigma_s = float(metrics.get("rel_uncertainty", 0.0))
    flag = metrics.get("flag", "Low")

    p1_arr = np.asarray(p1, dtype=np.float64).reshape(3)
    p2_arr = np.asarray(p2, dtype=np.float64).reshape(3)
    distance_m = float(np.linalg.norm(p2_arr - p1_arr))

    tree, scene_scale = _get_tree_and_scale(job_dir)
    k_eff = settings.uncertainty_k_neighbors if k is None else int(k)
    sigma_r1 = local_noise(tree, p1_arr, k=k_eff, scene_scale=scene_scale)
    sigma_r2 = local_noise(tree, p2_arr, k=k_eff, scene_scale=scene_scale)
    sigma_r = math.sqrt(0.5 * (sigma_r1 * sigma_r1 + sigma_r2 * sigma_r2))

    error_m = measurement_error(distance_m, sigma_s, sigma_r)
    error_pct = (error_m / distance_m * 100.0) if distance_m > 1e-12 else 0.0

    warning = None
    if flag == "Low":
        warning = (
            "Low confidence scale alignment: this measurement may have large metric error. "
            "Try re-recording more slowly with steady camera overlap and good lighting."
        )

    return MeasureResponse(
        distance_m=distance_m,
        error_m=error_m,
        error_pct=error_pct,
        flag=flag,
        warning=warning,
    )
