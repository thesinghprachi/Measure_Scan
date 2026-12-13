"""Measurement uncertainty estimation from scale spread and local point density."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.spatial import cKDTree


def build_points_tree(points: np.ndarray) -> cKDTree:
    """Build a cKDTree over metric 3D point coordinates of shape (N, 3)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) == 0:
        raise ValueError("Cannot build spatial tree for empty point cloud.")
    return cKDTree(pts)


def estimate_scene_scale(points: np.ndarray) -> float:
    """Estimate characteristic metric scene extent (robust bounding extent in meters)."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if len(pts) < 2:
        return 1.0
    lo = np.percentile(pts, 5.0, axis=0)
    hi = np.percentile(pts, 95.0, axis=0)
    diag = float(np.linalg.norm(hi - lo))
    if not math.isfinite(diag) or diag <= 1e-6:
        full_diag = float(np.linalg.norm(np.max(pts, axis=0) - np.min(pts, axis=0)))
        return full_diag if full_diag > 1e-6 else 1.0
    return diag


def measurement_error(d: float, sigma_s: float, sigma_r: float) -> float:
    """Estimate 1-sigma metric measurement uncertainty for a 3D distance ``d``.

    Formula:
        error = d * sqrt(sigma_s^2 + sigma_r^2)

    Where:
        - ``d``: Euclidean distance between the two picked 3D points (meters).
        - ``sigma_s``: Relative uncertainty (spread) of the global scale factor ``s*``
          across keyframes (dimensionless).
        - ``sigma_r``: Relative local reconstruction noise estimated from point cloud
          spacing around the picked endpoints relative to the scene scale (dimensionless).
    """
    d_val = max(0.0, float(d))
    s_val = max(0.0, float(sigma_s))
    r_val = max(0.0, float(sigma_r))
    return float(d_val * math.sqrt(s_val * s_val + r_val * r_val))


def local_noise(
    points_tree: cKDTree,
    p: Sequence[float] | np.ndarray,
    k: int = 8,
    *,
    scene_scale: float | None = None,
) -> float:
    """Estimate relative local reconstruction noise ``sigma_r`` around 3D point ``p``.

    Queries the ``k`` nearest neighbors of ``p`` in ``points_tree``, computes the mean
    distance from ``p`` to those neighbors (excluding exact zero self-matches when
    enough neighbors exist), and normalizes by the characteristic scene scale:

        sigma_r = mean_neighbor_spacing / scene_scale

    Args:
        points_tree: ``scipy.spatial.cKDTree`` built on metric 3D points.
        p: 3D query point ``(x, y, z)`` in meters.
        k: Number of nearest neighbors used to measure local point density.
        scene_scale: Optional precomputed characteristic scene extent (meters).

    Returns:
        Dimensionless relative reconstruction noise ``sigma_r >= 0``.
    """
    n_pts = int(points_tree.n)
    if n_pts == 0:
        return 1.0

    query_pt = np.asarray(p, dtype=np.float64).reshape(3)
    k_eff = max(1, min(int(k), n_pts))
    dists, _ = points_tree.query(query_pt, k=k_eff)
    dists_arr = np.atleast_1d(np.asarray(dists, dtype=np.float64))

    # Drop an exact zero-distance hit if the user picked an existing vertex and others exist.
    non_zero = dists_arr[dists_arr > 1e-9]
    mean_spacing = float(np.mean(non_zero)) if len(non_zero) > 0 else float(np.mean(dists_arr))

    scale = float(scene_scale) if scene_scale is not None else estimate_scene_scale(points_tree.data)
    scale = max(scale, 1e-6)
    return float(max(0.0, mean_spacing / scale))
