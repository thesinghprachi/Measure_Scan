"""Uncertainty-aware per-frame and global metric scale alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import numpy as np

from .colmap_io import Camera, ImagePose, Point3D, SparseModel
from .config import Settings, get_settings


@dataclass(frozen=True)
class FrameScale:
    """Estimated scale factor (ViT_depth / COLMAP_depth) and quality diagnostics for one frame."""

    s_i: float
    inlier_ratio: float
    residual_spread: float
    n_points: int
    frame_name: str = ""
    valid: bool = True
    abs_rel: float = float("nan")
    rmse: float = float("nan")
    parallax_deg: float = 0.0
    ratios: np.ndarray = field(default_factory=lambda: np.empty((0,), dtype=np.float64), repr=False)


@dataclass(frozen=True)
class ConfidenceFactor:
    """Single factor contributing to the 0-100 confidence score."""

    value: float
    score: float
    explanation: str


@dataclass(frozen=True)
class ConfidenceBreakdown:
    """Detailed 0-1 sub-scores explaining how confidence was computed."""

    scale_variation: ConfidenceFactor
    mean_inlier_ratio: ConfidenceFactor
    matched_points: ConfidenceFactor
    parallax: ConfidenceFactor


@dataclass(frozen=True)
class GlobalScale:
    """Robustly aggregated global metric scale s* and confidence diagnostics."""

    s_star: float
    rel_uncertainty: float
    confidence_score: float
    flag: Literal["High", "Medium", "Low"]
    explanation: str
    num_valid_frames: int = 0
    mean_inlier_ratio: float = 0.0
    total_points: int = 0
    median_parallax_deg: float = 0.0
    breakdown: ConfidenceBreakdown | None = None


def _sample_bilinear(depth_map: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Bilinearly sample a 2D depth map at floating-point (xs, ys) coordinates."""
    h, w = depth_map.shape[:2]
    x0 = np.floor(xs).astype(np.int64)
    y0 = np.floor(ys).astype(np.int64)
    x1 = np.clip(x0 + 1, 0, w - 1)
    y1 = np.clip(y0 + 1, 0, h - 1)
    x0 = np.clip(x0, 0, w - 1)
    y0 = np.clip(y0, 0, h - 1)

    wx = xs - x0
    wy = ys - y0

    v00 = depth_map[y0, x0]
    v01 = depth_map[y0, x1]
    v10 = depth_map[y1, x0]
    v11 = depth_map[y1, x1]

    return (
        (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01)
        + wy * ((1.0 - wx) * v10 + wx * v11)
    )


def _extract_observed_points_xyz(
    points3d: dict[int, Point3D] | np.ndarray,
    pose: ImagePose,
) -> np.ndarray:
    """Return 3D points visible to `pose` (or all points when ndarray / no IDs)."""
    if isinstance(points3d, np.ndarray):
        return np.asarray(points3d, dtype=np.float64).reshape(-1, 3)

    if len(pose.point3D_ids) > 0:
        valid_ids = [int(pid) for pid in pose.point3D_ids if pid >= 0 and int(pid) in points3d]
        if valid_ids:
            # Deduplicate while preserving deterministic order.
            unique_ids = list(dict.fromkeys(valid_ids))
            return np.stack([points3d[pid].xyz for pid in unique_ids], axis=0)

    if not points3d:
        return np.empty((0, 3), dtype=np.float64)
    return np.stack([p.xyz for p in points3d.values()], axis=0)


def project_points_to_depth_samples(
    points3d: dict[int, Point3D] | np.ndarray,
    camera: Camera,
    pose: ImagePose,
    depth_map: np.ndarray,
    settings: Settings | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D COLMAP points into `pose` and return paired (colmap_depths, vit_depths)."""
    cfg = settings or get_settings()
    xyz = _extract_observed_points_xyz(points3d, pose)
    if len(xyz) == 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    R = pose.R
    t = pose.tvec.reshape(3, 1)
    pts_cam = (R @ xyz.T + t).T  # (N, 3)
    z_cam = pts_cam[:, 2]

    in_front = z_cam > cfg.scale_min_colmap_depth
    if not np.any(in_front):
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    pts_cam = pts_cam[in_front]
    z_cam = z_cam[in_front]

    K = camera.K
    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    u = fx * (pts_cam[:, 0] / z_cam) + cx
    v = fy * (pts_cam[:, 1] / z_cam) + cy

    in_img = (u >= 0.0) & (u <= float(camera.width - 1)) & (v >= 0.0) & (v <= float(camera.height - 1))
    if not np.any(in_img):
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)

    u = u[in_img]
    v = v[in_img]
    z_cam = z_cam[in_img]

    h_d, w_d = depth_map.shape[:2]
    scale_x = float(w_d) / float(camera.width)
    scale_y = float(h_d) / float(camera.height)
    u_d = np.clip(u * scale_x, 0.0, float(w_d - 1))
    v_d = np.clip(v * scale_y, 0.0, float(h_d - 1))

    vit_depths = _sample_bilinear(np.asarray(depth_map, dtype=np.float64), u_d, v_d)
    valid_vit = (
        np.isfinite(vit_depths)
        & (vit_depths > cfg.depth_min_meters)
        & (vit_depths < cfg.depth_max_meters)
    )
    return z_cam[valid_vit], vit_depths[valid_vit]


def _ransac_1d_scale(
    ratios: np.ndarray,
    rel_tol: float,
    max_iters: int,
) -> tuple[float, np.ndarray]:
    """Estimate robust 1D scale via RANSAC consensus over positive ratios."""
    n = len(ratios)
    if n <= max_iters:
        candidates = ratios
    else:
        rng = np.random.default_rng(42)
        quantiles = np.quantile(ratios, np.linspace(0.1, 0.9, min(16, max_iters // 2)))
        sampled = rng.choice(ratios, size=max(1, max_iters - len(quantiles)), replace=False)
        candidates = np.concatenate([quantiles, sampled])

    best_s = float(np.median(ratios))
    best_inliers = np.abs(ratios - best_s) / max(best_s, 1e-9) <= rel_tol
    best_score = (int(np.sum(best_inliers)), -float(np.median(np.abs(ratios - best_s))))

    for cand in candidates:
        s_cand = float(cand)
        if s_cand <= 0.0:
            continue
        rel_err = np.abs(ratios - s_cand) / s_cand
        inliers = rel_err <= rel_tol
        count = int(np.sum(inliers))
        if count == 0:
            continue
        inlier_med_err = float(np.median(rel_err[inliers]))
        score = (count, -inlier_med_err)
        if score > best_score:
            best_score = score
            best_s = s_cand
            best_inliers = inliers

    if np.any(best_inliers):
        best_s = float(np.median(ratios[best_inliers]))
        best_inliers = np.abs(ratios - best_s) / max(best_s, 1e-9) <= rel_tol

    return best_s, best_inliers


def frame_scale(
    points3d: dict[int, Point3D] | np.ndarray,
    camera: Camera,
    pose: ImagePose,
    depth_map: np.ndarray,
    *,
    parallax_deg: float = 0.0,
    settings: Settings | None = None,
) -> FrameScale:
    """Compute per-frame metric scale s_i = ViT_depth / COLMAP_depth and error metrics."""
    cfg = settings or get_settings()
    colmap_d, vit_d = project_points_to_depth_samples(points3d, camera, pose, depth_map, cfg)
    n_pts = int(len(colmap_d))
    if n_pts == 0:
        return FrameScale(
            s_i=float("nan"),
            inlier_ratio=0.0,
            residual_spread=float("inf"),
            n_points=0,
            frame_name=pose.name,
            valid=False,
            parallax_deg=float(parallax_deg),
        )

    ratios = vit_d / colmap_d
    if n_pts >= cfg.scale_ransac_min_points:
        s_i, inliers = _ransac_1d_scale(ratios, cfg.scale_inlier_rel_tol, cfg.scale_ransac_iters)
    else:
        s_i = float(np.median(ratios))
        inliers = np.abs(ratios - s_i) / max(s_i, 1e-9) <= cfg.scale_inlier_rel_tol

    inlier_ratio = float(np.mean(inliers))
    mad = float(np.median(np.abs(ratios - s_i)))
    residual_spread = float((1.4826 * mad) / max(s_i, 1e-9))

    aligned_vit = vit_d / max(s_i, 1e-9)
    abs_rel = float(np.mean(np.abs(aligned_vit - colmap_d) / colmap_d))
    rmse = float(np.sqrt(np.mean((aligned_vit - colmap_d) ** 2)))
    valid = n_pts >= cfg.scale_min_points_per_frame and np.isfinite(s_i) and s_i > 0.0

    return FrameScale(
        s_i=s_i,
        inlier_ratio=inlier_ratio,
        residual_spread=residual_spread,
        n_points=n_pts,
        frame_name=pose.name,
        valid=valid,
        abs_rel=abs_rel,
        rmse=rmse,
        parallax_deg=float(parallax_deg),
        ratios=ratios,
    )


def compute_frame_parallax(model: SparseModel) -> dict[str, float]:
    """Compute median triangulation angle (degrees) per registered image in a SparseModel."""
    centers: dict[int, np.ndarray] = {
        img_id: pose.camera_center for img_id, pose in model.images.items()
    }
    angles_by_img: dict[int, list[float]] = {img_id: [] for img_id in model.images}

    for pt in model.points3d.values():
        obs_ids = [int(iid) for iid in pt.image_ids if int(iid) in centers]
        if len(obs_ids) < 2:
            continue
        rays = []
        for iid in obs_ids:
            vec = pt.xyz - centers[iid]
            norm = float(np.linalg.norm(vec))
            if norm > 1e-9:
                rays.append((iid, vec / norm))
        if len(rays) < 2:
            continue
        unit_vecs = np.stack([r[1] for r in rays], axis=0)
        dots = np.clip(unit_vecs @ unit_vecs.T, -1.0, 1.0)
        np.fill_diagonal(dots, 1.0)
        # Max angle between this camera's ray and any co-observing camera's ray.
        min_dots = np.min(dots, axis=1)
        max_angles = np.degrees(np.arccos(min_dots))
        for (iid, _), ang in zip(rays, max_angles):
            angles_by_img[iid].append(float(ang))

    parallax_by_name: dict[str, float] = {}
    for img_id, pose in model.images.items():
        angs = angles_by_img.get(img_id, [])
        parallax_by_name[pose.name] = float(np.median(angs)) if angs else 0.0
    return parallax_by_name


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    v_sorted = values[order]
    w_sorted = weights[order]
    cum_w = np.cumsum(w_sorted)
    cutoff = 0.5 * float(cum_w[-1])
    idx = int(np.searchsorted(cum_w, cutoff))
    return float(v_sorted[min(idx, len(v_sorted) - 1)])


def compute_confidence_breakdown(
    rel_uncertainty: float,
    mean_inlier_ratio: float,
    mean_points_per_frame: float,
    total_points: int,
    median_parallax_deg: float,
    *,
    settings: Settings | None = None,
) -> ConfidenceBreakdown:
    """Compute 0-1 sub-scores and one-line explanations for each confidence factor."""
    cfg = settings or get_settings()

    spread_score = round(
        float(np.clip(1.0 - rel_uncertainty / cfg.confidence_target_spread, 0.0, 1.0)),
        4,
    )
    inlier_score = round(
        float(np.clip(mean_inlier_ratio / cfg.confidence_target_inlier_ratio, 0.0, 1.0)),
        4,
    )
    points_score = round(
        float(np.clip(mean_points_per_frame / cfg.confidence_target_points_per_frame, 0.0, 1.0)),
        4,
    )
    parallax_score = round(
        float(np.clip(median_parallax_deg / cfg.confidence_target_parallax_deg, 0.0, 1.0)),
        4,
    )

    if spread_score >= 0.75:
        spread_msg = f"Per-frame scale stayed steady across keyframes ({rel_uncertainty:.1%} spread)."
    elif spread_score >= 0.4:
        spread_msg = f"Moderate frame-to-frame scale drift ({rel_uncertainty:.1%} spread)."
    else:
        spread_msg = f"High scale variation across frames ({rel_uncertainty:.1%} spread)."

    if inlier_score >= 0.75:
        inlier_msg = f"Strong depth-to-SfM agreement ({mean_inlier_ratio:.0%} average inliers)."
    elif inlier_score >= 0.45:
        inlier_msg = f"Mixed depth-to-SfM agreement ({mean_inlier_ratio:.0%} average inliers)."
    else:
        inlier_msg = f"Low depth-to-SfM agreement ({mean_inlier_ratio:.0%} average inliers)."

    if points_score >= 0.75:
        points_msg = f"Dense 3D support ({total_points} matched points, {mean_points_per_frame:.0f}/frame)."
    elif points_score >= 0.4:
        points_msg = f"Moderate 3D point coverage ({total_points} total, {mean_points_per_frame:.0f}/frame)."
    else:
        points_msg = f"Sparse 3D point coverage ({total_points} total, {mean_points_per_frame:.0f}/frame)."

    if parallax_score >= 0.75:
        parallax_msg = f"Healthy camera baseline (median {median_parallax_deg:.1f} deg triangulation angle)."
    elif parallax_score >= 0.4:
        parallax_msg = f"Modest camera parallax (median {median_parallax_deg:.1f} deg angle)."
    else:
        parallax_msg = f"Low camera parallax (median {median_parallax_deg:.1f} deg); move laterally more."

    return ConfidenceBreakdown(
        scale_variation=ConfidenceFactor(
            value=round(float(rel_uncertainty), 6),
            score=spread_score,
            explanation=spread_msg,
        ),
        mean_inlier_ratio=ConfidenceFactor(
            value=round(float(mean_inlier_ratio), 4),
            score=inlier_score,
            explanation=inlier_msg,
        ),
        matched_points=ConfidenceFactor(
            value=round(float(total_points), 1),
            score=points_score,
            explanation=points_msg,
        ),
        parallax=ConfidenceFactor(
            value=round(float(median_parallax_deg), 3),
            score=parallax_score,
            explanation=parallax_msg,
        ),
    )


def global_scale(
    frame_scales: Sequence[FrameScale],
    parallax_by_frame: dict[str, float] | dict[int, float] | None = None,
    *,
    settings: Settings | None = None,
) -> GlobalScale:
    """Aggregate per-frame scales into a robust global scale s* and confidence score (0-100)."""
    cfg = settings or get_settings()
    usable = [
        fs
        for fs in frame_scales
        if fs.n_points > 0 and np.isfinite(fs.s_i) and fs.s_i > 0.0
    ]
    if not usable:
        return GlobalScale(
            s_star=1.0,
            rel_uncertainty=1.0,
            confidence_score=0.0,
            flag="Low",
            explanation="No valid 3D-to-depth correspondences were found to estimate metric scale.",
            num_valid_frames=0,
            breakdown=compute_confidence_breakdown(1.0, 0.0, 0.0, 0, 0.0, settings=cfg),
        )

    s_vals = np.array([fs.s_i for fs in usable], dtype=np.float64)
    inliers = np.array([max(0.0, min(1.0, fs.inlier_ratio)) for fs in usable], dtype=np.float64)
    n_pts = np.array([float(fs.n_points) for fs in usable], dtype=np.float64)

    parallaxes = np.empty(len(usable), dtype=np.float64)
    for idx, fs in enumerate(usable):
        p_val = fs.parallax_deg
        if parallax_by_frame is not None:
            if fs.frame_name in parallax_by_frame:
                p_val = float(parallax_by_frame[fs.frame_name])  # type: ignore[index]
            elif idx in parallax_by_frame:
                p_val = float(parallax_by_frame[idx])  # type: ignore[index]
        parallaxes[idx] = max(0.0, p_val)

    parallax_weights = np.clip(
        parallaxes / max(cfg.confidence_target_parallax_deg, 1e-6),
        0.15,
        1.0,
    )
    base_weights = np.maximum((inliers ** 2) * np.sqrt(n_pts) * parallax_weights, 1e-4)

    # Huber-IRLS initialized at weighted median.
    s_star = _weighted_median(s_vals, base_weights)
    delta = cfg.scale_huber_delta
    for _ in range(cfg.scale_huber_iters):
        rel_res = np.abs(s_vals - s_star) / max(s_star, 1e-9)
        huber_w = np.where(rel_res <= delta, 1.0, delta / np.maximum(rel_res, 1e-9))
        eff_w = base_weights * huber_w
        w_sum = float(np.sum(eff_w))
        if w_sum <= 0.0:
            break
        s_next = float(np.sum(eff_w * s_vals) / w_sum)
        if abs(s_next - s_star) / max(s_star, 1e-9) < 1e-6:
            s_star = s_next
            break
        s_star = s_next

    # Relative spread sigma_s across frames.
    if len(usable) >= 2:
        abs_dev = np.abs(s_vals - s_star)
        w_mad = _weighted_median(abs_dev, base_weights)
        rel_mad = (1.4826 * w_mad) / max(s_star, 1e-9)
        rel_std = float(np.sqrt(np.average(((s_vals - s_star) / max(s_star, 1e-9)) ** 2, weights=base_weights)))
        rel_uncertainty = float(max(rel_mad, 0.5 * rel_std))
    else:
        rel_uncertainty = float(usable[0].residual_spread)

    mean_inlier = float(np.mean(inliers))
    mean_points = float(np.mean(n_pts))
    total_points = int(np.sum(n_pts))
    median_parallax = float(np.median(parallaxes))

    breakdown = compute_confidence_breakdown(
        rel_uncertainty,
        mean_inlier,
        mean_points,
        total_points,
        median_parallax,
        settings=cfg,
    )
    spread_score = breakdown.scale_variation.score
    inlier_score = breakdown.mean_inlier_ratio.score
    points_score = breakdown.matched_points.score
    parallax_score = breakdown.parallax.score
    frame_factor = float(np.clip(len(usable) / float(cfg.confidence_min_frames_for_high), 0.25, 1.0))

    raw_score = 100.0 * frame_factor * (
        cfg.confidence_weight_spread * spread_score
        + cfg.confidence_weight_inliers * inlier_score
        + cfg.confidence_weight_points * points_score
        + cfg.confidence_weight_parallax * parallax_score
    )
    confidence_score = round(float(np.clip(raw_score, 0.0, 100.0)), 1)

    if (
        confidence_score >= cfg.confidence_high_min
        and len(usable) >= cfg.scale_min_valid_frames
        and mean_inlier >= cfg.confidence_min_inlier_for_high
    ):
        flag: Literal["High", "Medium", "Low"] = "High"
    elif confidence_score >= cfg.confidence_medium_min and len(usable) >= cfg.scale_min_valid_frames:
        flag = "Medium"
    else:
        flag = "Low"

    explanation = (
        f"{flag} confidence ({confidence_score:.1f}/100): s*={s_star:.4f} from {len(usable)} frames "
        f"({total_points} matched points, mean inlier ratio {mean_inlier:.0%}, "
        f"relative scale spread sigma_s={rel_uncertainty:.1%}, median parallax {median_parallax:.1f} deg)."
    )

    return GlobalScale(
        s_star=s_star,
        rel_uncertainty=rel_uncertainty,
        confidence_score=confidence_score,
        flag=flag,
        explanation=explanation,
        num_valid_frames=len(usable),
        mean_inlier_ratio=mean_inlier,
        total_points=total_points,
        median_parallax_deg=median_parallax,
        breakdown=breakdown,
    )


def sfm_only() -> float:
    """Baseline scale estimator assuming unscaled COLMAP output (s = 1.0)."""
    return 1.0


def single_global_fit(frame_scales_or_ratios: Sequence[FrameScale] | np.ndarray) -> float:
    """Baseline estimator taking one global median across all pooled ViT/COLMAP depth ratios."""
    if isinstance(frame_scales_or_ratios, np.ndarray):
        arr = frame_scales_or_ratios[np.isfinite(frame_scales_or_ratios) & (frame_scales_or_ratios > 0.0)]
        return float(np.median(arr)) if len(arr) > 0 else 1.0

    pooled = [fs.ratios for fs in frame_scales_or_ratios if len(fs.ratios) > 0]
    if pooled:
        all_ratios = np.concatenate(pooled)
        all_ratios = all_ratios[np.isfinite(all_ratios) & (all_ratios > 0.0)]
        if len(all_ratios) > 0:
            return float(np.median(all_ratios))

    s_vals = [fs.s_i for fs in frame_scales_or_ratios if np.isfinite(fs.s_i) and fs.s_i > 0.0]
    return float(np.median(s_vals)) if s_vals else 1.0
