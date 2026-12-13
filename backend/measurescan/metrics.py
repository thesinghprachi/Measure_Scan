"""Per-frame depth alignment metrics and JSON report generation."""

from __future__ import annotations

import json
import math
from dataclasses import asdict
from pathlib import Path
from typing import Sequence

import numpy as np

from .scale import (
    FrameScale,
    GlobalScale,
    compute_confidence_breakdown,
    sfm_only,
    single_global_fit,
)


def _clean_float(val: float, digits: int = 6) -> float | None:
    if val is None or not math.isfinite(float(val)):
        return None
    return round(float(val), digits)


def build_metrics_payload(
    global_result: GlobalScale,
    frame_scales: Sequence[FrameScale],
    *,
    baseline_sfm_only: float | None = None,
    baseline_single_global: float | None = None,
) -> dict:
    """Build the serializable metrics.json dictionary from global and per-frame results."""
    per_frame_rows = []
    abs_rels = []
    rmses = []

    for fs in frame_scales:
        if math.isfinite(fs.abs_rel):
            abs_rels.append(fs.abs_rel)
        if math.isfinite(fs.rmse):
            rmses.append(fs.rmse)
        per_frame_rows.append(
            {
                "frame": fs.frame_name,
                "s_i": _clean_float(fs.s_i),
                "inlier_ratio": _clean_float(fs.inlier_ratio, 4),
                "abs_rel": _clean_float(fs.abs_rel),
                "rmse": _clean_float(fs.rmse),
                "n_points": int(fs.n_points),
                "residual_spread": _clean_float(fs.residual_spread),
                "parallax_deg": _clean_float(fs.parallax_deg, 3),
            }
        )

    sfm_base = sfm_only() if baseline_sfm_only is None else float(baseline_sfm_only)
    single_base = (
        single_global_fit(frame_scales)
        if baseline_single_global is None
        else float(baseline_single_global)
    )

    breakdown = global_result.breakdown
    if breakdown is None:
        mean_pts = (
            global_result.total_points / float(max(global_result.num_valid_frames, 1))
            if global_result.num_valid_frames > 0
            else 0.0
        )
        breakdown = compute_confidence_breakdown(
            global_result.rel_uncertainty,
            global_result.mean_inlier_ratio,
            mean_pts,
            global_result.total_points,
            global_result.median_parallax_deg,
        )

    return {
        "global_scale": round(float(global_result.s_star), 6),
        "rel_uncertainty": round(float(global_result.rel_uncertainty), 6),
        "confidence": round(float(global_result.confidence_score), 1),
        "flag": global_result.flag,
        "explanation": global_result.explanation,
        "confidence_breakdown": asdict(breakdown),
        "summary": {
            "num_valid_frames": int(global_result.num_valid_frames),
            "mean_inlier_ratio": round(float(global_result.mean_inlier_ratio), 4),
            "total_matched_points": int(global_result.total_points),
            "median_parallax_deg": round(float(global_result.median_parallax_deg), 3),
            "mean_abs_rel": round(float(np.mean(abs_rels)), 6) if abs_rels else None,
            "mean_rmse": round(float(np.mean(rmses)), 6) if rmses else None,
        },
        "baselines": {
            "sfm_only": round(sfm_base, 6),
            "single_global_fit": round(single_base, 6),
        },
        "per_frame": per_frame_rows,
    }


def write_metrics_json(
    global_result: GlobalScale,
    frame_scales: Sequence[FrameScale],
    path: Path | str,
    *,
    baseline_sfm_only: float | None = None,
    baseline_single_global: float | None = None,
) -> dict:
    """Serialize global summary and per-frame alignment metrics to metrics.json."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = build_metrics_payload(
        global_result,
        frame_scales,
        baseline_sfm_only=baseline_sfm_only,
        baseline_single_global=baseline_single_global,
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
