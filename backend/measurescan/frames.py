"""Keyframe extraction with blur filtering, motion gating, and COLMAP-friendly resizing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

from .config import get_settings


@dataclass(frozen=True)
class FrameInfo:
    """Metadata for an extracted keyframe."""

    path: Path
    index: int
    timestamp: float
    blur_score: float


def resize_max_dimension(image: np.ndarray, max_size: int = 1280) -> np.ndarray:
    """Resize an image preserving aspect ratio so max(height, width) <= max_size.

    Reused from C:\\FINAL_YEAR_PROJECT\\resize_images.py.
    """
    if max_size <= 0:
        return image
    h, w = image.shape[:2]
    if max(h, w) <= max_size:
        return image
    scale = max_size / float(max(h, w))
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)


def compute_blur_score(gray: np.ndarray) -> float:
    """Compute sharpness as variance of the Laplacian (higher means sharper)."""
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def compute_motion_displacement(prev_gray: np.ndarray, curr_gray: np.ndarray) -> float:
    """Estimate mean pixel displacement between two grayscale frames using LK optical flow."""
    corners = cv2.goodFeaturesToTrack(
        prev_gray,
        maxCorners=150,
        qualityLevel=0.01,
        minDistance=12,
        blockSize=7,
    )
    if corners is not None and len(corners) >= 8:
        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            corners,
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if next_pts is not None and status is not None:
            valid = status.reshape(-1) == 1
            if int(np.sum(valid)) >= 6:
                disp = np.linalg.norm(
                    next_pts.reshape(-1, 2)[valid] - corners.reshape(-1, 2)[valid],
                    axis=1,
                )
                return float(np.mean(disp))

    # Fallback when feature tracking fails (e.g. abrupt turn or low corner count):
    # mean absolute intensity difference scaled to a pixel-equivalent magnitude.
    diff = float(np.mean(cv2.absdiff(prev_gray, curr_gray)))
    return diff


@dataclass
class _CandidateFrame:
    index: int
    timestamp: float
    blur_score: float
    image: np.ndarray
    gray: np.ndarray


def _normalize_target(target: int | tuple[int, int] | Iterable[int], max_frames: int) -> tuple[int, int]:
    if isinstance(target, range):
        low = target.start
        high = target.stop - 1
    elif isinstance(target, int):
        low = target
        high = target
    else:
        items = list(target)
        if len(items) != 2:
            raise ValueError(f"target must be an int, range, or 2-tuple; got {target!r}")
        low, high = int(items[0]), int(items[1])

    high = min(high, max_frames)
    low = min(low, high)
    return max(1, low), max(1, high)


def _filter_by_motion(candidates: list[_CandidateFrame], min_motion_px: float) -> list[_CandidateFrame]:
    if not candidates:
        return []
    kept = [candidates[0]]
    for cand in candidates[1:]:
        disp = compute_motion_displacement(kept[-1].gray, cand.gray)
        if disp >= min_motion_px:
            kept.append(cand)
    return kept


def _cap_evenly_by_sharpness(candidates: list[_CandidateFrame], limit: int) -> list[_CandidateFrame]:
    """Reduce candidates to `limit` frames, spread across time and preferring sharpest per bucket."""
    if len(candidates) <= limit:
        return candidates
    if limit <= 0:
        return []

    buckets = np.array_split(np.arange(len(candidates)), limit)
    selected: list[_CandidateFrame] = []
    for bucket in buckets:
        if len(bucket) == 0:
            continue
        best_pos = max(bucket, key=lambda idx: candidates[int(idx)].blur_score)
        selected.append(candidates[int(best_pos)])
    return selected


def extract_keyframes(
    video_path: Path | str,
    out_dir: Path | str,
    target: int | tuple[int, int] | Iterable[int] = (50, 100),
    max_frames: int = 100,
    *,
    blur_threshold: float | None = None,
    min_motion_px: float | None = None,
    max_image_size: int | None = None,
    candidate_pool_size: int = 240,
) -> list[FrameInfo]:
    """Extract sharp, well-spaced keyframes from a video into out_dir.

    Args:
        video_path: Path to the input video file.
        out_dir: Directory where kept JPEG keyframes will be written.
        target: Desired (min, max) keyframe count range (default 50..100).
        max_frames: Hard upper cap on kept frames (default 100).
        blur_threshold: Minimum Laplacian variance for a frame to be kept.
        min_motion_px: Minimum optical-flow pixel displacement between kept frames.
        max_image_size: Maximum width/height in pixels after resizing (default 1280).
        candidate_pool_size: Number of evenly spaced frames decoded for filtering.

    Returns:
        Ordered list of FrameInfo objects for all saved keyframes.
    """
    settings = get_settings()
    video_p = Path(video_path)
    out_p = Path(out_dir)

    if not video_p.is_file():
        raise FileNotFoundError(f"Video file not found: {video_p}")

    eff_blur = settings.blur_threshold if blur_threshold is None else float(blur_threshold)
    eff_motion = settings.min_motion_px if min_motion_px is None else float(min_motion_px)
    eff_max_size = min(
        settings.max_image_size,
        settings.max_image_size if max_image_size is None else int(max_image_size),
    )
    effective_cap = min(max_frames, settings.max_frames)
    effective_target = (
        (settings.target_frames_min, settings.target_frames_max)
        if settings.dev_mode and target == (50, 100)
        else target
    )
    target_min, target_max = _normalize_target(effective_target, effective_cap)

    cap = cv2.VideoCapture(str(video_p))
    if not cap.isOpened():
        raise ValueError(f"Could not open video file '{video_p.name}'; check that it is a valid video.")

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if fps <= 0.0:
            fps = 30.0

        pool_limit = max(candidate_pool_size, target_max * 2)
        if total_frames > 0:
            if total_frames <= pool_limit:
                sample_indices = set(range(total_frames))
            else:
                sample_indices = set(np.linspace(0, total_frames - 1, pool_limit, dtype=int).tolist())
        else:
            sample_indices = None  # Stream without known frame count

        sharp_candidates: list[_CandidateFrame] = []
        frame_idx = 0
        while True:
            if sample_indices is not None and frame_idx > max(sample_indices):
                break
            grabbed = cap.grab()
            if not grabbed:
                break

            if sample_indices is None or frame_idx in sample_indices:
                ok, frame = cap.retrieve()
                if ok and frame is not None:
                    resized = resize_max_dimension(frame, eff_max_size)
                    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
                    blur = compute_blur_score(gray)
                    if blur >= eff_blur:
                        pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                        ts = pos_msec / 1000.0 if pos_msec > 0.0 else frame_idx / fps
                        sharp_candidates.append(
                            _CandidateFrame(
                                index=frame_idx,
                                timestamp=round(ts, 4),
                                blur_score=round(blur, 3),
                                image=resized,
                                gray=gray,
                            )
                        )
            frame_idx += 1
    finally:
        cap.release()

    if frame_idx == 0:
        raise ValueError(f"Video '{video_p.name}' contains no readable frames.")
    if not sharp_candidates:
        raise ValueError(
            f"All sampled frames from '{video_p.name}' were below the sharpness threshold "
            f"({eff_blur:.1f}); try filming with steadier movement and brighter lighting."
        )

    kept = _filter_by_motion(sharp_candidates, eff_motion)

    # If strict motion filtering leaves fewer than target_min frames while enough sharp frames exist,
    # relax motion spacing gradually while preserving the blur threshold and rejecting static duplicates.
    if len(kept) < target_min and len(sharp_candidates) >= target_min:
        for factor in (0.75, 0.5, 0.3, 0.15):
            relaxed_motion = max(1.0, eff_motion * factor)
            candidate_kept = _filter_by_motion(sharp_candidates, relaxed_motion)
            if len(candidate_kept) > len(kept):
                kept = candidate_kept
            if len(kept) >= target_min:
                break
        if len(kept) < target_min:
            kept = sharp_candidates

    kept = _cap_evenly_by_sharpness(kept, min(target_max, effective_cap))

    out_p.mkdir(parents=True, exist_ok=True)
    for stale in out_p.glob("*.jpg"):
        stale.unlink()

    results: list[FrameInfo] = []
    for seq_idx, cand in enumerate(kept, start=1):
        out_file = out_p / f"{seq_idx:04d}.jpg"
        ok = cv2.imwrite(
            str(out_file),
            cand.image,
            [int(cv2.IMWRITE_JPEG_QUALITY), settings.jpeg_quality],
        )
        if not ok:
            raise OSError(f"Failed to write extracted keyframe to {out_file}")
        results.append(
            FrameInfo(
                path=out_file,
                index=cand.index,
                timestamp=cand.timestamp,
                blur_score=cand.blur_score,
            )
        )

    return results
