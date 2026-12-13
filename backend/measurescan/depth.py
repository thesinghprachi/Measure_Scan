"""Monocular metric depth estimation using Depth Anything V2 Small (CPU-safe)."""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import cv2
import numpy as np
from PIL import Image

from .config import Settings, get_settings
from .frames import FrameInfo, resize_max_dimension


logger = logging.getLogger(__name__)

_MODEL_CACHE: dict[tuple[str, str], tuple[Any, Any]] = {}


@dataclass(frozen=True)
class DepthResult:
    """Outputs for a single frame's predicted metric depth map."""

    frame_path: Path
    npy_path: Path
    png_path: Path
    elapsed_sec: float
    skipped: bool = False


def _resolve_device(device: str) -> str:
    import torch

    if device == "auto":
        if torch.cuda.is_available():
            return "cuda"
        logger.info("No GPU found, running on CPU")
        torch.set_num_threads(os.cpu_count() or 1)
        return "cpu"

    if device == "cpu":
        if not torch.cuda.is_available():
            logger.info("No GPU found, running on CPU")
        torch.set_num_threads(os.cpu_count() or 1)
        return "cpu"

    return device


def _load_depth_model(model_id: str, device: str) -> tuple[Any, Any]:
    cached = _MODEL_CACHE.get((model_id, device))
    if cached is not None:
        return cached

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModelForDepthEstimation.from_pretrained(model_id)
    model = model.to(device)
    model.eval()
    _MODEL_CACHE[(model_id, device)] = (processor, model)
    return processor, model


def _colorize_depth(depth_m: np.ndarray) -> np.ndarray:
    """Create a false-color BGR visualization of a metric depth map."""
    valid = np.isfinite(depth_m) & (depth_m > 0)
    if not np.any(valid):
        return np.zeros((*depth_m.shape[:2], 3), dtype=np.uint8)

    vals = depth_m[valid]
    lo = float(np.percentile(vals, 2.0))
    hi = float(np.percentile(vals, 98.0))
    if hi <= lo:
        hi = lo + 1e-3

    # Invert so closer objects appear warmer/brighter.
    norm = np.clip((depth_m - lo) / (hi - lo), 0.0, 1.0)
    inv_u8 = np.uint8(np.round((1.0 - norm) * 255.0))
    return cv2.applyColorMap(inv_u8, cv2.COLORMAP_INFERNO)


def _snap_to_multiple_of_14(image_rgb: np.ndarray, long_side_target: int) -> np.ndarray:
    """Resize image so long side is near `long_side_target` and dims are multiples of 14."""
    resized = resize_max_dimension(image_rgb, long_side_target)
    h, w = resized.shape[:2]
    new_h = max(14, int(round(h / 14.0)) * 14)
    new_w = max(14, int(round(w / 14.0)) * 14)
    if (new_h, new_w) == (h, w):
        return resized
    return cv2.resize(resized, (new_w, new_h), interpolation=cv2.INTER_AREA)


def _frame_path(item: FrameInfo | Path | str) -> Path:
    if isinstance(item, FrameInfo):
        return Path(item.path)
    return Path(item)


def run_depth(
    frames: Sequence[FrameInfo | Path | str],
    out_dir: Path | str,
    device: str = "auto",
    *,
    progress_cb: Callable[[int, int], None] | None = None,
    model_id: str | None = None,
    infer_max_size: int | None = None,
    settings: Settings | None = None,
) -> list[DepthResult]:
    """Run Depth Anything V2 Small (metric) frame-by-frame with CPU fallback and resume support."""
    cfg = settings or get_settings()
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    frame_paths = [_frame_path(item) for item in frames]
    total = len(frame_paths)
    if total == 0:
        return []

    eff_model_id = model_id or cfg.depth_model_id
    eff_infer_size = cfg.depth_infer_max_size if infer_max_size is None else int(infer_max_size)

    resolved_device: str | None = None
    processor: Any = None
    model: Any = None

    results: list[DepthResult] = []
    for idx, f_path in enumerate(frame_paths, start=1):
        stem_num = f_path.stem if f_path.stem.isdigit() else f"{idx:04d}"
        npy_path = out_p / f"depth_{stem_num}.npy"
        png_path = out_p / f"depth_{stem_num}.png"

        if npy_path.is_file():
            if not png_path.is_file():
                cached_depth = np.load(npy_path)
                cv2.imwrite(str(png_path), _colorize_depth(cached_depth))
            logger.info("Frame %d/%d skipped (cached %s)", idx, total, npy_path.name)
            results.append(
                DepthResult(
                    frame_path=f_path,
                    npy_path=npy_path,
                    png_path=png_path,
                    elapsed_sec=0.0,
                    skipped=True,
                )
            )
            if progress_cb is not None:
                progress_cb(idx, total)
            continue

        if resolved_device is None:
            import torch
            import torch.nn.functional as F

            resolved_device = _resolve_device(device)
            processor, model = _load_depth_model(eff_model_id, resolved_device)

        bgr = cv2.imread(str(f_path))
        if bgr is None:
            raise FileNotFoundError(f"Could not read frame image for depth inference: {f_path}")

        orig_h, orig_w = bgr.shape[:2]
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        infer_rgb = _snap_to_multiple_of_14(rgb, eff_infer_size)
        pil_img = Image.fromarray(infer_rgb)

        t0 = time.perf_counter()
        with torch.inference_mode():
            inputs = processor(images=pil_img, return_tensors="pt", do_resize=False)
            inputs = {k: v.to(resolved_device) for k, v in inputs.items()}
            outputs = model(**inputs)
            pred = outputs.predicted_depth
            if pred.ndim == 2:
                pred = pred.unsqueeze(0).unsqueeze(0)
            elif pred.ndim == 3:
                pred = pred.unsqueeze(1)
            pred_resized = F.interpolate(
                pred,
                size=(orig_h, orig_w),
                mode="bilinear",
                align_corners=False,
            )
            depth_m = pred_resized.squeeze().detach().cpu().numpy().astype(np.float32)

        elapsed = time.perf_counter() - t0
        np.save(npy_path, depth_m)
        cv2.imwrite(str(png_path), _colorize_depth(depth_m))
        logger.info("Frame %d/%d depth computed in %.2fs", idx, total, elapsed)

        results.append(
            DepthResult(
                frame_path=f_path,
                npy_path=npy_path,
                png_path=png_path,
                elapsed_sec=round(elapsed, 4),
                skipped=False,
            )
        )
        if progress_cb is not None:
            progress_cb(idx, total)

    computed = [r.elapsed_sec for r in results if not r.skipped]
    if computed:
        logger.info(
            "Depth inference finished: %d frames (avg %.2fs/frame)",
            len(computed),
            sum(computed) / len(computed),
        )
    return results
