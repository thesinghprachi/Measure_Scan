# MeasureScan — Project Context & Architecture Brief

> All subsequent tasks must read this file first to align on pipeline, stack, constraints, and local environment paths.

## Overview
**MeasureScan** turns a short handheld phone video (20–30 s) of a room, corridor, or facade into a metric 3D point cloud and lets users measure real-world distances in meters with an uncertainty estimate and trust flag.

- **Core research contribution:** Robust, uncertainty-aware scale alignment between up-to-scale Structure-from-Motion (COLMAP) and monocular Vision Transformer (ViT) metric depth predictions.

## End-to-End Pipeline
1. **Frame extraction (`frames.py`)**: Sample keyframes from phone video with OpenCV, drop blurry frames via Laplacian variance, enforce minimum inter-frame motion (optical flow / feature displacement), resize to COLMAP-friendly bounds (`max_image_size = 1024`), cap at `100` keyframes (target `50–100`).
2. **Structure-from-Motion (`sfm.py` + `colmap_io.py`)**: Run COLMAP (`feature_extractor` → `sequential_matcher` → `mapper`) to recover camera intrinsics, 6-DoF poses, and sparse 3D points in arbitrary (unscaled) units, returning plain-language errors on failure.
3. **ViT metric depth**: Run monocular metric depth estimation (`Depth Anything V2 Metric` or `Metric3D`) on kept keyframes (GPU with automatic CPU fallback).
4. **Per-frame scale estimation (`s_i`)**: Project COLMAP sparse 3D points into each registered keyframe and compute per-frame scale `s_i` via median / RANSAC of `(ViT depth / COLMAP depth)`.
5. **Weighted robust global scale (`s*`) & confidence**: Aggregate per-frame scales into a robust global scale `s*` and compute a `0–100` confidence score mapped to `High / Medium / Low` trust flags.
6. **Metric export**: Scale the COLMAP point cloud and poses by `s*` into a metric `.ply` point cloud and emit a per-frame metrics JSON.

## Measurement Uncertainty Model
For any user-measured 3D distance $d$ (in meters):

$$\text{error} \approx d \cdot \sqrt{\sigma_s^2 + \sigma_r^2}$$

- $\sigma_s$: Relative spread (uncertainty) of the per-frame scale estimates $s_i$.
- $\sigma_r$: Local reconstruction noise estimated from local point density around the measured endpoints.

## Technology Stack & Runtime
- **Back end:** Python + FastAPI
- **Front end:** React + TypeScript (Vite) + Three.js
- **Execution:** Runs locally with a single command. Uses GPU for depth inference when available, with automatic CPU fallback.

## Operational Constraints
- Input videos: **20–30 s** typical duration.
- Keyframes: **target 50–100**, **hard cap 100** keyframes.
- Errors: **Plain-language**, actionable messages (e.g., *"Not enough overlapping frames; try moving the camera more slowly"*).

## Local Machine & Existing Assets
- **Machine / OS:** Windows (`x64`), 13th Gen Intel Core i5-13420H (8 cores / 12 threads), 16 GB RAM.
- **GPU:** Intel(R) UHD Graphics integrated GPU (no NVIDIA CUDA GPU detected; CPU fallback required for COLMAP and depth inference).
- **COLMAP Binary:** `C:\Users\singh\Downloads\colmap-x64-windows-cuda\bin\colmap.exe` (COLMAP 4.1.1; pass CPU flags `use_gpu=0` when CUDA is unavailable).
- **Depth Model:** Depth Anything V2 Metric (e.g. `Depth-Anything-V2-Metric-Indoor-Small-hf`, or Metric3D) — CPU fallback supported.
- **Existing Scripts & Assets:** `C:\FINAL_YEAR_PROJECT\`
  - `resize_images.py` / `extract_frames.py`: image resizing to `max_size = 1024` px (aspect-ratio preserving).
  - `create_kaggle_zip.py`: packaging `images/` and `sparse/` for remote processing.
  - `project/sparse/0/`: reference COLMAP 4.1.1 binary sparse reconstruction (`cameras.bin`, `images.bin`, `points3D.bin`).
  - `your_video.mp4` (and `C:\Users\singh\Downloads\room_video.mp4`): local phone video recordings.

## Repository Layout
```text
CONTEXT.md
backend/
  requirements.txt
  measurescan/
    __init__.py
    config.py
    frames.py
    sfm.py
    colmap_io.py
  tests/
    test_frames_sfm.py
data/
  samples/
  jobs/
```
