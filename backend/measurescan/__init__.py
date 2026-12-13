"""MeasureScan backend package."""

from .colmap_io import Camera, ImagePose, Point3D, SparseModel, read_model
from .config import Settings, get_settings
from .depth import DepthResult, run_depth
from .frames import FrameInfo, extract_keyframes
from .metrics import build_metrics_payload, write_metrics_json
from .pipeline import PipelineError, run_pipeline
from .pointcloud import export_cameras_json, write_metric_ply
from .scale import (
    ConfidenceBreakdown,
    ConfidenceFactor,
    FrameScale,
    GlobalScale,
    compute_confidence_breakdown,
    compute_frame_parallax,
    frame_scale,
    global_scale,
    sfm_only,
    single_global_fit,
)
from .sfm import SfMError, SfMResult, run_colmap
from .uncertainty import build_points_tree, estimate_scene_scale, local_noise, measurement_error

__all__ = [
    "Camera",
    "ConfidenceBreakdown",
    "ConfidenceFactor",
    "DepthResult",
    "FrameInfo",
    "FrameScale",
    "GlobalScale",
    "ImagePose",
    "PipelineError",
    "Point3D",
    "Settings",
    "SfMError",
    "SfMResult",
    "SparseModel",
    "build_metrics_payload",
    "build_points_tree",
    "compute_confidence_breakdown",
    "compute_frame_parallax",
    "estimate_scene_scale",
    "export_cameras_json",
    "extract_keyframes",
    "frame_scale",
    "get_settings",
    "global_scale",
    "local_noise",
    "measurement_error",
    "read_model",
    "run_colmap",
    "run_depth",
    "run_pipeline",
    "sfm_only",
    "single_global_fit",
    "write_metric_ply",
    "write_metrics_json",
]
