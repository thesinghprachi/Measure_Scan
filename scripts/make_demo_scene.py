"""Build or validate the precomputed demo scene in data/demo/."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from measurescan.pipeline import run_pipeline


REQUIRED_FILES = [
    "pointcloud.ply",
    "cameras.json",
    "metrics.json",
    "timings.json",
]
REQUIRED_DIRS = ["frames", "sparse", "depth"]
REQUIRED_METRICS_KEYS = {
    "global_scale",
    "rel_uncertainty",
    "confidence",
    "flag",
    "explanation",
    "per_frame",
}
REQUIRED_PER_FRAME_KEYS = {
    "frame",
    "s_i",
    "inlier_ratio",
    "abs_rel",
    "rmse",
    "n_points",
}


def validate_demo_dir(demo_dir: Path) -> list[str]:
    """Validate that demo_dir contains all expected outputs and a valid metrics.json schema."""
    errors: list[str] = []
    if not demo_dir.is_dir():
        return [f"Demo directory does not exist: {demo_dir}"]

    for d_name in REQUIRED_DIRS:
        sub = demo_dir / d_name
        if not sub.is_dir() or not any(sub.iterdir()):
            errors.append(f"Missing or empty directory: {sub}")

    for f_name in REQUIRED_FILES:
        f_path = demo_dir / f_name
        if not f_path.is_file() or f_path.stat().st_size == 0:
            errors.append(f"Missing or empty file: {f_path}")

    metrics_path = demo_dir / "metrics.json"
    if metrics_path.is_file():
        try:
            metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        except Exception as exc:
            errors.append(f"Invalid JSON in metrics.json: {exc}")
            return errors

        missing_keys = REQUIRED_METRICS_KEYS - set(metrics.keys())
        if missing_keys:
            errors.append(f"metrics.json missing keys: {sorted(missing_keys)}")
        if metrics.get("flag") not in {"High", "Medium", "Low"}:
            errors.append(f"metrics.json invalid flag: {metrics.get('flag')!r}")
        per_frame = metrics.get("per_frame")
        if not isinstance(per_frame, list) or len(per_frame) == 0:
            errors.append("metrics.json 'per_frame' must be a non-empty list.")
        else:
            missing_pf = REQUIRED_PER_FRAME_KEYS - set(per_frame[0].keys())
            if missing_pf:
                errors.append(f"metrics.json per_frame[0] missing keys: {sorted(missing_pf)}")

    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Build or validate MeasureScan data/demo/ scene.")
    parser.add_argument(
        "--video",
        type=Path,
        default=REPO_ROOT / "data" / "samples" / "sample.mp4",
        help="Sample video used to generate demo scene if data/demo/ is empty.",
    )
    parser.add_argument(
        "--demo-dir",
        type=Path,
        default=REPO_ROOT / "data" / "demo",
        help="Target demo scene directory.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run the pipeline even if data/demo/ already passes validation.",
    )
    parser.add_argument(
        "--validate-only",
        action="store_true",
        help="Only validate data/demo/ without running the pipeline.",
    )
    args = parser.parse_args()

    existing_errors = validate_demo_dir(args.demo_dir)
    if not args.force and not existing_errors:
        print(f"Demo scene at {args.demo_dir} is valid.")
        return

    if args.validate_only:
        print("Demo scene validation failed:")
        for err in existing_errors:
            print(f"  - {err}")
        sys.exit(1)

    if not args.video.is_file():
        print(f"Cannot build demo scene: sample video not found at {args.video}")
        sys.exit(1)

    print(f"Running pipeline on {args.video} -> {args.demo_dir} ...")

    def _cb(stage: str, frac: float) -> None:
        print(f"  [{stage}] {frac * 100:.0f}%")

    run_pipeline(args.video, args.demo_dir, progress_cb=_cb)
    post_errors = validate_demo_dir(args.demo_dir)
    if post_errors:
        print("Demo scene generated, but validation failed:")
        for err in post_errors:
            print(f"  - {err}")
        sys.exit(1)
    print(f"Demo scene generated and validated at {args.demo_dir}")


if __name__ == "__main__":
    main()
