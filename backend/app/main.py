"""FastAPI application for MeasureScan."""

from __future__ import annotations

import json
import shutil
from contextlib import asynccontextmanager
from pathlib import Path

import cv2
from dataclasses import asdict
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from .jobs import JobManager
from .measure import measure_points
from .schemas import (
    ConfidenceBreakdownSchema,
    JobResultResponse,
    JobStatusResponse,
    MeasureRequest,
    MeasureResponse,
    PerFrameMetric,
    ResultFiles,
    UploadResponse,
)
from measurescan.config import get_settings
from measurescan.scale import compute_confidence_breakdown


ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}
ALLOWED_TOP_FILES = {"pointcloud.ply", "cameras.json"}
ALLOWED_FRAME_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_DEPTH_EXTS = {".png"}
ALLOWED_GS_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".mp4", ".webm"}


def _probe_video_duration_sec(video_path: Path) -> float:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Uploaded file could not be opened as a valid video.")
    try:
        frame_count = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if frame_count <= 0:
            ok, _ = cap.read()
            if not ok:
                raise ValueError("Uploaded video contains no readable video frames.")
            return 0.0
        if fps <= 0:
            return 0.0
        return frame_count / fps
    finally:
        cap.release()


def _get_manager(request: Request) -> JobManager:
    manager = getattr(request.app.state, "job_manager", None)
    if manager is None:
        raise HTTPException(status_code=503, detail="Job manager is not initialized.")
    return manager


def create_app(
    *,
    jobs_dir: Path | str | None = None,
    demo_dir: Path | str | None = None,
) -> FastAPI:
    """Construct the FastAPI app with CORS and persistent job queue lifespan."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        settings = get_settings()
        manager = JobManager(
            jobs_dir=jobs_dir if jobs_dir is not None else settings.jobs_dir,
            demo_dir=demo_dir if demo_dir is not None else settings.demo_dir,
            settings=settings,
        )
        manager.start()
        app.state.job_manager = manager
        try:
            yield
        finally:
            manager.stop()

    application = FastAPI(
        title="MeasureScan API",
        version="0.1.0",
        description="CPU-friendly 3D metric reconstruction and uncertainty-aware measurement API.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.post("/upload", response_model=UploadResponse)
    async def upload_video(request: Request, file: UploadFile = File(...)) -> UploadResponse:
        manager = _get_manager(request)
        settings = manager.settings

        filename = file.filename or ""
        ext = Path(filename).suffix.lower()
        if ext not in ALLOWED_VIDEO_EXTENSIONS:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported file type '{ext or 'unknown'}'. "
                    "Please upload an MP4, MOV, AVI, MKV, or WebM video."
                ),
            )

        content_type = (file.content_type or "").lower()
        if content_type and content_type != "application/octet-stream" and not content_type.startswith("video/"):
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unsupported MIME type '{content_type}'. Please upload a valid video file."
                ),
            )

        job_id = manager.create_job_id()
        jdir = manager.job_dir(job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        video_path = jdir / f"input{ext}"

        total_bytes = 0
        try:
            with open(video_path, "wb") as out_file:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    total_bytes += len(chunk)
                    if total_bytes > settings.max_upload_bytes:
                        raise HTTPException(
                            status_code=413,
                            detail=(
                                f"Video exceeds the {settings.max_upload_bytes // (1024 * 1024)} MB "
                                "maximum upload size."
                            ),
                        )
                    out_file.write(chunk)

            if total_bytes == 0:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded video file is empty. Please choose a valid recording.",
                )

            try:
                duration_s = _probe_video_duration_sec(video_path)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc

            if duration_s > settings.max_video_duration_sec:
                raise HTTPException(
                    status_code=400,
                    detail=(
                        f"Video duration is {duration_s:.1f}s, which exceeds the "
                        f"{settings.max_video_duration_sec:.0f}s limit. "
                        "Please trim your recording to 20-30 seconds."
                    ),
                )
        except Exception:
            shutil.rmtree(jdir, ignore_errors=True)
            raise
        finally:
            await file.close()

        manager.enqueue_job(job_id, video_path)
        return UploadResponse(job_id=job_id)

    @application.get("/status/{job_id}", response_model=JobStatusResponse)
    def get_status(job_id: str, request: Request) -> JobStatusResponse:
        manager = _get_manager(request)
        status = manager.get_status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")
        return status

    @application.get("/result/{job_id}", response_model=JobResultResponse)
    def get_result(job_id: str, request: Request) -> JobResultResponse:
        manager = _get_manager(request)
        record = manager.load_record(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")

        if record.stage == "failed":
            raise HTTPException(
                status_code=422,
                detail=record.error or "This job failed during processing.",
            )
        if record.stage != "done":
            raise HTTPException(
                status_code=409,
                detail=f"Job '{job_id}' is not finished yet (current stage: {record.stage}).",
            )

        jdir = manager.job_dir(job_id)
        metrics_path = jdir / "metrics.json"
        if not metrics_path.is_file():
            raise HTTPException(
                status_code=500,
                detail=f"Job '{job_id}' completed without a metrics.json output.",
            )

        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        frames_dir = jdir / "frames"
        depth_dir = jdir / "depth"
        gs_dir = jdir / "3dgs"

        frame_urls = (
            [
                f"/files/{job_id}/frames/{p.name}"
                for p in sorted(frames_dir.iterdir())
                if p.is_file() and p.suffix.lower() in ALLOWED_FRAME_EXTS
            ]
            if frames_dir.is_dir()
            else []
        )
        depth_urls = (
            [
                f"/files/{job_id}/depth/{p.name}"
                for p in sorted(depth_dir.iterdir())
                if p.is_file() and p.suffix.lower() in ALLOWED_DEPTH_EXTS
            ]
            if depth_dir.is_dir()
            else []
        )
        gs_urls = (
            [
                f"/files/{job_id}/3dgs/{p.name}"
                for p in sorted(gs_dir.iterdir())
                if p.is_file() and p.suffix.lower() in ALLOWED_GS_EXTS
            ]
            if gs_dir.is_dir()
            else []
        )

        raw_breakdown = metrics.get("confidence_breakdown")
        if not isinstance(raw_breakdown, dict):
            per_frame_list = metrics.get("per_frame", [])
            summary = metrics.get("summary", {})
            n_valid = int(summary.get("num_valid_frames") or len(per_frame_list))
            total_pts = int(
                summary.get("total_matched_points")
                or sum(int(r.get("n_points", 0)) for r in per_frame_list)
            )
            mean_pts = total_pts / float(max(n_valid, 1)) if n_valid > 0 else 0.0
            inlier_vals = [
                float(r["inlier_ratio"])
                for r in per_frame_list
                if r.get("inlier_ratio") is not None
            ]
            mean_inlier = float(
                summary.get("mean_inlier_ratio")
                if summary.get("mean_inlier_ratio") is not None
                else (sum(inlier_vals) / len(inlier_vals) if inlier_vals else 0.0)
            )
            parallax_vals = sorted(
                float(r["parallax_deg"])
                for r in per_frame_list
                if r.get("parallax_deg") is not None
            )
            med_parallax = float(
                summary.get("median_parallax_deg")
                if summary.get("median_parallax_deg") is not None
                else (parallax_vals[len(parallax_vals) // 2] if parallax_vals else 0.0)
            )
            raw_breakdown = asdict(
                compute_confidence_breakdown(
                    float(metrics.get("rel_uncertainty", 0.0)),
                    mean_inlier,
                    mean_pts,
                    total_pts,
                    med_parallax,
                )
            )

        return JobResultResponse(
            job_id=job_id,
            global_scale=float(metrics["global_scale"]),
            rel_uncertainty=float(metrics.get("rel_uncertainty", 0.0)),
            confidence=float(metrics["confidence"]),
            flag=metrics["flag"],
            explanation=str(metrics["explanation"]),
            is_demo=bool(record.is_demo),
            confidence_breakdown=ConfidenceBreakdownSchema(**raw_breakdown),
            per_frame=[PerFrameMetric(**row) for row in metrics.get("per_frame", [])],
            files=ResultFiles(
                pointcloud=f"/files/{job_id}/pointcloud.ply",
                cameras=f"/files/{job_id}/cameras.json",
                depth_images=depth_urls,
                frames=frame_urls,
                gs_media=gs_urls,
            ),
        )

    @application.get("/files/{job_id}/{file_path:path}")
    def get_file(job_id: str, file_path: str, request: Request) -> FileResponse:
        manager = _get_manager(request)
        record = manager.load_record(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")

        if not file_path or ".." in Path(file_path).parts or file_path.startswith(("/", "\\")):
            raise HTTPException(status_code=403, detail="Invalid file path.")

        jdir_resolved = manager.job_dir(job_id).resolve()
        try:
            target = (jdir_resolved / file_path).resolve()
        except OSError as exc:
            raise HTTPException(status_code=400, detail="Invalid file path.") from exc

        if not target.is_relative_to(jdir_resolved):
            raise HTTPException(status_code=403, detail="Path traversal is not allowed.")

        rel = target.relative_to(jdir_resolved)
        parts = rel.parts
        allowed = False
        if len(parts) == 1 and parts[0] in ALLOWED_TOP_FILES:
            allowed = True
        elif len(parts) == 2 and parts[0] == "frames" and target.suffix.lower() in ALLOWED_FRAME_EXTS:
            allowed = True
        elif len(parts) == 2 and parts[0] == "depth" and target.suffix.lower() in ALLOWED_DEPTH_EXTS:
            allowed = True
        elif len(parts) == 2 and parts[0] == "3dgs" and target.suffix.lower() in ALLOWED_GS_EXTS:
            allowed = True

        if not allowed:
            raise HTTPException(status_code=403, detail="Access to this file is not permitted.")

        if not target.is_file():
            raise HTTPException(status_code=404, detail=f"File '{file_path}' was not found.")

        media_type = "application/octet-stream"
        ext_lower = target.suffix.lower()
        if ext_lower == ".json":
            media_type = "application/json"
        elif ext_lower == ".png":
            media_type = "image/png"
        elif ext_lower in {".jpg", ".jpeg"}:
            media_type = "image/jpeg"
        elif ext_lower == ".webp":
            media_type = "image/webp"
        elif ext_lower == ".mp4":
            media_type = "video/mp4"
        elif ext_lower == ".webm":
            media_type = "video/webm"

        return FileResponse(path=target, media_type=media_type, filename=target.name)

    @application.post("/measure/{job_id}", response_model=MeasureResponse)
    def measure(job_id: str, body: MeasureRequest, request: Request) -> MeasureResponse:
        manager = _get_manager(request)
        record = manager.load_record(job_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"Job '{job_id}' was not found.")
        if record.stage != "done":
            raise HTTPException(
                status_code=409,
                detail=f"Cannot measure before job completes (current stage: {record.stage}).",
            )
        try:
            return measure_points(manager.job_dir(job_id), body.p1, body.p2)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post("/demo", response_model=UploadResponse)
    def start_demo(request: Request) -> UploadResponse:
        manager = _get_manager(request)
        try:
            record = manager.create_demo_job()
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return UploadResponse(job_id=record.id)

    return application


app = create_app()
