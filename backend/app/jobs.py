"""Single-worker persistent background job queue for long-running MeasureScan jobs."""

from __future__ import annotations

import json
import queue
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from measurescan import pipeline as _pipeline_mod
from measurescan.config import Settings, get_settings

from .schemas import JobStage, JobStatusResponse


# Expose run_pipeline at module level so tests can monkeypatch either
# app.jobs.run_pipeline or measurescan.pipeline.run_pipeline.
_ORIG_RUN_PIPELINE = _pipeline_mod.run_pipeline
run_pipeline = _ORIG_RUN_PIPELINE

RUNNING_STAGES: set[str] = {"queued", "extracting", "colmap", "depth", "scaling"}

STAGE_RANGES: dict[str, tuple[float, float]] = {
    "queued": (0.0, 0.0),
    "extracting": (0.0, 0.07),
    "colmap": (0.07, 0.30),
    "depth": (0.30, 0.98),
    "scaling": (0.98, 1.00),
    "done": (1.0, 1.0),
}


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_iso(ts: str | None) -> float | None:
    if not ts:
        return None
    return datetime.fromisoformat(ts).timestamp()


@dataclass
class JobRecord:
    """Persisted state for a single MeasureScan processing job."""

    id: str
    stage: JobStage
    progress: float
    error: str | None
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    video_path: str | None = None
    is_demo: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "JobRecord":
        return cls(
            id=str(data["id"]),
            stage=data["stage"],
            progress=float(data.get("progress", 0.0)),
            error=data.get("error"),
            created_at=str(data["created_at"]),
            started_at=data.get("started_at"),
            finished_at=data.get("finished_at"),
            video_path=data.get("video_path"),
            is_demo=bool(data.get("is_demo", False)),
        )


class JobManager:
    """Thread-backed single-worker job queue with JSON persistence and restart recovery."""

    def __init__(
        self,
        jobs_dir: Path | str | None = None,
        demo_dir: Path | str | None = None,
        *,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.jobs_dir = Path(jobs_dir) if jobs_dir is not None else self.settings.jobs_dir
        self.demo_dir = Path(demo_dir) if demo_dir is not None else self.settings.demo_dir
        self.jobs_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._stop_event = threading.Event()
        self._worker: threading.Thread | None = None

    def job_dir(self, job_id: str) -> Path:
        return self.jobs_dir / job_id

    def job_json_path(self, job_id: str) -> Path:
        return self.job_dir(job_id) / "job.json"

    def _save_record(self, record: JobRecord) -> None:
        jdir = self.job_dir(record.id)
        jdir.mkdir(parents=True, exist_ok=True)
        tmp_path = jdir / "job.json.tmp"
        target_path = self.job_json_path(record.id)
        tmp_path.write_text(json.dumps(record.to_dict(), indent=2), encoding="utf-8")
        tmp_path.replace(target_path)

    def load_record(self, job_id: str) -> JobRecord | None:
        jpath = self.job_json_path(job_id)
        if not jpath.is_file():
            return None
        with self._lock:
            if not jpath.is_file():
                return None
            data = json.loads(jpath.read_text(encoding="utf-8"))
            return JobRecord.from_dict(data)

    def recover_incomplete_jobs(self) -> int:
        """Mark any jobs left in queued/running stages on disk as failed due to server restart."""
        recovered = 0
        if not self.jobs_dir.is_dir():
            return 0
        now_iso = _utc_now_iso()
        with self._lock:
            for child in self.jobs_dir.iterdir():
                jpath = child / "job.json"
                if not child.is_dir() or not jpath.is_file():
                    continue
                try:
                    record = JobRecord.from_dict(json.loads(jpath.read_text(encoding="utf-8")))
                except Exception:
                    continue
                if record.stage in RUNNING_STAGES:
                    record.stage = "failed"
                    record.error = "failed: server restarted"
                    record.finished_at = now_iso
                    self._save_record(record)
                    recovered += 1
        return recovered

    def start(self) -> None:
        """Recover interrupted jobs and start the background worker thread."""
        self.recover_incomplete_jobs()
        if self._worker is not None and self._worker.is_alive():
            return
        self._stop_event.clear()
        self._worker = threading.Thread(
            target=self._worker_loop,
            name="measurescan-job-worker",
            daemon=True,
        )
        self._worker.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the background worker thread cleanly."""
        self._stop_event.set()
        self._queue.put(None)
        if self._worker is not None and self._worker.is_alive():
            self._worker.join(timeout=timeout)

    def create_job_id(self) -> str:
        return uuid.uuid4().hex[:12]

    def enqueue_job(self, job_id: str, video_path: Path) -> JobRecord:
        """Persist a new queued job and submit it to the single-worker queue."""
        record = JobRecord(
            id=job_id,
            stage="queued",
            progress=0.0,
            error=None,
            created_at=_utc_now_iso(),
            started_at=None,
            finished_at=None,
            video_path=str(video_path),
        )
        with self._lock:
            self._save_record(record)
        self._queue.put(job_id)
        return record

    def create_demo_job(self) -> JobRecord:
        """Copy precomputed data/demo/ into a new completed job directory immediately."""
        if not self.demo_dir.is_dir():
            raise FileNotFoundError(
                "Demo scene is not available yet. Run scripts/make_demo_scene.py to create data/demo/."
            )
        required = [
            self.demo_dir / "pointcloud.ply",
            self.demo_dir / "cameras.json",
            self.demo_dir / "metrics.json",
            self.demo_dir / "frames",
            self.demo_dir / "depth",
        ]
        missing = [p.name for p in required if not p.exists()]
        if missing:
            raise FileNotFoundError(
                f"Demo scene at {self.demo_dir} is incomplete (missing: {', '.join(missing)})."
            )

        job_id = self.create_job_id()
        dst_dir = self.job_dir(job_id)
        shutil.copytree(self.demo_dir, dst_dir)

        now_iso = _utc_now_iso()
        record = JobRecord(
            id=job_id,
            stage="done",
            progress=1.0,
            error=None,
            created_at=now_iso,
            started_at=now_iso,
            finished_at=now_iso,
            video_path=None,
            is_demo=True,
        )
        with self._lock:
            self._save_record(record)
        return record

    def get_status(self, job_id: str) -> JobStatusResponse | None:
        """Return live stage, progress, error, elapsed seconds, and rough ETA."""
        record = self.load_record(job_id)
        if record is None:
            return None

        now_ts = time.time()
        started_ts = _parse_iso(record.started_at)
        finished_ts = _parse_iso(record.finished_at)

        if started_ts is None:
            elapsed_s = 0.0
        elif finished_ts is not None:
            elapsed_s = max(0.0, finished_ts - started_ts)
        else:
            elapsed_s = max(0.0, now_ts - started_ts)

        eta_s: float | None
        if record.stage == "done":
            eta_s = 0.0
        elif record.stage in {"queued", "failed"}:
            eta_s = None
        else:
            if record.progress >= 0.02 and elapsed_s > 0.05:
                eta_s = round(max(0.0, elapsed_s * (1.0 - record.progress) / record.progress), 1)
            else:
                prior_total = 110.0 if self.settings.dev_mode else 420.0
                eta_s = round(max(5.0, prior_total - elapsed_s), 1)

        return JobStatusResponse(
            job_id=record.id,
            stage=record.stage,
            progress=round(float(record.progress), 4),
            error=record.error,
            elapsed_s=round(elapsed_s, 2),
            eta_s=eta_s,
        )

    def _resolve_pipeline_fn(self) -> Callable:
        if run_pipeline is not _ORIG_RUN_PIPELINE:
            return run_pipeline
        return _pipeline_mod.run_pipeline

    def _worker_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                job_id = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if job_id is None:
                self._queue.task_done()
                break

            try:
                self._execute_job(job_id)
            finally:
                self._queue.task_done()

    def _execute_job(self, job_id: str) -> None:
        record = self.load_record(job_id)
        if record is None or record.video_path is None:
            return

        t_start = time.monotonic()
        timeout_sec = self.settings.job_timeout_sec
        with self._lock:
            record.stage = "extracting"
            record.progress = 0.0
            record.started_at = _utc_now_iso()
            record.error = None
            self._save_record(record)

        def _progress_cb(stage: str, fraction: float) -> None:
            if time.monotonic() - t_start > timeout_sec:
                raise TimeoutError(
                    f"Job timed out after {timeout_sec // 60} minutes; try a shorter video."
                )
            lo, hi = STAGE_RANGES.get(stage, (0.0, 1.0))
            frac = max(0.0, min(1.0, float(fraction)))
            overall = lo + (hi - lo) * frac
            with self._lock:
                current = self.load_record(job_id)
                if current is None:
                    return
                if stage in STAGE_RANGES:
                    current.stage = stage  # type: ignore[assignment]
                current.progress = max(current.progress, min(1.0, overall))
                self._save_record(current)

        try:
            pipeline_fn = self._resolve_pipeline_fn()
            pipeline_fn(Path(record.video_path), self.job_dir(job_id), _progress_cb)
            if time.monotonic() - t_start > timeout_sec:
                raise TimeoutError(
                    f"Job timed out after {timeout_sec // 60} minutes; try a shorter video."
                )
            with self._lock:
                final_rec = self.load_record(job_id)
                if final_rec is not None:
                    final_rec.stage = "done"
                    final_rec.progress = 1.0
                    final_rec.error = None
                    final_rec.finished_at = _utc_now_iso()
                    self._save_record(final_rec)
        except Exception as exc:
            with self._lock:
                err_rec = self.load_record(job_id)
                if err_rec is not None:
                    err_rec.stage = "failed"
                    err_rec.error = str(exc) or "Processing failed unexpectedly."
                    err_rec.finished_at = _utc_now_iso()
                    self._save_record(err_rec)
