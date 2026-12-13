"""FastAPI endpoint, background job queue, measurement, and demo tests."""

from __future__ import annotations

import json
import math
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.jobs import JobManager, JobRecord
from app.main import create_app
from measurescan.pipeline import PipelineError
from measurescan.pointcloud import write_metric_ply
from measurescan.uncertainty import build_points_tree, estimate_scene_scale, local_noise, measurement_error


REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_VIDEO = REPO_ROOT / "data" / "samples" / "sample.mp4"


def _make_tiny_mp4(path: Path, *, num_frames: int = 10, fps: float = 10.0) -> Path:
    w, h = 160, 120
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    try:
        for i in range(num_frames):
            frame = np.full((h, w, 3), (i * 20) % 255, dtype=np.uint8)
            cv2.putText(frame, f"f{i}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            writer.write(frame)
    finally:
        writer.release()
    return path


def _write_fake_job_outputs(
    job_dir: Path,
    *,
    flag: str = "High",
    rel_uncertainty: float = 0.05,
    points: np.ndarray | None = None,
) -> None:
    (job_dir / "frames").mkdir(parents=True, exist_ok=True)
    (job_dir / "sparse" / "0").mkdir(parents=True, exist_ok=True)
    (job_dir / "depth").mkdir(parents=True, exist_ok=True)

    cv2.imwrite(str(job_dir / "frames" / "0001.jpg"), np.zeros((64, 64, 3), dtype=np.uint8))
    cv2.imwrite(str(job_dir / "depth" / "depth_0001.png"), np.zeros((64, 64, 3), dtype=np.uint8))
    np.save(job_dir / "depth" / "depth_0001.npy", np.ones((64, 64), dtype=np.float32))

    if points is None:
        points = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.05, 0.0, 0.0],
                [0.0, 0.05, 0.0],
                [1.0, 0.0, 0.0],
                [1.05, 0.0, 0.0],
                [1.0, 0.05, 0.0],
                [0.5, 0.5, 0.5],
                [0.5, -0.5, 0.5],
                [0.5, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
    colors = np.full((len(points), 3), 200, dtype=np.uint8)
    write_metric_ply(points, colors, 1.0, job_dir / "pointcloud.ply")

    (job_dir / "cameras.json").write_text(
        json.dumps({"scale_s_star": 2.0, "num_cameras": 1, "cameras": []}),
        encoding="utf-8",
    )
    (job_dir / "timings.json").write_text(
        json.dumps({"extracting": 0.1, "colmap": 0.2, "depth": 0.3, "scaling": 0.1, "total": 0.7}),
        encoding="utf-8",
    )
    metrics_payload = {
        "global_scale": 2.0,
        "rel_uncertainty": rel_uncertainty,
        "confidence": 90.0 if flag == "High" else 25.0,
        "flag": flag,
        "explanation": f"{flag} confidence synthetic test scene.",
        "per_frame": [
            {
                "frame": "0001.jpg",
                "s_i": 2.0,
                "inlier_ratio": 0.9 if flag == "High" else 0.2,
                "abs_rel": 0.05,
                "rmse": 0.12,
                "n_points": 45,
                "residual_spread": 0.02,
                "parallax_deg": 6.0,
            }
        ],
    }
    (job_dir / "metrics.json").write_text(json.dumps(metrics_payload), encoding="utf-8")


def _poll_until_terminal(client: TestClient, job_id: str, timeout: float = 10.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        resp = client.get(f"/status/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["stage"] in {"done", "failed"}:
            return data
        time.sleep(0.05)
    raise AssertionError(f"Job {job_id} did not finish within {timeout}s")


def test_upload_poll_result_and_file_download(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = _make_tiny_mp4(tmp_path / "clip.mp4")

    def stub_pipeline(v_path: Path, j_dir: Path, progress_cb) -> dict:
        progress_cb("extracting", 1.0)
        progress_cb("colmap", 1.0)
        progress_cb("depth", 1.0)
        _write_fake_job_outputs(j_dir)
        progress_cb("scaling", 1.0)
        progress_cb("done", 1.0)
        return {"job_dir": str(j_dir)}

    monkeypatch.setattr("app.jobs.run_pipeline", stub_pipeline)
    app = create_app(jobs_dir=tmp_path / "jobs", demo_dir=tmp_path / "demo")

    with TestClient(app) as client:
        with open(video_path, "rb") as f:
            up = client.post("/upload", files={"file": ("clip.mp4", f, "video/mp4")})
        assert up.status_code == 200
        job_id = up.json()["job_id"]

        status = _poll_until_terminal(client, job_id)
        assert status["stage"] == "done"
        assert status["progress"] == pytest.approx(1.0)
        assert status["error"] is None
        assert status["elapsed_s"] >= 0.0

        res = client.get(f"/result/{job_id}")
        assert res.status_code == 200
        body = res.json()
        assert body["global_scale"] == pytest.approx(2.0)
        assert body["flag"] == "High"
        assert body["files"]["pointcloud"] == f"/files/{job_id}/pointcloud.ply"
        assert body["files"]["cameras"] == f"/files/{job_id}/cameras.json"
        assert len(body["files"]["frames"]) == 1
        assert len(body["files"]["depth_images"]) == 1

        ply_resp = client.get(body["files"]["pointcloud"])
        assert ply_resp.status_code == 200
        assert ply_resp.content.startswith(b"ply\n")

        # Path traversal & disallowed internal file must be rejected.
        assert client.get(f"/files/{job_id}/job.json").status_code in {403, 404}
        assert client.get(f"/files/{job_id}/../secret.txt").status_code in {403, 404}


def test_two_uploads_queue_sequentially(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = _make_tiny_mp4(tmp_path / "clip.mp4")
    active = 0
    max_concurrent = 0
    order: list[str] = []
    gate = threading.Lock()

    def slow_stub(v_path: Path, j_dir: Path, progress_cb) -> dict:
        nonlocal active, max_concurrent
        with gate:
            active += 1
            max_concurrent = max(max_concurrent, active)
            order.append(f"start:{j_dir.name}")
        time.sleep(0.15)
        _write_fake_job_outputs(j_dir)
        with gate:
            order.append(f"end:{j_dir.name}")
            active -= 1
        return {"job_dir": str(j_dir)}

    monkeypatch.setattr("app.jobs.run_pipeline", slow_stub)
    app = create_app(jobs_dir=tmp_path / "jobs", demo_dir=tmp_path / "demo")

    with TestClient(app) as client:
        with open(video_path, "rb") as f1:
            id1 = client.post("/upload", files={"file": ("c1.mp4", f1, "video/mp4")}).json()["job_id"]
        with open(video_path, "rb") as f2:
            id2 = client.post("/upload", files={"file": ("c2.mp4", f2, "video/mp4")}).json()["job_id"]

        s1 = _poll_until_terminal(client, id1)
        s2 = _poll_until_terminal(client, id2)
        assert s1["stage"] == "done"
        assert s2["stage"] == "done"

    assert max_concurrent == 1
    assert order == [f"start:{id1}", f"end:{id1}", f"start:{id2}", f"end:{id2}"]


def test_pipeline_error_sets_failed_plain_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    video_path = _make_tiny_mp4(tmp_path / "clip.mp4")

    def failing_stub(v_path: Path, j_dir: Path, progress_cb) -> dict:
        progress_cb("colmap", 0.5)
        raise PipelineError("Not enough overlapping frames; try moving more slowly.")

    monkeypatch.setattr("app.jobs.run_pipeline", failing_stub)
    app = create_app(jobs_dir=tmp_path / "jobs", demo_dir=tmp_path / "demo")

    with TestClient(app) as client:
        with open(video_path, "rb") as f:
            job_id = client.post("/upload", files={"file": ("clip.mp4", f, "video/mp4")}).json()["job_id"]
        status = _poll_until_terminal(client, job_id)
        assert status["stage"] == "failed"
        assert "Not enough overlapping frames" in (status["error"] or "")

        res = client.get(f"/result/{job_id}")
        assert res.status_code == 422


def test_restart_marks_running_job_as_failed(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    stale_dir = jobs_dir / "stale123"
    stale_dir.mkdir(parents=True)
    record = JobRecord(
        id="stale123",
        stage="depth",
        progress=0.55,
        error=None,
        created_at="2026-12-13T18:00:00+00:00",
        started_at="2026-12-13T18:00:02+00:00",
    )
    (stale_dir / "job.json").write_text(json.dumps(record.to_dict()), encoding="utf-8")

    app = create_app(jobs_dir=jobs_dir, demo_dir=tmp_path / "demo")
    with TestClient(app) as client:
        status = client.get("/status/stale123")
        assert status.status_code == 200
        body = status.json()
        assert body["stage"] == "failed"
        assert body["error"] == "failed: server restarted"


def test_measure_distance_uncertainty_and_low_flag_warning(tmp_path: Path) -> None:
    jobs_dir = tmp_path / "jobs"
    pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
            [1.0, 2.0, 2.0],
            [1.1, 2.0, 2.0],
            [1.0, 2.1, 2.0],
            [1.0, 2.0, 2.1],
            [0.5, 1.0, 1.0],
        ],
        dtype=np.float64,
    )

    high_dir = jobs_dir / "highjob"
    _write_fake_job_outputs(high_dir, flag="High", rel_uncertainty=0.06, points=pts)
    (high_dir / "job.json").write_text(
        json.dumps(
            JobRecord(
                id="highjob",
                stage="done",
                progress=1.0,
                error=None,
                created_at="2026-12-13T18:00:00+00:00",
            ).to_dict()
        ),
        encoding="utf-8",
    )

    low_dir = jobs_dir / "lowjob"
    _write_fake_job_outputs(low_dir, flag="Low", rel_uncertainty=0.25, points=pts)
    (low_dir / "job.json").write_text(
        json.dumps(
            JobRecord(
                id="lowjob",
                stage="done",
                progress=1.0,
                error=None,
                created_at="2026-12-13T18:00:00+00:00",
            ).to_dict()
        ),
        encoding="utf-8",
    )

    p1 = [0.0, 0.0, 0.0]
    p2 = [1.0, 2.0, 2.0]
    expected_d = math.sqrt(1.0 + 4.0 + 4.0)  # 3.0

    tree = build_points_tree(pts)
    s_scale = estimate_scene_scale(pts)
    r1 = local_noise(tree, p1, k=8, scene_scale=s_scale)
    r2 = local_noise(tree, p2, k=8, scene_scale=s_scale)
    sigma_r = math.sqrt(0.5 * (r1 * r1 + r2 * r2))
    expected_err = measurement_error(expected_d, 0.06, sigma_r)
    expected_pct = (expected_err / expected_d) * 100.0

    app = create_app(jobs_dir=jobs_dir, demo_dir=tmp_path / "demo")
    with TestClient(app) as client:
        r_high = client.post("/measure/highjob", json={"p1": p1, "p2": p2})
        assert r_high.status_code == 200
        d_high = r_high.json()
        assert abs(d_high["distance_m"] - expected_d) < 1e-6
        assert d_high["error_pct"] == pytest.approx(expected_pct, rel=1e-5)
        assert d_high["flag"] == "High"
        assert d_high["warning"] is None

        r_low = client.post("/measure/lowjob", json={"p1": p1, "p2": p2})
        assert r_low.status_code == 200
        d_low = r_low.json()
        assert d_low["flag"] == "Low"
        assert isinstance(d_low["warning"], str) and len(d_low["warning"]) > 10


def test_bad_file_type_and_overlong_video_rejected(tmp_path: Path) -> None:
    app = create_app(jobs_dir=tmp_path / "jobs", demo_dir=tmp_path / "demo")
    long_video = _make_tiny_mp4(tmp_path / "long.mp4", num_frames=45, fps=1.0)

    with TestClient(app) as client:
        bad = client.post("/upload", files={"file": ("notes.txt", b"hello world", "text/plain")})
        assert 400 <= bad.status_code < 500
        assert "Unsupported" in bad.json()["detail"]

        with open(long_video, "rb") as f:
            too_long = client.post("/upload", files={"file": ("long.mp4", f, "video/mp4")})
        assert 400 <= too_long.status_code < 500
        assert "exceeds" in too_long.json()["detail"]


def test_demo_endpoint_returns_done_immediately(tmp_path: Path) -> None:
    demo_dir = tmp_path / "demo"
    _write_fake_job_outputs(demo_dir)
    (demo_dir / "3dgs").mkdir()
    cv2.imwrite(str(demo_dir / "3dgs" / "preview.png"), np.zeros((32, 32, 3), dtype=np.uint8))
    app = create_app(jobs_dir=tmp_path / "jobs", demo_dir=demo_dir)

    with TestClient(app) as client:
        resp = client.post("/demo")
        assert resp.status_code == 200
        job_id = resp.json()["job_id"]

        status = client.get(f"/status/{job_id}")
        assert status.status_code == 200
        assert status.json()["stage"] == "done"
        assert status.json()["progress"] == pytest.approx(1.0)

        res = client.get(f"/result/{job_id}")
        assert res.status_code == 200
        body = res.json()
        assert body["global_scale"] == pytest.approx(2.0)
        assert body["is_demo"] is True
        assert body["files"]["gs_media"] == [f"/files/{job_id}/3dgs/preview.png"]
        bd = body["confidence_breakdown"]
        for key in ("scale_variation", "mean_inlier_ratio", "matched_points", "parallax"):
            assert 0.0 <= bd[key]["score"] <= 1.0
            assert isinstance(bd[key]["explanation"], str) and len(bd[key]["explanation"]) > 5

        gs_resp = client.get(body["files"]["gs_media"][0])
        assert gs_resp.status_code == 200

        meas = client.post(f"/measure/{job_id}", json={"p1": [0.0, 0.0, 0.0], "p2": [1.0, 0.0, 0.0]})
        assert meas.status_code == 200
        assert meas.json()["distance_m"] == pytest.approx(1.0, abs=1e-6)


@pytest.mark.slow
def test_real_sample_video_upload_end_to_end(tmp_path: Path) -> None:
    assert SAMPLE_VIDEO.is_file(), f"Missing sample video at {SAMPLE_VIDEO}"
    app = create_app(jobs_dir=tmp_path / "jobs", demo_dir=REPO_ROOT / "data" / "demo")

    with TestClient(app) as client:
        with open(SAMPLE_VIDEO, "rb") as f:
            up = client.post("/upload", files={"file": ("sample.mp4", f, "video/mp4")})
        assert up.status_code == 200
        job_id = up.json()["job_id"]

        seen_stages: list[str] = []
        deadline = time.monotonic() + 300.0
        final_status: dict | None = None
        while time.monotonic() < deadline:
            st = client.get(f"/status/{job_id}").json()
            if not seen_stages or seen_stages[-1] != st["stage"]:
                seen_stages.append(st["stage"])
            if st["stage"] in {"done", "failed"}:
                final_status = st
                break
            time.sleep(1.0)

        assert final_status is not None and final_status["stage"] == "done", final_status
        print(f"\n[API E2E] stages={seen_stages} elapsed={final_status['elapsed_s']:.2f}s")

        res = client.get(f"/result/{job_id}")
        assert res.status_code == 200
        body = res.json()
        assert body["global_scale"] > 0.0
        assert len(body["per_frame"]) > 0

        ply_resp = client.get(body["files"]["pointcloud"])
        assert ply_resp.status_code == 200
        assert ply_resp.content.startswith(b"ply\n")

        meas = client.post(
            f"/measure/{job_id}",
            json={"p1": [0.0, 0.0, 0.0], "p2": [0.3, 0.4, 0.0]},
        )
        assert meas.status_code == 200
        assert meas.json()["distance_m"] == pytest.approx(0.5, abs=1e-6)
