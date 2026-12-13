"""Readers for COLMAP sparse models (cameras, images, points3D in binary or text format)."""

from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np


CAMERA_MODELS: dict[int, tuple[str, int]] = {
    0: ("SIMPLE_PINHOLE", 3),
    1: ("PINHOLE", 4),
    2: ("SIMPLE_RADIAL", 4),
    3: ("RADIAL", 5),
    4: ("OPENCV", 8),
    5: ("OPENCV_FISHEYE", 8),
    6: ("FULL_OPENCV", 12),
    7: ("FOV", 5),
    8: ("SIMPLE_RADIAL_FISHEYE", 4),
    9: ("RADIAL_FISHEYE", 5),
    10: ("THIN_PRISM_FISHEYE", 12),
}
CAMERA_MODEL_NAMES: dict[str, tuple[int, int]] = {
    name: (model_id, num_params) for model_id, (name, num_params) in CAMERA_MODELS.items()
}


def qvec_to_rotmat(qvec: np.ndarray) -> np.ndarray:
    """Convert a COLMAP quaternion (qw, qx, qy, qz) to a 3x3 world-to-camera rotation matrix."""
    qw, qx, qy, qz = [float(v) for v in qvec]
    norm = np.sqrt(qw * qw + qx * qx + qy * qy + qz * qz)
    if norm > 0:
        qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return np.array(
        [
            [
                1.0 - 2.0 * (qy * qy + qz * qz),
                2.0 * (qx * qy - qw * qz),
                2.0 * (qx * qz + qw * qy),
            ],
            [
                2.0 * (qx * qy + qw * qz),
                1.0 - 2.0 * (qx * qx + qz * qz),
                2.0 * (qy * qz - qw * qx),
            ],
            [
                2.0 * (qx * qz - qw * qy),
                2.0 * (qy * qz + qw * qx),
                1.0 - 2.0 * (qx * qx + qy * qy),
            ],
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class Camera:
    """COLMAP camera intrinsics."""

    id: int
    model: str
    width: int
    height: int
    params: np.ndarray

    @property
    def K(self) -> np.ndarray:
        """Return the 3x3 pinhole intrinsics matrix K."""
        p = self.params
        if self.model in {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}:
            fx = fy = float(p[0])
            cx, cy = float(p[1]), float(p[2])
        elif self.model in {"PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "FOV", "THIN_PRISM_FISHEYE"}:
            fx, fy = float(p[0]), float(p[1])
            cx, cy = float(p[2]), float(p[3])
        else:
            raise ValueError(f"Unsupported COLMAP camera model for K matrix: {self.model}")
        return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


@dataclass(frozen=True)
class ImagePose:
    """COLMAP registered image pose and 2D-3D correspondences."""

    id: int
    qvec: np.ndarray  # (4,) float64 [qw, qx, qy, qz]
    tvec: np.ndarray  # (3,) float64
    camera_id: int
    name: str
    xys: np.ndarray  # (M, 2) float64
    point3D_ids: np.ndarray  # (M,) int64 (-1 when unmatched)

    @property
    def R(self) -> np.ndarray:
        """3x3 world-to-camera rotation matrix."""
        return qvec_to_rotmat(self.qvec)

    @property
    def camera_center(self) -> np.ndarray:
        """3D camera optical center in world coordinates (-R^T @ t)."""
        R = self.R
        return -R.T @ self.tvec

    @property
    def T_cw(self) -> np.ndarray:
        """4x4 world-to-camera rigid transform."""
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = self.R
        mat[:3, 3] = self.tvec
        return mat

    @property
    def T_wc(self) -> np.ndarray:
        """4x4 camera-to-world rigid transform."""
        R_wc = self.R.T
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = R_wc
        mat[:3, 3] = -R_wc @ self.tvec
        return mat


@dataclass(frozen=True)
class Point3D:
    """COLMAP triangulated 3D point and its image track."""

    id: int
    xyz: np.ndarray  # (3,) float64
    rgb: np.ndarray  # (3,) uint8
    error: float
    image_ids: np.ndarray  # (T,) int64
    point2D_idxs: np.ndarray  # (T,) int64


@dataclass
class SparseModel:
    """Parsed COLMAP sparse reconstruction."""

    cameras: dict[int, Camera]
    images: dict[int, ImagePose]
    points3d: dict[int, Point3D]

    def points_xyz(self) -> np.ndarray:
        """Return all 3D point coordinates as an (N, 3) float64 array."""
        if not self.points3d:
            return np.empty((0, 3), dtype=np.float64)
        return np.stack([p.xyz for p in self.points3d.values()], axis=0)

    def points_rgb(self) -> np.ndarray:
        """Return all 3D point colors as an (N, 3) uint8 array."""
        if not self.points3d:
            return np.empty((0, 3), dtype=np.uint8)
        return np.stack([p.rgb for p in self.points3d.values()], axis=0)

    def points_errors(self) -> np.ndarray:
        """Return reprojection errors as an (N,) float64 array."""
        if not self.points3d:
            return np.empty((0,), dtype=np.float64)
        return np.array([p.error for p in self.points3d.values()], dtype=np.float64)


def _read_next_bytes(fid, num_bytes: int, format_char_sequence: str, endian: str = "<"):
    data = fid.read(num_bytes)
    if len(data) != num_bytes:
        raise EOFError(f"Unexpected EOF while reading COLMAP binary (expected {num_bytes} bytes, got {len(data)})")
    return struct.unpack(endian + format_char_sequence, data)


def read_cameras_binary(path: Path | str) -> dict[int, Camera]:
    """Read COLMAP cameras.bin into a dict keyed by camera_id."""
    cameras: dict[int, Camera] = {}
    with open(path, "rb") as fid:
        (num_cameras,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_cameras):
            camera_id, model_id, width, height = _read_next_bytes(fid, 24, "iiQQ")
            if model_id not in CAMERA_MODELS:
                raise ValueError(f"Unknown COLMAP camera model id: {model_id}")
            model_name, num_params = CAMERA_MODELS[model_id]
            params = np.array(_read_next_bytes(fid, 8 * num_params, "d" * num_params), dtype=np.float64)
            cameras[camera_id] = Camera(
                id=int(camera_id),
                model=model_name,
                width=int(width),
                height=int(height),
                params=params,
            )
    return cameras


def read_cameras_text(path: Path | str) -> dict[int, Camera]:
    """Read COLMAP cameras.txt into a dict keyed by camera_id."""
    cameras: dict[int, Camera] = {}
    with open(path, "r", encoding="utf-8") as fid:
        for raw_line in fid:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            camera_id = int(elems[0])
            model = elems[1]
            width = int(elems[2])
            height = int(elems[3])
            params = np.array([float(v) for v in elems[4:]], dtype=np.float64)
            cameras[camera_id] = Camera(
                id=camera_id,
                model=model,
                width=width,
                height=height,
                params=params,
            )
    return cameras


def read_images_binary(path: Path | str) -> dict[int, ImagePose]:
    """Read COLMAP images.bin into a dict keyed by image_id."""
    images: dict[int, ImagePose] = {}
    with open(path, "rb") as fid:
        (num_reg_images,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_reg_images):
            props = _read_next_bytes(fid, 64, "idddddddi")
            image_id = int(props[0])
            qvec = np.array(props[1:5], dtype=np.float64)
            tvec = np.array(props[5:8], dtype=np.float64)
            camera_id = int(props[8])

            name_bytes = bytearray()
            while True:
                ch = fid.read(1)
                if not ch:
                    raise EOFError("Unexpected EOF while reading image name in images.bin")
                if ch == b"\x00":
                    break
                name_bytes.extend(ch)
            image_name = name_bytes.decode("utf-8")

            (num_points2D,) = _read_next_bytes(fid, 8, "Q")
            if num_points2D > 0:
                raw_pts = _read_next_bytes(fid, 24 * num_points2D, "ddq" * num_points2D)
                xys = np.column_stack(
                    [
                        np.array(raw_pts[0::3], dtype=np.float64),
                        np.array(raw_pts[1::3], dtype=np.float64),
                    ]
                )
                point3D_ids = np.array(raw_pts[2::3], dtype=np.int64)
            else:
                xys = np.empty((0, 2), dtype=np.float64)
                point3D_ids = np.empty((0,), dtype=np.int64)

            images[image_id] = ImagePose(
                id=image_id,
                qvec=qvec,
                tvec=tvec,
                camera_id=camera_id,
                name=image_name,
                xys=xys,
                point3D_ids=point3D_ids,
            )
    return images


def read_images_text(path: Path | str) -> dict[int, ImagePose]:
    """Read COLMAP images.txt into a dict keyed by image_id."""
    images: dict[int, ImagePose] = {}
    with open(path, "r", encoding="utf-8") as fid:
        lines = [ln.strip() for ln in fid if ln.strip() and not ln.strip().startswith("#")]

    for idx in range(0, len(lines), 2):
        header = lines[idx].split()
        image_id = int(header[0])
        qvec = np.array([float(v) for v in header[1:5]], dtype=np.float64)
        tvec = np.array([float(v) for v in header[5:8]], dtype=np.float64)
        camera_id = int(header[8])
        image_name = " ".join(header[9:])

        pts_line = lines[idx + 1].split() if idx + 1 < len(lines) else []
        if pts_line:
            xys = np.column_stack(
                [
                    np.array([float(v) for v in pts_line[0::3]], dtype=np.float64),
                    np.array([float(v) for v in pts_line[1::3]], dtype=np.float64),
                ]
            )
            point3D_ids = np.array([int(v) for v in pts_line[2::3]], dtype=np.int64)
        else:
            xys = np.empty((0, 2), dtype=np.float64)
            point3D_ids = np.empty((0,), dtype=np.int64)

        images[image_id] = ImagePose(
            id=image_id,
            qvec=qvec,
            tvec=tvec,
            camera_id=camera_id,
            name=image_name,
            xys=xys,
            point3D_ids=point3D_ids,
        )
    return images


def read_points3d_binary(path: Path | str) -> dict[int, Point3D]:
    """Read COLMAP points3D.bin into a dict keyed by point3D_id."""
    points: dict[int, Point3D] = {}
    with open(path, "rb") as fid:
        (num_points,) = _read_next_bytes(fid, 8, "Q")
        for _ in range(num_points):
            props = _read_next_bytes(fid, 43, "QdddBBBd")
            point_id = int(props[0])
            xyz = np.array(props[1:4], dtype=np.float64)
            rgb = np.array(props[4:7], dtype=np.uint8)
            error = float(props[7])
            (track_length,) = _read_next_bytes(fid, 8, "Q")
            if track_length > 0:
                track_elems = _read_next_bytes(fid, 8 * track_length, "ii" * track_length)
                image_ids = np.array(track_elems[0::2], dtype=np.int64)
                point2D_idxs = np.array(track_elems[1::2], dtype=np.int64)
            else:
                image_ids = np.empty((0,), dtype=np.int64)
                point2D_idxs = np.empty((0,), dtype=np.int64)
            points[point_id] = Point3D(
                id=point_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=image_ids,
                point2D_idxs=point2D_idxs,
            )
    return points


def read_points3d_text(path: Path | str) -> dict[int, Point3D]:
    """Read COLMAP points3D.txt into a dict keyed by point3D_id."""
    points: dict[int, Point3D] = {}
    with open(path, "r", encoding="utf-8") as fid:
        for raw_line in fid:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            elems = line.split()
            point_id = int(elems[0])
            xyz = np.array([float(v) for v in elems[1:4]], dtype=np.float64)
            rgb = np.array([int(v) for v in elems[4:7]], dtype=np.uint8)
            error = float(elems[7])
            track = elems[8:]
            if track:
                image_ids = np.array([int(v) for v in track[0::2]], dtype=np.int64)
                point2D_idxs = np.array([int(v) for v in track[1::2]], dtype=np.int64)
            else:
                image_ids = np.empty((0,), dtype=np.int64)
                point2D_idxs = np.empty((0,), dtype=np.int64)
            points[point_id] = Point3D(
                id=point_id,
                xyz=xyz,
                rgb=rgb,
                error=error,
                image_ids=image_ids,
                point2D_idxs=point2D_idxs,
            )
    return points


def detect_model_format(model_dir: Path | str) -> Literal[".bin", ".txt"]:
    """Determine whether a COLMAP sparse model directory uses binary or text files."""
    d = Path(model_dir)
    if (d / "cameras.bin").is_file() and (d / "images.bin").is_file() and (d / "points3D.bin").is_file():
        return ".bin"
    if (d / "cameras.txt").is_file() and (d / "images.txt").is_file() and (d / "points3D.txt").is_file():
        return ".txt"
    raise FileNotFoundError(
        f"No complete COLMAP sparse model (.bin or .txt) found in {d}"
    )


def read_model(model_dir: Path | str, ext: Literal[".bin", ".txt"] | None = None) -> SparseModel:
    """Read cameras, images, and points3D from a COLMAP sparse model directory."""
    d = Path(model_dir)
    fmt = ext if ext is not None else detect_model_format(d)
    if fmt == ".bin":
        return SparseModel(
            cameras=read_cameras_binary(d / "cameras.bin"),
            images=read_images_binary(d / "images.bin"),
            points3d=read_points3d_binary(d / "points3D.bin"),
        )
    if fmt == ".txt":
        return SparseModel(
            cameras=read_cameras_text(d / "cameras.txt"),
            images=read_images_text(d / "images.txt"),
            points3d=read_points3d_text(d / "points3D.txt"),
        )
    raise ValueError(f"Unsupported COLMAP model extension: {fmt}")
