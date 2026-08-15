from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class VirtualCropResult:
    crop_rgb: np.ndarray
    k_virt: np.ndarray
    q_orig_to_virt: np.ndarray
    homography_raw_to_virt: np.ndarray
    bbox_center: np.ndarray
    bbox_scale: float
    fov: np.ndarray
    metadata: dict[str, Any]


def _normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64).reshape(3)
    n = float(np.linalg.norm(v))
    if n < eps:
        raise ValueError(f"Cannot normalize near-zero vector {v}")
    return v / n


def rotation_align_vectors(src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    """Return R such that R @ src is aligned to dst."""
    a = _normalize(src)
    b = _normalize(dst)
    v = np.cross(a, b)
    c = float(np.dot(a, b))
    if c > 1.0 - 1e-10:
        return np.eye(3, dtype=np.float64)
    if c < -1.0 + 1e-10:
        axis = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        if abs(a[0]) > 0.9:
            axis = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        axis = _normalize(np.cross(a, axis))
        k = np.array(
            [[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]],
            dtype=np.float64,
        )
        return np.eye(3, dtype=np.float64) + 2.0 * (k @ k)
    s = float(np.linalg.norm(v))
    k = np.array([[0.0, -v[2], v[1]], [v[2], 0.0, -v[0]], [-v[1], v[0], 0.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64) + k + k @ k * ((1.0 - c) / (s * s))


def centered_virtual_intrinsics(k_orig: np.ndarray, bbox_scale: float, crop_size: int) -> np.ndarray:
    scale = max(float(bbox_scale), 1e-6)
    size = float(crop_size)
    k = np.eye(3, dtype=np.float64)
    k[0, 0] = float(k_orig[0, 0]) * size / scale
    k[1, 1] = float(k_orig[1, 1]) * size / scale
    k[0, 2] = size / 2.0
    k[1, 2] = size / 2.0
    return k


def virtual_camera_from_bbox_center(
    k_orig: np.ndarray,
    bbox_center: np.ndarray,
    bbox_scale: float,
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    center = np.asarray(bbox_center, dtype=np.float64).reshape(2)
    k_orig = np.asarray(k_orig, dtype=np.float64).reshape(3, 3)
    k_virt = centered_virtual_intrinsics(k_orig, bbox_scale, crop_size)
    raw_ray = np.linalg.inv(k_orig) @ np.array([center[0], center[1], 1.0], dtype=np.float64)
    q_orig_to_virt = rotation_align_vectors(raw_ray, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    h_raw_to_virt = k_virt @ q_orig_to_virt @ np.linalg.inv(k_orig)
    fov_h = 2.0 * np.arctan((float(crop_size) / 2.0) / k_virt[1, 1])
    fov_w = 2.0 * np.arctan((float(crop_size) / 2.0) / k_virt[0, 0])
    return k_virt, q_orig_to_virt, h_raw_to_virt, np.array([fov_h, fov_w], dtype=np.float64)


def virtual_camera_crop_rgb(
    rgb: np.ndarray,
    k_orig: np.ndarray,
    bbox_center: np.ndarray,
    bbox_scale: float,
    crop_size: int = 518,
) -> VirtualCropResult:
    k_orig = np.asarray(k_orig, dtype=np.float64).reshape(3, 3)
    center = np.asarray(bbox_center, dtype=np.float64).reshape(2)
    k_virt, q_orig_to_virt, h_raw_to_virt, fov = virtual_camera_from_bbox_center(
        k_orig, center, bbox_scale, crop_size
    )
    crop_rgb = cv2.warpPerspective(
        rgb,
        h_raw_to_virt,
        (int(crop_size), int(crop_size)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    metadata = {
        "bbox_center": [float(center[0]), float(center[1])],
        "bbox_scale": float(bbox_scale),
        "K_virt": k_virt.tolist(),
        "principal_point": [float(k_virt[0, 2]), float(k_virt[1, 2])],
        "virtual_focal": [float(k_virt[0, 0]), float(k_virt[1, 1])],
        "virtual_fov": [float(fov[0]), float(fov[1])],
        "Q_orig_to_virt": q_orig_to_virt.tolist(),
        "homography_raw_to_virt": h_raw_to_virt.tolist(),
    }
    return VirtualCropResult(
        crop_rgb=crop_rgb,
        k_virt=k_virt,
        q_orig_to_virt=q_orig_to_virt,
        homography_raw_to_virt=h_raw_to_virt,
        bbox_center=center,
        bbox_scale=float(bbox_scale),
        fov=fov,
        metadata=metadata,
    )


def transform_pixels_with_homography(points_2d: np.ndarray, homography: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    out = (np.asarray(homography, dtype=np.float64) @ pts_h.T).T
    z = np.maximum(out[:, 2:3], 1e-12)
    return (out[:, :2] / z).astype(np.float32)


def virtualize_extrinsic_w2c(extrinsic_w2c: np.ndarray, q_orig_to_virt: np.ndarray) -> np.ndarray:
    e = np.asarray(extrinsic_w2c, dtype=np.float64).reshape(4, 4)
    q4 = np.eye(4, dtype=np.float64)
    q4[:3, :3] = np.asarray(q_orig_to_virt, dtype=np.float64).reshape(3, 3)
    return (q4 @ e).astype(np.float64)


def rotate_points(points: np.ndarray, q_orig_to_virt: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    q = np.asarray(q_orig_to_virt, dtype=np.float64).reshape(3, 3)
    return (q @ pts.T).T.astype(np.float32)


def rotate_global_orient_axis_angle(axis_angle: np.ndarray, q_orig_to_virt: np.ndarray) -> np.ndarray:
    aa = np.asarray(axis_angle, dtype=np.float64).reshape(3)
    r_orig, _ = cv2.Rodrigues(aa)
    r_virt = np.asarray(q_orig_to_virt, dtype=np.float64).reshape(3, 3) @ r_orig
    aa_virt, _ = cv2.Rodrigues(r_virt)
    return aa_virt.reshape(3).astype(np.float32)
