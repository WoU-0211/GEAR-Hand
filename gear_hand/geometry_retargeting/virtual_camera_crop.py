from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class VirtualCropResult:
    crop_rgb: np.ndarray
    crop_depth: np.ndarray | None
    crop_mask: np.ndarray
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
    """Return R such that R @ src ~= dst."""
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
    s = float(crop_size)
    k = np.eye(3, dtype=np.float64)
    k[0, 0] = float(k_orig[0, 0]) * s / scale
    k[1, 1] = float(k_orig[1, 1]) * s / scale
    k[0, 2] = s / 2.0
    k[1, 2] = s / 2.0
    return k


def virtual_camera_from_bbox_center(
    k_orig: np.ndarray,
    bbox_center: np.ndarray,
    bbox_scale: float,
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Paper Sec. 3.1 preprocessing: center the bbox ray on the virtual optical axis."""
    center = np.asarray(bbox_center, dtype=np.float64).reshape(2)
    k_orig = np.asarray(k_orig, dtype=np.float64).reshape(3, 3)
    k_virt = centered_virtual_intrinsics(k_orig, bbox_scale, crop_size)
    raw_ray = np.linalg.inv(k_orig) @ np.array([center[0], center[1], 1.0], dtype=np.float64)
    q_orig_to_virt = rotation_align_vectors(raw_ray, np.array([0.0, 0.0, 1.0], dtype=np.float64))
    h_raw_to_virt = k_virt @ q_orig_to_virt @ np.linalg.inv(k_orig)
    fov_h = 2.0 * np.arctan((float(crop_size) / 2.0) / k_virt[1, 1])
    fov_w = 2.0 * np.arctan((float(crop_size) / 2.0) / k_virt[0, 0])
    return k_virt, q_orig_to_virt, h_raw_to_virt, np.array([fov_h, fov_w], dtype=np.float64)


def _virtual_depth_inverse_warp(
    depth: np.ndarray,
    k_orig: np.ndarray,
    k_virt: np.ndarray,
    q_orig_to_virt: np.ndarray,
    crop_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Inverse-project raw z-depth and re-express it as virtual-camera z-depth."""
    h_raw, w_raw = depth.shape[:2]
    ys, xs = np.meshgrid(
        np.arange(crop_size, dtype=np.float32),
        np.arange(crop_size, dtype=np.float32),
        indexing="ij",
    )
    pix_v = np.stack([xs.reshape(-1), ys.reshape(-1), np.ones(crop_size * crop_size, dtype=np.float32)], axis=0)
    rays_v = np.linalg.inv(k_virt) @ pix_v.astype(np.float64)
    rays_o = q_orig_to_virt.T @ rays_v
    rz = rays_o[2]
    valid_ray = rz > 1e-8
    u = k_orig[0, 0] * (rays_o[0] / np.maximum(rz, 1e-8)) + k_orig[0, 2]
    v = k_orig[1, 1] * (rays_o[1] / np.maximum(rz, 1e-8)) + k_orig[1, 2]
    map_x = u.reshape(crop_size, crop_size).astype(np.float32)
    map_y = v.reshape(crop_size, crop_size).astype(np.float32)
    inside = (
        (map_x >= 0.0)
        & (map_x <= float(w_raw - 1))
        & (map_y >= 0.0)
        & (map_y <= float(h_raw - 1))
        & valid_ray.reshape(crop_size, crop_size)
    )
    sampled = cv2.remap(
        depth.astype(np.float32),
        map_x,
        map_y,
        interpolation=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    rays_o_z1 = rays_o / np.maximum(rz[None, :], 1e-8)
    points_o = rays_o_z1 * sampled.reshape(-1)[None, :].astype(np.float64)
    points_v = q_orig_to_virt @ points_o
    depth_v = points_v[2].reshape(crop_size, crop_size).astype(np.float32)
    valid = inside & np.isfinite(depth_v) & (depth_v > 0.0) & np.isfinite(sampled) & (sampled > 0.0)
    depth_v[~valid] = 0.0
    return depth_v, valid


def virtual_camera_crop(
    rgb: np.ndarray,
    depth: np.ndarray | None,
    k_orig: np.ndarray,
    bbox_center: np.ndarray,
    bbox_scale: float,
    crop_size: int = 518,
) -> VirtualCropResult:
    """Apply one projective contract to RGB, metric depth, mask, and camera."""
    k_orig = np.asarray(k_orig, dtype=np.float64).reshape(3, 3)
    center = np.asarray(bbox_center, dtype=np.float64).reshape(2)
    k_virt, q_orig_to_virt, h_raw_to_virt, fov = virtual_camera_from_bbox_center(k_orig, center, bbox_scale, crop_size)
    crop_rgb = cv2.warpPerspective(
        rgb,
        h_raw_to_virt,
        (int(crop_size), int(crop_size)),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    if depth is None:
        crop_depth = None
        crop_mask = np.ones((crop_size, crop_size), dtype=bool)
    else:
        crop_depth, crop_mask = _virtual_depth_inverse_warp(depth, k_orig, k_virt, q_orig_to_virt, crop_size)
    principal = [float(k_virt[0, 2]), float(k_virt[1, 2])]
    metadata = {
        "bbox_center": [float(center[0]), float(center[1])],
        "bbox_scale": float(bbox_scale),
        "K_virt": k_virt.tolist(),
        "principal_point": principal,
        "virtual_focal": [float(k_virt[0, 0]), float(k_virt[1, 1])],
        "virtual_fov": [float(fov[0]), float(fov[1])],
        "Q_orig_to_virt": q_orig_to_virt.tolist(),
        "homography_raw_to_virt": h_raw_to_virt.tolist(),
    }
    return VirtualCropResult(
        crop_rgb=crop_rgb,
        crop_depth=crop_depth,
        crop_mask=crop_mask,
        k_virt=k_virt,
        q_orig_to_virt=q_orig_to_virt,
        homography_raw_to_virt=h_raw_to_virt,
        bbox_center=center,
        bbox_scale=float(bbox_scale),
        fov=fov,
        metadata=metadata,
    )


def virtual_camera_crop_rgb(
    rgb: np.ndarray,
    k_orig: np.ndarray,
    bbox_center: np.ndarray,
    bbox_scale: float,
    crop_size: int = 518,
) -> VirtualCropResult:
    """RGB-only wrapper used by the reconstruction data path."""
    return virtual_camera_crop(
        rgb,
        None,
        k_orig,
        bbox_center,
        bbox_scale,
        crop_size=crop_size,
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
    """Rotate first-camera geometry into the centered virtual camera."""
    points = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    rotation = np.asarray(q_orig_to_virt, dtype=np.float64).reshape(3, 3)
    return (rotation @ points.T).T.astype(np.float32)


def rotate_global_orient_axis_angle(
    axis_angle: np.ndarray,
    q_orig_to_virt: np.ndarray,
) -> np.ndarray:
    """Apply the virtual-camera rotation to MANO global orientation."""
    rotation_original, _ = cv2.Rodrigues(np.asarray(axis_angle, dtype=np.float64).reshape(3))
    rotation_virtual = np.asarray(q_orig_to_virt, dtype=np.float64).reshape(3, 3) @ rotation_original
    axis_angle_virtual, _ = cv2.Rodrigues(rotation_virtual)
    return axis_angle_virtual.reshape(3).astype(np.float32)
