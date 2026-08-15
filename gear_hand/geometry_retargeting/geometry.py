from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Iterable, Sequence

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def to_4x4(mat: np.ndarray) -> np.ndarray:
    arr = np.asarray(mat, dtype=np.float64)
    if arr.shape == (4, 4):
        return arr.copy()
    if arr.shape == (3, 4):
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr
        return out
    if arr.size == 12:
        out = np.eye(4, dtype=np.float64)
        out[:3, :4] = arr.reshape(3, 4)
        return out
    raise ValueError(f"Cannot convert shape {arr.shape} to 4x4")


def square_affine_from_bbox(
    xyxy: Sequence[float], crop_size: int, expand: float = 2.0
) -> tuple[np.ndarray, dict]:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    side = max(x2 - x1, y2 - y1) * float(expand)
    return square_affine_from_center(cx, cy, side, crop_size)


def square_affine_from_center(
    cx: float, cy: float, side: float, crop_size: int
) -> tuple[np.ndarray, dict]:
    side = max(float(side), 1.0)
    x0 = float(cx) - side / 2.0
    y0 = float(cy) - side / 2.0
    scale = float(crop_size) / side
    a = np.array(
        [[scale, 0.0, -scale * x0], [0.0, scale, -scale * y0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    return a, {"cx": float(cx), "cy": float(cy), "L": float(side), "x0": x0, "y0": y0, "S": int(crop_size)}


def poem_affine_from_points(
    points_2d: np.ndarray, crop_size: int, expand: float = 2.0
) -> tuple[np.ndarray, dict]:
    """Replicate POEM-v2 train crop math for rot=0 and square output.

    POEM uses an integer bbox center from the raw 2D annotation and a scale
    equal to max(width, height) * bbox_expand, then cv2.warpAffine.
    """
    pts = np.asarray(points_2d, dtype=np.float32).reshape(-1, 2)
    good = np.isfinite(pts).all(axis=1) & (pts[:, 0] >= 0) & (pts[:, 1] >= 0)
    if not np.any(good):
        raise ValueError("Cannot build POEM affine from empty/invalid 2D points")
    pts = pts[good]
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    center = np.asarray([int((mx[0] + mn[0]) / 2.0), int((mx[1] + mn[1]) / 2.0)], dtype=np.float32)
    unexpanded = float(max(mx[0] - mn[0], mx[1] - mn[1]))
    scale = max(unexpanded * float(expand), 1.0)
    s = float(crop_size)
    a = np.array(
        [[s / scale, 0.0, s * (-float(center[0]) / scale + 0.5)],
         [0.0, s / scale, s * (-float(center[1]) / scale + 0.5)],
         [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    half = scale * 0.5
    return a, {
        "cx": float(center[0]),
        "cy": float(center[1]),
        "L": float(scale),
        "x0": float(center[0] - half),
        "y0": float(center[1] - half),
        "S": int(crop_size),
        "bbox_scale_unexpanded_px": unexpanded,
        "bbox_expand_ratio": float(expand),
        "poem_center_is_integer": True,
    }


def warp_rgb_depth_mask(
    rgb: np.ndarray, depth: np.ndarray | None, a: np.ndarray, crop_size: int
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    affine = a[:2, :].astype(np.float32)
    rgb_crop = cv2.warpAffine(
        rgb,
        affine,
        (crop_size, crop_size),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    inside_src = np.ones(rgb.shape[:2], dtype=np.uint8)
    inside = cv2.warpAffine(
        inside_src,
        affine,
        (crop_size, crop_size),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    ).astype(bool)
    if depth is None:
        return rgb_crop, None, inside
    depth_crop = cv2.warpAffine(
        depth.astype(np.float32),
        affine,
        (crop_size, crop_size),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return rgb_crop, depth_crop, inside


def valid_depth_mask(depth: np.ndarray, inside: np.ndarray) -> np.ndarray:
    return (inside.astype(bool)) & np.isfinite(depth) & (depth > 0)


def depth_to_first_frame_points(
    depth: np.ndarray,
    k_crop: np.ndarray,
    e_w2c: np.ndarray,
    e_first_w2c: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if mask is None:
        mask = np.isfinite(depth) & (depth > 0)
    h, w = depth.shape
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint16)
    z = depth[ys, xs].astype(np.float64)
    pix = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones_like(z)], axis=0)
    rays = np.linalg.inv(k_crop) @ pix
    x_cam = rays * z[None, :]
    x_cam_h = np.vstack([x_cam, np.ones((1, x_cam.shape[1]), dtype=np.float64)])
    t = e_first_w2c @ np.linalg.inv(e_w2c)
    x_first = (t @ x_cam_h)[:3].T.astype(np.float32)
    return x_first, np.stack([ys, xs, np.zeros_like(xs)], axis=1).astype(np.uint16)


def depth_to_camera_points(
    depth: np.ndarray, k_crop: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros((0, 3), dtype=np.float32), ys, xs
    z = depth[ys, xs].astype(np.float64)
    pix = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones_like(z)], axis=0)
    x_cam = (np.linalg.inv(k_crop) @ pix) * z[None, :]
    return x_cam.T.astype(np.float32), ys, xs


def depth_to_camera_points_limited(
    depth: np.ndarray,
    k_crop: np.ndarray,
    mask: np.ndarray,
    rgb: np.ndarray | None = None,
    max_points: int = 60000,
    seed: int = 1234,
) -> tuple[np.ndarray, np.ndarray | None]:
    valid = np.isfinite(depth) & (depth > 0) & mask.astype(bool)
    ys, xs = np.nonzero(valid)
    if xs.size == 0:
        return np.zeros((0, 3), dtype=np.float32), None
    if xs.size > max_points:
        rng = np.random.default_rng(seed)
        keep = rng.choice(xs.size, size=max_points, replace=False)
        xs, ys = xs[keep], ys[keep]
    z = depth[ys, xs].astype(np.float32)
    x = (xs.astype(np.float32) - k_crop[0, 2]) / k_crop[0, 0] * z
    y = (ys.astype(np.float32) - k_crop[1, 2]) / k_crop[1, 1] * z
    pts = np.stack([x, y, z], axis=1).astype(np.float32)
    colors = None if rgb is None else rgb[ys, xs].astype(np.uint8)
    return pts, colors


def transform_cam_points_to_first(
    points_cam: np.ndarray, e_w2c: np.ndarray, e_first_w2c: np.ndarray
) -> np.ndarray:
    if points_cam.size == 0:
        return points_cam.reshape(0, 3).astype(np.float32)
    pts = np.asarray(points_cam, dtype=np.float64).reshape(-1, 3)
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    return (e_first_w2c @ np.linalg.inv(e_w2c) @ pts_h.T)[:3].T.astype(np.float32)


def transform_points(t: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        return np.zeros((0, 3), dtype=np.float32)
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    return (np.asarray(t, dtype=np.float64) @ pts_h.T)[:3].T.astype(np.float32)


def colorize_depth(depth: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
    if mask is None:
        mask = np.isfinite(depth) & (depth > 0)
    out = np.zeros((*depth.shape, 3), dtype=np.uint8)
    if not np.any(mask):
        return out
    vals = depth[mask].astype(np.float32)
    lo = float(np.percentile(vals, 2))
    hi = float(np.percentile(vals, 98))
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((depth - lo) / (hi - lo), 0.0, 1.0)
    cm = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    out[mask] = cm[mask, ::-1]
    return out


def save_image(path: Path, arr: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr.astype(np.uint8)).save(path)


def save_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, sort_keys=True)


def save_matrix_txt(path: Path, mat: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savetxt(path, np.asarray(mat), fmt="%.10f")


def save_ply(path: Path, points: np.ndarray, colors: np.ndarray | None = None, max_points: int | None = 120000) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if colors is None:
        cols = np.full((pts.shape[0], 3), 220, dtype=np.uint8)
    else:
        cols = np.asarray(colors, dtype=np.uint8).reshape(-1, 3)
    if max_points is not None and pts.shape[0] > max_points:
        idx = np.linspace(0, pts.shape[0] - 1, max_points).astype(np.int64)
        pts = pts[idx]
        cols = cols[idx]
    with path.open("w", encoding="utf-8") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {pts.shape[0]}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for p, c in zip(pts, cols):
            f.write(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])}\n")


def make_grid(images: Sequence[np.ndarray], labels: Sequence[str] | None = None, tile: int = 220) -> Image.Image:
    if len(images) == 0:
        raise ValueError("No images to grid")
    pil_images = []
    for img in images:
        arr = np.asarray(img)
        if arr.ndim == 2:
            arr = np.repeat(arr[..., None], 3, axis=2)
        im = Image.fromarray(arr.astype(np.uint8)).convert("RGB")
        im.thumbnail((tile, tile), Image.Resampling.LANCZOS)
        canvas = Image.new("RGB", (tile, tile), (18, 18, 18))
        canvas.paste(im, ((tile - im.width) // 2, (tile - im.height) // 2))
        pil_images.append(canvas)
    cols = min(4, len(pil_images))
    rows = int(math.ceil(len(pil_images) / cols))
    label_h = 24 if labels else 0
    grid = Image.new("RGB", (cols * tile, rows * (tile + label_h)), (28, 28, 28))
    draw = ImageDraw.Draw(grid)
    for i, im in enumerate(pil_images):
        x = (i % cols) * tile
        y = (i // cols) * (tile + label_h)
        grid.paste(im, (x, y + label_h))
        if labels:
            draw.text((x + 6, y + 4), str(labels[i]), fill=(240, 240, 240))
    return grid


def draw_bbox(rgb: np.ndarray, xyxy: Sequence[float]) -> np.ndarray:
    im = Image.fromarray(rgb.astype(np.uint8)).convert("RGB")
    draw = ImageDraw.Draw(im)
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    draw.rectangle([x1, y1, x2, y2], outline=(255, 32, 32), width=3)
    return np.asarray(im)


def sample_rgb_at_valid(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return np.zeros((0, 3), dtype=np.uint8)
    return rgb[ys, xs].reshape(-1, 3).astype(np.uint8)
