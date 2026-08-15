from __future__ import annotations

import glob
import json
import os
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml
from PIL import Image

from .geometry import (
    depth_to_camera_points,
    depth_to_camera_points_limited,
    depth_to_first_frame_points,
    poem_affine_from_points,
    sample_rgb_at_valid,
    square_affine_from_bbox,
    square_affine_from_center,
    to_4x4,
    transform_points,
    valid_depth_mask,
    warp_rgb_depth_mask,
)


DEX_OFFICIAL_TAG_LIM = [-0.0, 1.2, -0.1, 0.7, -0.1, 0.7]
HO3D_CAM_EXTR = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]], dtype=np.float64)


@dataclass
class CropView:
    view_id: str
    rgb: np.ndarray
    depth: np.ndarray | None
    crop_rgb: np.ndarray
    crop_depth: np.ndarray | None
    crop_mask: np.ndarray
    original_k: np.ndarray
    crop_k: np.ndarray
    affine_a: np.ndarray
    extrinsic_w2c: np.ndarray
    t_cam_to_master: np.ndarray
    relative_extrinsic_to_first: np.ndarray | None
    bbox_xyxy: list[float]
    crop_params: dict[str, Any]
    point_mask: np.ndarray
    points_first: np.ndarray
    points_master: np.ndarray
    crop_raw_region_points_master: np.ndarray
    crop_raw_region_colors: np.ndarray
    official_points_master: np.ndarray | None
    official_colors: np.ndarray | None
    colors: np.ndarray
    metadata: dict[str, Any]


def _read_rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _read_dex_depth_m(path: Path) -> np.ndarray:
    return cv2.imread(str(path), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.001


def _decode_ho3d_depth_m(path: Path) -> np.ndarray:
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(path)
    if raw.ndim == 3:
        code = raw[:, :, 2].astype(np.uint32) + raw[:, :, 1].astype(np.uint32) * 256
    elif raw.ndim == 2:
        code = raw.astype(np.uint32)
    else:
        raise ValueError(f"Unexpected HO3D depth shape: {raw.shape}")
    return code.astype(np.float32) * 0.00012498664727900177


def _read_yaml(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return yaml.load(f, Loader=yaml.UnsafeLoader)


def _dex_intrinsics(root: Path, serial: str) -> np.ndarray:
    data = _read_yaml(root / "extracted/calibration/intrinsics" / f"{serial}_640x480.yml")
    color = data["color"]
    return np.array(
        [[color["fx"], 0.0, color["ppx"]], [0.0, color["fy"], color["ppy"]], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )


def _dex_extrinsics_cam_to_master(root: Path, extrinsics_id: str) -> dict[str, np.ndarray]:
    data = _read_yaml(root / "extracted/calibration" / f"extrinsics_{extrinsics_id}" / "extrinsics.yml")
    out: dict[str, np.ndarray] = {}
    for serial, vals in data["extrinsics"].items():
        out[str(serial)] = to_4x4(np.asarray(vals, dtype=np.float64).reshape(3, 4))
    return out


def _bbox_from_points(points_2d: np.ndarray, image_shape: tuple[int, int]) -> list[float]:
    pts = np.asarray(points_2d, dtype=np.float64).reshape(-1, 2)
    good = np.isfinite(pts).all(axis=1) & (pts[:, 0] >= 0) & (pts[:, 1] >= 0)
    if not np.any(good):
        h, w = image_shape
        return [0.0, 0.0, float(w - 1), float(h - 1)]
    pts = pts[good]
    return [float(pts[:, 0].min()), float(pts[:, 1].min()), float(pts[:, 0].max()), float(pts[:, 1].max())]


def _bbox_from_center_scale(center: np.ndarray, scale: float) -> list[float]:
    center = np.asarray(center, dtype=np.float64).reshape(2)
    half = float(scale) * 0.5
    return [float(center[0] - half), float(center[1] - half), float(center[0] + half), float(center[1] + half)]


def _project_points(points_cam: np.ndarray, k: np.ndarray) -> np.ndarray:
    pts = np.asarray(points_cam, dtype=np.float64).reshape(-1, 3)
    z = np.maximum(pts[:, 2], 1e-9)
    u = k[0, 0] * pts[:, 0] / z + k[0, 2]
    v = k[1, 1] * pts[:, 1] / z + k[1, 2]
    return np.stack([u, v], axis=1)


def _workspace_keep(master_points: np.ndarray, master_filter: dict[str, Any] | None) -> np.ndarray:
    if master_filter is None or master_points.shape[0] == 0:
        return np.ones((master_points.shape[0],), dtype=bool)
    if master_filter["type"] != "dex_ycb_official_apriltag_workspace":
        raise ValueError(f"Unknown master filter: {master_filter['type']}")
    t_master_to_tag = np.linalg.inv(master_filter["T_tag_to_master"])
    pts_tag = transform_points(t_master_to_tag, master_points)
    lim = master_filter["tag_lim"]
    return (
        np.isfinite(pts_tag).all(axis=1)
        & (pts_tag[:, 0] > lim[0])
        & (pts_tag[:, 0] < lim[1])
        & (pts_tag[:, 1] > lim[2])
        & (pts_tag[:, 1] < lim[3])
        & (pts_tag[:, 2] > lim[4])
        & (pts_tag[:, 2] < lim[5])
    )


def _raw_crop_region_mask(depth: np.ndarray, affine_a: np.ndarray, crop_size: int) -> np.ndarray:
    valid = np.isfinite(depth) & (depth > 0)
    ys, xs = np.nonzero(valid)
    if xs.size == 0:
        return valid
    pix = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones_like(xs, dtype=np.float64)], axis=0)
    uv = (np.asarray(affine_a, dtype=np.float64) @ pix)[:2]
    keep = (uv[0] >= 0.0) & (uv[0] < float(crop_size)) & (uv[1] >= 0.0) & (uv[1] < float(crop_size))
    mask = np.zeros_like(valid, dtype=bool)
    mask[ys[keep], xs[keep]] = True
    return mask


def _finalize_views(views: list[CropView]) -> list[CropView]:
    if not views:
        return views
    e1 = views[0].extrinsic_w2c
    for view in views:
        view.relative_extrinsic_to_first = view.extrinsic_w2c @ np.linalg.inv(e1)
        view.metadata["first_view_identity_error"] = float(np.linalg.norm(views[0].relative_extrinsic_to_first - np.eye(4))) if views[0].relative_extrinsic_to_first is not None else 0.0
    return views


def _make_crop_view(
    view_id: str,
    rgb: np.ndarray,
    depth: np.ndarray | None,
    original_k: np.ndarray,
    extrinsic_w2c: np.ndarray,
    bbox_xyxy: list[float],
    crop_size: int,
    expand: float,
    e_first_w2c: np.ndarray | None,
    crop_source: str,
    bbox_points_2d: np.ndarray | None = None,
    poem_bbox_center_scale: tuple[np.ndarray, float] | None = None,
    master_filter: dict[str, Any] | None = None,
    official_debug_crop_size: int | None = None,
) -> CropView:
    if poem_bbox_center_scale is not None:
        center, scale = poem_bbox_center_scale
        center = np.asarray(center, dtype=np.float64).reshape(2)
        a, crop_params = square_affine_from_center(float(center[0]), float(center[1]), float(scale), crop_size)
        bbox_xyxy = _bbox_from_center_scale(center, float(scale))
        crop_params["bbox_scale_source"] = "poem_v2_dataset_tar_expanded_scale"
        crop_params["bbox_expand_ratio_already_applied"] = True
    elif bbox_points_2d is None:
        a, crop_params = square_affine_from_bbox(bbox_xyxy, crop_size, expand=expand)
    else:
        a, crop_params = poem_affine_from_points(bbox_points_2d, crop_size, expand=expand)
        half = float(crop_params["L"]) * 0.5
        bbox_xyxy = [
            float(crop_params["cx"] - half),
            float(crop_params["cy"] - half),
            float(crop_params["cx"] + half),
            float(crop_params["cy"] + half),
        ]
    crop_rgb, crop_depth, inside = warp_rgb_depth_mask(rgb, depth, a, crop_size)
    k_crop = a @ original_k
    crop_mask = valid_depth_mask(crop_depth, inside) if crop_depth is not None else inside
    first = e_first_w2c if e_first_w2c is not None else extrinsic_w2c
    t_cam_to_master = np.linalg.inv(extrinsic_w2c)
    if crop_depth is not None:
        pts_cam, ys, xs = depth_to_camera_points(crop_depth, k_crop, crop_mask)
        pts_master_all = transform_points(t_cam_to_master, pts_cam)
        keep = _workspace_keep(pts_master_all, master_filter)
        point_mask = np.zeros_like(crop_mask, dtype=bool)
        point_mask[ys[keep], xs[keep]] = True
        pts_cam = pts_cam[keep]
        pts_master = pts_master_all[keep]
        pts_first = transform_points(first @ t_cam_to_master, pts_cam)
        colors = crop_rgb[ys[keep], xs[keep]].reshape(-1, 3).astype(np.uint8)
    else:
        point_mask = crop_mask
        pts_first = np.zeros((0, 3), dtype=np.float32)
        pts_master = np.zeros((0, 3), dtype=np.float32)
        colors = np.zeros((0, 3), dtype=np.uint8)
    if depth is not None:
        raw_region_mask = _raw_crop_region_mask(depth, a, crop_size)
        raw_cam, raw_ys, raw_xs = depth_to_camera_points(depth, original_k, raw_region_mask)
        crop_raw_region_points_master = transform_points(t_cam_to_master, raw_cam)
        crop_raw_region_colors = rgb[raw_ys, raw_xs].reshape(-1, 3).astype(np.uint8)
    else:
        raw_region_mask = np.zeros(rgb.shape[:2], dtype=bool)
        crop_raw_region_points_master = np.zeros((0, 3), dtype=np.float32)
        crop_raw_region_colors = np.zeros((0, 3), dtype=np.uint8)
    official_points_master = None
    official_colors = None
    if (
        official_debug_crop_size is not None
        and bbox_points_2d is not None
        and depth is not None
    ):
        a_dbg, dbg_params = poem_affine_from_points(bbox_points_2d, official_debug_crop_size, expand=expand)
        dbg_rgb, dbg_depth, dbg_inside = warp_rgb_depth_mask(rgb, depth, a_dbg, official_debug_crop_size)
        dbg_k = a_dbg @ original_k
        dbg_mask = valid_depth_mask(dbg_depth, dbg_inside)
        dbg_cam, dbg_cols = depth_to_camera_points_limited(dbg_depth, dbg_k, dbg_mask, dbg_rgb, max_points=60000)
        dbg_master_all = transform_points(t_cam_to_master, dbg_cam)
        dbg_keep = _workspace_keep(dbg_master_all, master_filter)
        official_points_master = dbg_master_all[dbg_keep]
        official_colors = None if dbg_cols is None else dbg_cols[dbg_keep]
    else:
        dbg_params = None
    valid_ratio = float(crop_mask.mean()) if crop_mask.size else 0.0
    pp_raw = original_k[:2, 2]
    pp_crop = k_crop[:2, 2]
    metadata = {
        "view_id": view_id,
        "crop_source": crop_source,
        "valid_depth_ratio": valid_ratio,
        "point_mask_ratio": float(point_mask.mean()) if point_mask.size else 0.0,
        "crop_raw_region_ratio_in_original": float(raw_region_mask.mean()) if raw_region_mask.size else 0.0,
        "crop_raw_region_points": int(crop_raw_region_points_master.shape[0]),
        "crop_warp_points": int(pts_master.shape[0]),
        "principal_point_offset_crop_from_center": [float(pp_crop[0] - crop_size / 2.0), float(pp_crop[1] - crop_size / 2.0)],
        "principal_point_raw": [float(pp_raw[0]), float(pp_raw[1])],
        "principal_point_crop": [float(pp_crop[0]), float(pp_crop[1])],
        "master_filter": None if master_filter is None else {"type": master_filter["type"], "tag_lim": master_filter["tag_lim"]},
        "official_debug_crop_size": official_debug_crop_size,
        "official_debug_crop_params": dbg_params,
    }
    return CropView(
        view_id=view_id,
        rgb=rgb,
        depth=depth,
        crop_rgb=crop_rgb,
        crop_depth=crop_depth,
        crop_mask=crop_mask,
        original_k=original_k,
        crop_k=k_crop,
        affine_a=a,
        extrinsic_w2c=extrinsic_w2c,
        t_cam_to_master=t_cam_to_master,
        relative_extrinsic_to_first=None,
        bbox_xyxy=[float(x) for x in bbox_xyxy],
        crop_params=crop_params,
        point_mask=point_mask,
        points_first=pts_first,
        points_master=pts_master,
        crop_raw_region_points_master=crop_raw_region_points_master,
        crop_raw_region_colors=crop_raw_region_colors,
        official_points_master=official_points_master,
        official_colors=official_colors,
        colors=colors,
        metadata=metadata,
    )


class DexYCBCropAdapter:
    dataset_name = "dexycb"

    def __init__(self, root: str | Path, crop_size: int = 518, bbox_expand: float = 2.0):
        self.root = Path(root)
        self.crop_size = int(crop_size)
        self.bbox_expand = float(bbox_expand)

    def load_example(self, cfg: dict[str, Any]) -> dict[str, Any]:
        seq_dir = self.root / cfg.get("root_subdir", "extracted") / cfg["subject"] / cfg["sequence"]
        frame_id = int(cfg["frame_id"])
        meta = _read_yaml(seq_dir / "meta.yml")
        cam_to_master = _dex_extrinsics_cam_to_master(self.root, str(meta["extrinsics"]))
        t_tag_to_master = cam_to_master["apriltag"]
        poem_views = list(cfg.get("poem_views") or [])
        poem_by_serial = {str(v["view_id"]): v for v in poem_views}
        serials = [str(v["view_id"]) for v in poem_views] if poem_views else [str(s) for s in meta["serials"]]
        views: list[CropView] = []
        e_first = None
        for serial in serials:
            k = _dex_intrinsics(self.root, serial)
            t_cam_to_master = cam_to_master[serial]
            e_w2c = np.linalg.inv(t_cam_to_master)
            rgb = _read_rgb(seq_dir / serial / f"color_{frame_id:06d}.jpg")
            depth = _read_dex_depth_m(seq_dir / serial / f"aligned_depth_to_color_{frame_id:06d}.png")
            poem_view = poem_by_serial.get(serial)
            if poem_view is not None:
                joints2d = None
                center = np.asarray(poem_view["bbox_center"], dtype=np.float32)
                scale = float(poem_view["bbox_scale"])
                bbox = _bbox_from_center_scale(center, scale)
                crop_source = "poem_v2_dataset_tar_bbox_center_scale"
                poem_center_scale = (center, scale)
            else:
                labels = np.load(seq_dir / serial / f"labels_{frame_id:06d}.npz")
                joints2d = labels["joint_2d"].reshape(-1, 2).astype(np.float32)
                if np.any(joints2d == -1):
                    raise ValueError(f"DexYCB sample has invalid joint_2d for {serial} frame {frame_id}")
                bbox = _bbox_from_points(joints2d, rgb.shape[:2])
                crop_source = "poem_v2_dexycb_joint2d_affine_crop_region"
                poem_center_scale = None
            if e_first is None:
                e_first = e_w2c
            master_filter = {
                "type": "dex_ycb_official_apriltag_workspace",
                "T_tag_to_master": t_tag_to_master,
                "tag_lim": DEX_OFFICIAL_TAG_LIM,
            }
            view = _make_crop_view(
                serial,
                rgb,
                depth,
                k,
                e_w2c,
                bbox,
                self.crop_size,
                self.bbox_expand,
                e_first,
                crop_source,
                bbox_points_2d=joints2d,
                poem_bbox_center_scale=poem_center_scale,
                master_filter=None,
                official_debug_crop_size=None,
            )
            views.append(view)
        _finalize_views(views)
        return {
            "dataset_name": self.dataset_name,
            "scene_id": f"{cfg['subject']}/{cfg['sequence']}",
            "frame_id": frame_id,
            "view_ids": serials,
            "has_camera": True,
            "has_depth": True,
            "has_point": True,
            "loss_masks": {"camera": True, "depth": True, "point": True},
            "views": views,
            "metadata": {
                "extrinsics_id": str(meta["extrinsics"]),
                "point_region": "crop",
                "bbox_source": "POEM-v2 dataset tar bbox_center/bbox_scale" if poem_views else "DexYCB raw joint_2d fallback",
                "point_region_source": "all valid POEM-style crop depth pixels; DexYCB aligned depth + official color K + official camera-to-master extrinsics",
                "crop_raw_region_source": "raw original depth pixels whose coordinates map inside the same POEM-style crop affine; deprojected with original K for sharp PLY inspection",
            },
        }


class HO3DCropAdapter:
    dataset_name = "ho3d"

    def __init__(self, root: str | Path, crop_size: int = 518, bbox_expand: float = 2.0):
        self.root = Path(root)
        self.crop_size = int(crop_size)
        self.bbox_expand = float(bbox_expand)

    def load_example(self, cfg: dict[str, Any]) -> dict[str, Any]:
        frame_id = int(cfg["frame_id"])
        base_sequence = cfg["base_sequence"]
        poem_views = list(cfg.get("poem_views") or [])
        poem_by_seq = {str(v["view_id"]): v for v in poem_views}
        view_sequences = [str(v["view_id"]) for v in poem_views] if poem_views else list(
            cfg.get("view_sequences") or [f"{base_sequence}{i}" for i in range(5)]
        )
        calib_dir = self.root / "calibration" / base_sequence / "calibration"
        cam_orders = [int(float(x)) for x in (calib_dir / "cam_orders.txt").read_text().split()]
        views: list[CropView] = []
        e_first = None
        for idx, seq in enumerate(view_sequences):
            with (self.root / "train" / seq / "meta" / f"{frame_id:04d}.pkl").open("rb") as f:
                meta = pickle.load(f)
            k = np.asarray(meta["camMat"], dtype=np.float64)
            rgb = _read_rgb(self.root / "train" / seq / "rgb" / f"{frame_id:04d}.jpg")
            depth = _decode_ho3d_depth_m(self.root / "train" / seq / "depth" / f"{frame_id:04d}.png")
            logical_idx = int(seq[-1]) if poem_views else idx
            true_cam_id = cam_orders[logical_idx]
            t_cam_to_master = to_4x4(np.loadtxt(calib_dir / f"trans_{true_cam_id}.txt"))
            e_w2c = np.linalg.inv(t_cam_to_master)
            poem_view = poem_by_seq.get(seq)
            if poem_view is not None:
                joints2d = None
                center = np.asarray(poem_view["bbox_center"], dtype=np.float32)
                scale = float(poem_view["bbox_scale"])
                bbox = _bbox_from_center_scale(center, scale)
                crop_source = "poem_v2_dataset_tar_bbox_center_scale"
                poem_center_scale = (center, scale)
            else:
                joints_ho3d = np.asarray(meta["handJoints3D"], dtype=np.float64)
                joints_cam = (HO3D_CAM_EXTR @ joints_ho3d.T).T
                joints2d = _project_points(joints_cam, k).astype(np.float32)
                bbox = _bbox_from_points(joints2d, rgb.shape[:2])
                crop_source = "poem_v2_ho3d_projected_handJoints3D_affine_crop_region"
                poem_center_scale = None
            if e_first is None:
                e_first = e_w2c
            view = _make_crop_view(
                seq,
                rgb,
                depth,
                k,
                e_w2c,
                bbox,
                self.crop_size,
                self.bbox_expand,
                e_first,
                crop_source,
                bbox_points_2d=joints2d,
                poem_bbox_center_scale=poem_center_scale,
                official_debug_crop_size=256,
            )
            view.metadata["logical_cam_id"] = logical_idx
            view.metadata["true_cam_id_from_cam_orders"] = true_cam_id
            views.append(view)
        _finalize_views(views)
        return {
            "dataset_name": self.dataset_name,
            "scene_id": base_sequence,
            "frame_id": frame_id,
            "view_ids": view_sequences,
            "has_camera": True,
            "has_depth": True,
            "has_point": True,
            "loss_masks": {"camera": True, "depth": True, "point": True},
            "views": views,
            "metadata": {
                "logical_to_true_cam_order": cam_orders,
                "point_region": "crop",
                "bbox_source": "POEM-v2 dataset tar bbox_center/bbox_scale" if poem_views else "HO3D projected handJoints3D fallback",
                "point_region_source": "all valid crop depth pixels; HO3D trans_i selected by cam_orders.txt",
            },
        }


def _nearest_hggt_depth(npz_path: Path) -> np.ndarray:
    data = np.load(npz_path)
    candidates: list[np.ndarray] = []
    for depth_key, opacity_key in [("hand_depth", "hand_opacity"), ("object_depth", "object_opacity")]:
        if depth_key not in data.files:
            continue
        depth = np.asarray(data[depth_key], dtype=np.float32)
        opacity = np.asarray(data[opacity_key], dtype=np.float32) if opacity_key in data.files else depth > 0
        if depth.ndim == 2:
            depth = depth[None, ...]
        elif depth.ndim == 3 and depth.shape[-1] <= 16:
            depth = np.moveaxis(depth, -1, 0)
        if opacity.ndim == 2:
            opacity = opacity[None, ...]
        elif opacity.ndim == 3 and opacity.shape[-1] <= 16:
            opacity = np.moveaxis(opacity, -1, 0)
        masked = np.where((opacity > 0.5) & np.isfinite(depth) & (depth > 0), depth, np.inf)
        candidates.append(masked)
    if not candidates:
        raise ValueError(f"No depth layers found in {npz_path}")
    stack = np.concatenate(candidates, axis=0)
    nearest = np.min(stack, axis=0)
    nearest[~np.isfinite(nearest)] = 0.0
    return nearest.astype(np.float32)


class HGGTSyntheticCropAdapter:
    dataset_name = "hggt_synthetic"

    def __init__(self, root: str | Path, crop_size: int = 518):
        self.root = Path(root)
        self.crop_size = int(crop_size)

    def load_example(self, cfg: dict[str, Any]) -> dict[str, Any]:
        seq_dir = self.root / cfg["scale"] / cfg["object_uuid"] / str(cfg["motion_id"]) / cfg["sequence"]
        image_paths = sorted((seq_dir / "images").glob("*.png"))
        intrinsics_path = seq_dir / "camera" / "intrinsics.txt"
        extrinsics_dir = seq_dir / "camera" / "extrinsics"
        has_camera = intrinsics_path.exists() and extrinsics_dir.exists()
        has_depth = (seq_dir / "multi_depth_gt").exists()
        if not has_camera:
            return {
                "dataset_name": self.dataset_name,
                "scene_id": str(seq_dir),
                "frame_id": cfg["sequence"],
                "view_ids": [p.stem for p in image_paths],
                "has_camera": False,
                "has_depth": bool(has_depth),
                "has_point": False,
                "loss_masks": {"camera": False, "depth": False, "point": False},
                "views": [],
                "metadata": {"reason": "missing camera/intrinsics or camera/extrinsics"},
            }
        k0 = np.loadtxt(intrinsics_path).astype(np.float64)
        views: list[CropView] = []
        e_first = None
        for img_path in image_paths:
            view_id = img_path.stem
            rgb = _read_rgb(img_path)
            h, w = rgb.shape[:2]
            depth = _nearest_hggt_depth(seq_dir / "multi_depth_gt" / f"{view_id}_multi_depth.npz") if has_depth else None
            e_w2c = to_4x4(np.loadtxt(extrinsics_dir / f"{view_id}.txt"))
            side = float(max(h, w))
            cx = (w - 1) / 2.0
            cy = (h - 1) / 2.0
            a, crop_params = square_affine_from_center(cx, cy, side, self.crop_size)
            crop_rgb, crop_depth, inside = warp_rgb_depth_mask(rgb, depth, a, self.crop_size)
            k_crop = a @ k0
            crop_mask = valid_depth_mask(crop_depth, inside) if crop_depth is not None else inside
            if e_first is None:
                e_first = e_w2c
            if crop_depth is not None:
                pts_cam, ys, xs = depth_to_camera_points(crop_depth, k_crop, crop_mask)
                t_cam_to_master = np.linalg.inv(e_w2c)
                pts_first = transform_points(e_first @ t_cam_to_master, pts_cam)
                pts_master = transform_points(t_cam_to_master, pts_cam)
                colors = crop_rgb[ys, xs].reshape(-1, 3).astype(np.uint8)
            else:
                t_cam_to_master = np.linalg.inv(e_w2c)
                pts_first = np.zeros((0, 3), dtype=np.float32)
                pts_master = np.zeros((0, 3), dtype=np.float32)
                colors = np.zeros((0, 3), dtype=np.uint8)
            view = CropView(
                view_id=view_id,
                rgb=rgb,
                depth=depth,
                crop_rgb=crop_rgb,
                crop_depth=crop_depth,
                crop_mask=crop_mask,
                original_k=k0.copy(),
                crop_k=k_crop,
                affine_a=a,
                extrinsic_w2c=e_w2c,
                t_cam_to_master=t_cam_to_master,
                relative_extrinsic_to_first=None,
                bbox_xyxy=[0.0, 0.0, float(w - 1), float(h - 1)],
                crop_params=crop_params,
                point_mask=crop_mask,
                points_first=pts_first,
                points_master=pts_master,
                crop_raw_region_points_master=pts_master,
                crop_raw_region_colors=colors,
                official_points_master=None,
                official_colors=None,
                colors=colors,
                metadata={
                    "view_id": view_id,
                    "crop_source": "hggt_full_image_square_resize",
                    "valid_depth_ratio": float(crop_mask.mean()) if crop_mask.size else 0.0,
                    "point_mask_ratio": float(crop_mask.mean()) if crop_mask.size else 0.0,
                    "principal_point_offset_crop_from_center": [
                        float(k_crop[0, 2] - self.crop_size / 2.0),
                        float(k_crop[1, 2] - self.crop_size / 2.0),
                    ],
                    "principal_point_raw": [float(k0[0, 2]), float(k0[1, 2])],
                    "principal_point_crop": [float(k_crop[0, 2]), float(k_crop[1, 2])],
                },
            )
            views.append(view)
        _finalize_views(views)
        return {
            "dataset_name": self.dataset_name,
            "scene_id": str(seq_dir.relative_to(self.root)),
            "frame_id": cfg["sequence"],
            "view_ids": [v.view_id for v in views],
            "has_camera": True,
            "has_depth": bool(has_depth),
            "has_point": bool(has_depth),
            "loss_masks": {"camera": True, "depth": bool(has_depth), "point": bool(has_depth)},
            "views": views,
        }
