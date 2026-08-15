from __future__ import annotations

import io
import json
import pickle
import tarfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .adapters import (
    HO3D_CAM_EXTR,
    CropView,
    _bbox_from_center_scale,
    _decode_ho3d_depth_m,
    _dex_extrinsics_cam_to_master,
    _dex_intrinsics,
    _nearest_hggt_depth,
    _project_points,
    _read_dex_depth_m,
    _read_rgb,
    _read_yaml,
    to_4x4,
)
from .geometry import depth_to_camera_points, transform_points
from .virtual_camera_crop import (
    transform_pixels_with_homography,
    virtual_camera_crop,
    virtualize_extrinsic_w2c,
)


def _make_virtual_view(
    view_id: str,
    rgb: np.ndarray,
    depth: np.ndarray | None,
    original_k: np.ndarray,
    extrinsic_w2c: np.ndarray,
    bbox_center: np.ndarray,
    bbox_scale: float,
    crop_size: int,
    e_first_virtual_w2c: np.ndarray | None,
    crop_source: str,
    raw_joints2d: np.ndarray | None = None,
    raw_joints_vis: np.ndarray | None = None,
) -> tuple[CropView, np.ndarray]:
    vc = virtual_camera_crop(rgb, depth, original_k, bbox_center, bbox_scale, crop_size=crop_size)
    e_virtual_w2c = virtualize_extrinsic_w2c(extrinsic_w2c, vc.q_orig_to_virt)
    e_first = e_virtual_w2c if e_first_virtual_w2c is None else e_first_virtual_w2c
    t_virtual_to_world = np.linalg.inv(e_virtual_w2c)
    if vc.crop_depth is not None:
        pts_cam, ys, xs = depth_to_camera_points(vc.crop_depth, vc.k_virt, vc.crop_mask)
        pts_first = transform_points(e_first @ t_virtual_to_world, pts_cam)
        pts_world = transform_points(t_virtual_to_world, pts_cam)
        colors = vc.crop_rgb[ys, xs].reshape(-1, 3).astype(np.uint8)
        point_mask = vc.crop_mask
    else:
        pts_first = np.zeros((0, 3), dtype=np.float32)
        pts_world = np.zeros((0, 3), dtype=np.float32)
        colors = np.zeros((0, 3), dtype=np.uint8)
        point_mask = np.zeros((crop_size, crop_size), dtype=bool)
    crop_joints2d = None
    if raw_joints2d is not None:
        crop_joints2d = transform_pixels_with_homography(raw_joints2d, vc.homography_raw_to_virt)
    metadata = dict(vc.metadata)
    metadata.update(
        {
            "view_id": str(view_id),
            "crop_source": crop_source,
            "contract": "centered_principal_point_virtual_camera",
            "raw_joints_2d": np.asarray(raw_joints2d, dtype=np.float32).tolist() if raw_joints2d is not None else None,
            "crop_joints_2d": crop_joints2d.tolist() if crop_joints2d is not None else None,
            "raw_joints_vis": np.asarray(raw_joints_vis).reshape(-1).astype(bool).tolist() if raw_joints_vis is not None else None,
            "valid_depth_ratio": float(vc.crop_mask.mean()) if vc.crop_mask.size else 0.0,
        }
    )
    view = CropView(
        view_id=str(view_id),
        rgb=rgb,
        depth=depth,
        crop_rgb=vc.crop_rgb,
        crop_depth=vc.crop_depth,
        crop_mask=vc.crop_mask,
        original_k=np.asarray(original_k, dtype=np.float64),
        crop_k=vc.k_virt,
        affine_a=vc.homography_raw_to_virt,
        extrinsic_w2c=e_virtual_w2c,
        t_cam_to_master=t_virtual_to_world,
        relative_extrinsic_to_first=None,
        bbox_xyxy=_bbox_from_center_scale(np.asarray(bbox_center, dtype=np.float64), float(bbox_scale)),
        crop_params={
            "mode": "centered_virtual_camera",
            "bbox_center": [float(x) for x in np.asarray(bbox_center).reshape(2)],
            "bbox_scale": float(bbox_scale),
        },
        point_mask=point_mask,
        points_first=pts_first,
        points_master=pts_world,
        crop_raw_region_points_master=pts_world,
        crop_raw_region_colors=colors,
        official_points_master=None,
        official_colors=None,
        colors=colors,
        metadata=metadata,
    )
    return view, e_virtual_w2c


def _finalize_virtual_views(views: list[CropView]) -> None:
    if not views:
        return
    e1 = views[0].extrinsic_w2c
    for view in views:
        view.relative_extrinsic_to_first = (view.extrinsic_w2c @ np.linalg.inv(e1)).astype(np.float32)
        view.metadata["relative_extrinsic_to_first"] = view.relative_extrinsic_to_first.tolist()
    views[0].metadata["first_view_identity_error"] = float(np.linalg.norm(views[0].relative_extrinsic_to_first - np.eye(4)))


def _poem_joint2d(view_record: dict[str, Any]) -> tuple[np.ndarray | None, np.ndarray | None]:
    j = view_record.get("joints_2d")
    v = view_record.get("joints_vis")
    joints = np.asarray(j, dtype=np.float32).reshape(-1, 2) if j is not None else None
    vis = np.asarray(v).reshape(-1).astype(bool) if v is not None else None
    return joints, vis


def _poem_joint3d(view_record: dict[str, Any]) -> np.ndarray | None:
    j = view_record.get("joints_3d")
    return np.asarray(j, dtype=np.float32).reshape(-1, 3) if j is not None else None


def _project_virtual_points(points_orig_cam: np.ndarray, q_orig_to_virt: np.ndarray, k_virt: np.ndarray) -> np.ndarray:
    pts_v = (np.asarray(q_orig_to_virt, dtype=np.float64) @ np.asarray(points_orig_cam, dtype=np.float64).reshape(-1, 3).T).T
    z = np.maximum(pts_v[:, 2], 1e-9)
    u = k_virt[0, 0] * pts_v[:, 0] / z + k_virt[0, 2]
    v = k_virt[1, 1] * pts_v[:, 1] / z + k_virt[1, 2]
    return np.stack([u, v], axis=1).astype(np.float32)


class DexYCBVirtualCropAdapter:
    dataset_name = "dexycb"

    def __init__(self, root: str | Path, crop_size: int = 518):
        self.root = Path(root)
        self.crop_size = int(crop_size)

    def load_example(self, cfg: dict[str, Any]) -> dict[str, Any]:
        poem_views = list(cfg.get("poem_views") or [])
        if not poem_views:
            raise ValueError("Virtual DexYCB crop requires POEM-v2 bbox_center/bbox_scale records.")
        seq_dir = self.root / cfg.get("root_subdir", "extracted") / cfg["subject"] / cfg["sequence"]
        frame_id = int(cfg["frame_id"])
        meta = _read_yaml(seq_dir / "meta.yml")
        cam_to_master = _dex_extrinsics_cam_to_master(self.root, str(meta["extrinsics"]))
        views: list[CropView] = []
        e_first_virtual = None
        for rec in poem_views:
            serial = str(rec["view_id"])
            k = _dex_intrinsics(self.root, serial)
            e_w2c = np.linalg.inv(cam_to_master[serial])
            rgb = _read_rgb(seq_dir / serial / f"color_{frame_id:06d}.jpg")
            depth = _read_dex_depth_m(seq_dir / serial / f"aligned_depth_to_color_{frame_id:06d}.png")
            joints2d, joints_vis = _poem_joint2d(rec)
            joints3d = _poem_joint3d(rec)
            view, e_virtual = _make_virtual_view(
                serial,
                rgb,
                depth,
                k,
                e_w2c,
                np.asarray(rec["bbox_center"], dtype=np.float32),
                float(rec["bbox_scale"]),
                self.crop_size,
                e_first_virtual,
                "poem_bbox_center_scale_centered_virtual_camera",
                raw_joints2d=joints2d,
                raw_joints_vis=joints_vis,
            )
            if joints2d is not None and joints3d is not None:
                proj = _project_virtual_points(joints3d, np.asarray(view.metadata["Q_orig_to_virt"]), view.crop_k)
                transformed = np.asarray(view.metadata["crop_joints_2d"], dtype=np.float32)
                err = np.linalg.norm(proj - transformed, axis=1)
                view.metadata["crop_joints_2d_from_3d"] = proj.tolist()
                view.metadata["gt_joints_reprojection_error_mean_px"] = float(np.nanmean(err))
                view.metadata["gt_joints_reprojection_error_max_px"] = float(np.nanmax(err))
            if e_first_virtual is None:
                e_first_virtual = e_virtual
            views.append(view)
        _finalize_virtual_views(views)
        return {
            "dataset_name": self.dataset_name,
            "scene_id": f"{cfg['subject']}/{cfg['sequence']}",
            "frame_id": frame_id,
            "view_ids": [v.view_id for v in views],
            "has_camera": True,
            "has_depth": True,
            "has_point": True,
            "loss_masks": {"camera": True, "depth": True, "point": True},
            "views": views,
            "metadata": {"bbox_source": "POEM-v2 bbox_center/bbox_scale", "crop_contract": "centered_virtual_camera"},
        }


class HO3DVirtualCropAdapter:
    dataset_name = "ho3d"

    def __init__(self, root: str | Path, crop_size: int = 518):
        self.root = Path(root)
        self.crop_size = int(crop_size)

    def load_example(self, cfg: dict[str, Any]) -> dict[str, Any]:
        poem_views = list(cfg.get("poem_views") or [])
        if not poem_views:
            raise ValueError("Virtual HO3D crop requires POEM-v2 bbox_center/bbox_scale records.")
        frame_id = int(cfg["frame_id"])
        base_sequence = cfg["base_sequence"]
        calib_dir = self.root / "calibration" / base_sequence / "calibration"
        cam_orders = [int(float(x)) for x in (calib_dir / "cam_orders.txt").read_text().split()]
        views: list[CropView] = []
        e_first_virtual = None
        for rec in poem_views:
            seq = str(rec["view_id"])
            with (self.root / "train" / seq / "meta" / f"{frame_id:04d}.pkl").open("rb") as f:
                meta = pickle.load(f)
            k = np.asarray(meta["camMat"], dtype=np.float64)
            rgb = _read_rgb(self.root / "train" / seq / "rgb" / f"{frame_id:04d}.jpg")
            depth = _decode_ho3d_depth_m(self.root / "train" / seq / "depth" / f"{frame_id:04d}.png")
            logical_idx = int(seq[-1])
            true_cam_id = cam_orders[logical_idx]
            e_w2c = np.linalg.inv(to_4x4(np.loadtxt(calib_dir / f"trans_{true_cam_id}.txt")))
            joints2d, joints_vis = _poem_joint2d(rec)
            joints3d = _poem_joint3d(rec)
            if joints2d is None and "handJoints3D" in meta:
                joints_cam = (HO3D_CAM_EXTR @ np.asarray(meta["handJoints3D"], dtype=np.float64).T).T
                joints2d = _project_points(joints_cam, k).astype(np.float32)
            view, e_virtual = _make_virtual_view(
                seq,
                rgb,
                depth,
                k,
                e_w2c,
                np.asarray(rec["bbox_center"], dtype=np.float32),
                float(rec["bbox_scale"]),
                self.crop_size,
                e_first_virtual,
                "poem_bbox_center_scale_centered_virtual_camera",
                raw_joints2d=joints2d,
                raw_joints_vis=joints_vis,
            )
            if joints2d is not None and joints3d is not None:
                proj = _project_virtual_points(joints3d, np.asarray(view.metadata["Q_orig_to_virt"]), view.crop_k)
                transformed = np.asarray(view.metadata["crop_joints_2d"], dtype=np.float32)
                err = np.linalg.norm(proj - transformed, axis=1)
                view.metadata["crop_joints_2d_from_3d"] = proj.tolist()
                view.metadata["gt_joints_reprojection_error_mean_px"] = float(np.nanmean(err))
                view.metadata["gt_joints_reprojection_error_max_px"] = float(np.nanmax(err))
            view.metadata["logical_cam_id"] = logical_idx
            view.metadata["true_cam_id_from_cam_orders"] = true_cam_id
            if e_first_virtual is None:
                e_first_virtual = e_virtual
            views.append(view)
        _finalize_virtual_views(views)
        return {
            "dataset_name": self.dataset_name,
            "scene_id": base_sequence,
            "frame_id": frame_id,
            "view_ids": [v.view_id for v in views],
            "has_camera": True,
            "has_depth": True,
            "has_point": True,
            "loss_masks": {"camera": True, "depth": True, "point": True},
            "views": views,
            "metadata": {
                "bbox_source": "POEM-v2 bbox_center/bbox_scale",
                "logical_to_true_cam_order": cam_orders,
                "crop_contract": "centered_virtual_camera",
            },
        }


class HGGTSyntheticVirtualCropAdapter:
    dataset_name = "hggt_synthetic"

    def __init__(self, root: str | Path, crop_size: int = 518):
        self.root = Path(root)
        self.crop_size = int(crop_size)

    def load_example(self, cfg: dict[str, Any]) -> dict[str, Any]:
        if "tar_path" in cfg:
            return self._load_tar_example(cfg)
        seq_dir = self.root / cfg["scale"] / cfg["object_uuid"] / str(cfg["motion_id"]) / cfg["sequence"]
        image_paths = sorted((seq_dir / "images").glob("*.png"))
        intrinsics_path = seq_dir / "camera" / "intrinsics.txt"
        extrinsics_dir = seq_dir / "camera" / "extrinsics"
        has_depth = (seq_dir / "multi_depth_gt").exists()
        if not image_paths or not intrinsics_path.exists() or not extrinsics_dir.exists():
            raise ValueError(f"HGGT synthetic sample lacks RGB/camera files: {seq_dir}")
        k0 = np.loadtxt(intrinsics_path).astype(np.float64)
        views: list[CropView] = []
        e_first_virtual = None
        for img_path in image_paths:
            view_id = img_path.stem
            rgb = _read_rgb(img_path)
            h, w = rgb.shape[:2]
            depth = _nearest_hggt_depth(seq_dir / "multi_depth_gt" / f"{view_id}_multi_depth.npz") if has_depth else None
            e_w2c = to_4x4(np.loadtxt(extrinsics_dir / f"{view_id}.txt"))
            center = np.array([(w - 1) / 2.0, (h - 1) / 2.0], dtype=np.float32)
            scale = float(max(h, w))
            view, e_virtual = _make_virtual_view(
                view_id,
                rgb,
                depth,
                k0,
                e_w2c,
                center,
                scale,
                self.crop_size,
                e_first_virtual,
                "hggt_full_image_centered_virtual_camera",
            )
            if e_first_virtual is None:
                e_first_virtual = e_virtual
            views.append(view)
        _finalize_virtual_views(views)
        info = json.loads((seq_dir / "info.json").read_text()) if (seq_dir / "info.json").exists() else {}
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
            "metadata": {
                "crop_contract": "centered_virtual_camera",
                "bbox_source": "full synthetic image; original intrinsics are already centered",
                "info_keys": sorted(info.keys()),
            },
        }

    def _load_tar_example(self, cfg: dict[str, Any]) -> dict[str, Any]:
        tar_path = Path(cfg["tar_path"])
        prefix = str(cfg["sequence_prefix"]).strip("/")
        scale = str(cfg.get("scale", tar_path.parent.name))
        with tarfile.open(tar_path, "r") as tf:
            names = set(tf.getnames())
            image_names = sorted(n for n in names if n.startswith(prefix + "/images/") and n.endswith(".png"))
            intrinsics_name = prefix + "/camera/intrinsics.txt"
            extrinsics_prefix = prefix + "/camera/extrinsics/"
            has_depth = any(n.startswith(prefix + "/multi_depth_gt/") and n.endswith("_multi_depth.npz") for n in names)
            if not image_names or intrinsics_name not in names:
                raise ValueError(f"HGGT synthetic tar sample lacks RGB/camera files: {tar_path}:{prefix}")
            k0 = _loadtxt_from_tar(tf, intrinsics_name)
            views: list[CropView] = []
            e_first_virtual = None
            for img_name in image_names:
                view_id = Path(img_name).stem
                rgb = _read_rgb_from_tar(tf, img_name)
                h, w = rgb.shape[:2]
                depth = None
                if has_depth:
                    depth_name = prefix + f"/multi_depth_gt/{view_id}_multi_depth.npz"
                    if depth_name in names:
                        depth = _nearest_hggt_depth_from_bytes(_read_member_bytes(tf, depth_name))
                extr_name = extrinsics_prefix + f"{view_id}.txt"
                if extr_name not in names:
                    raise ValueError(f"HGGT synthetic tar sample missing extrinsic {extr_name}")
                e_w2c = to_4x4(_loadtxt_from_tar(tf, extr_name))
                center = np.array([(w - 1) / 2.0, (h - 1) / 2.0], dtype=np.float32)
                scale_px = float(max(h, w))
                view, e_virtual = _make_virtual_view(
                    view_id,
                    rgb,
                    depth,
                    k0,
                    e_w2c,
                    center,
                    scale_px,
                    self.crop_size,
                    e_first_virtual,
                    "hggt_tar_full_image_centered_virtual_camera",
                )
                if e_first_virtual is None:
                    e_first_virtual = e_virtual
                views.append(view)
            _finalize_virtual_views(views)
            info_name = prefix + "/info.json"
            info = json.loads(_read_member_bytes(tf, info_name).decode("utf-8")) if info_name in names else {}
        return {
            "dataset_name": self.dataset_name,
            "scene_id": f"{scale}/{prefix}",
            "frame_id": Path(prefix).name,
            "view_ids": [v.view_id for v in views],
            "has_camera": True,
            "has_depth": bool(has_depth),
            "has_point": bool(has_depth),
            "loss_masks": {"camera": True, "depth": bool(has_depth), "point": bool(has_depth)},
            "views": views,
            "metadata": {
                "crop_contract": "centered_virtual_camera",
                "bbox_source": "full synthetic image; original intrinsics are already centered",
                "storage": "tar_shard",
                "tar_path": str(tar_path),
                "sequence_prefix": prefix,
                "info_keys": sorted(info.keys()),
            },
        }


def _read_member_bytes(tf: tarfile.TarFile, name: str) -> bytes:
    f = tf.extractfile(name)
    if f is None:
        raise FileNotFoundError(name)
    return f.read()


def _loadtxt_from_tar(tf: tarfile.TarFile, name: str) -> np.ndarray:
    return np.loadtxt(io.StringIO(_read_member_bytes(tf, name).decode("utf-8"))).astype(np.float64)


def _read_rgb_from_tar(tf: tarfile.TarFile, name: str) -> np.ndarray:
    data = np.frombuffer(_read_member_bytes(tf, name), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not decode image member {name}")
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return img


def _nearest_hggt_depth_from_bytes(data: bytes) -> np.ndarray:
    z = np.load(io.BytesIO(data))
    candidates: list[np.ndarray] = []
    for depth_key, opacity_key in [("hand_depth", "hand_opacity"), ("object_depth", "object_opacity")]:
        if depth_key not in z.files:
            continue
        depth = np.asarray(z[depth_key], dtype=np.float32)
        opacity = np.asarray(z[opacity_key], dtype=np.float32) if opacity_key in z.files else depth > 0
        if depth.ndim == 2:
            depth = depth[None, ...]
        elif depth.ndim == 3 and depth.shape[-1] <= 16:
            depth = np.moveaxis(depth, -1, 0)
        if opacity.ndim == 2:
            opacity = opacity[None, ...]
        elif opacity.ndim == 3 and opacity.shape[-1] <= 16:
            opacity = np.moveaxis(opacity, -1, 0)
        candidates.append(np.where((opacity > 0.5) & np.isfinite(depth) & (depth > 0), depth, np.inf))
    if not candidates:
        raise ValueError("No HGGT synthetic depth layers found")
    nearest = np.min(np.concatenate(candidates, axis=0), axis=0)
    nearest[~np.isfinite(nearest)] = 0.0
    return nearest.astype(np.float32)
