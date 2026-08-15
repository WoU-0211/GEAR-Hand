from __future__ import annotations

import io
import json
import pickle
import random
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import Dataset

from gear_hand.geometry_retargeting.geometry import square_affine_from_center, square_affine_from_bbox, warp_rgb_depth_mask
from gear_hand.reconstruction.mano_wrapper import MANOWrapper
from gear_hand.reconstruction.virtual_crop import (
    rotate_global_orient_axis_angle,
    rotate_points,
    transform_pixels_with_homography,
    virtual_camera_crop_rgb,
    virtualize_extrinsic_w2c,
)


@dataclass(frozen=True)
class POEMSampleSpec:
    dataset_name: str
    tar_path: str
    key: str


_TAR_MEMBER_CACHE: dict[str, dict[str, tarfile.TarInfo]] = {}
_TAR_LABEL_KEYS_CACHE: dict[str, list[str]] = {}
_HGGT_VIEW_COUNT_CACHE: dict[str, int] = {}


def _tar_cache_key(tar_path: str | Path) -> str:
    return str(Path(tar_path).resolve())


def _member_index(tar_path: str | Path) -> dict[str, tarfile.TarInfo]:
    """Cache tar member offsets so per-sample reads do not rescan full shards."""
    cache_key = _tar_cache_key(tar_path)
    cached = _TAR_MEMBER_CACHE.get(cache_key)
    if cached is not None:
        return cached
    members: dict[str, tarfile.TarInfo] = {}
    label_keys: list[str] = []
    with tarfile.open(cache_key, "r") as tf:
        for member in tf:
            if not member.isfile():
                continue
            members[member.name] = member
            if member.name.endswith(".label.pyd"):
                label_keys.append(member.name[:-len(".label.pyd")])
    _TAR_MEMBER_CACHE[cache_key] = members
    _TAR_LABEL_KEYS_CACHE[cache_key] = label_keys
    return members


def _get_cached_member(tf: tarfile.TarFile, member_name: str) -> tarfile.TarInfo:
    try:
        return _member_index(tf.name)[member_name]
    except KeyError as exc:
        raise KeyError(f"{member_name} not found in {tf.name}") from exc


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_label_from_tar(tf: tarfile.TarFile, key: str) -> dict[str, Any]:
    member_name = f"{key}.label.pyd"
    member = _get_cached_member(tf, member_name)
    f = tf.extractfile(member)
    if f is None:
        raise RuntimeError(f"Unable to extract {member_name}")
    return pickle.load(f)


def _load_image_from_tar(tf: tarfile.TarFile, key: str, view_idx: int) -> np.ndarray:
    for ext in ("jpg", "png", "jpeg"):
        name = f"{key}.image_{view_idx}.{ext}"
        try:
            member = _get_cached_member(tf, name)
        except KeyError:
            continue
        f = tf.extractfile(member)
        if f is None:
            continue
        img = Image.open(io.BytesIO(f.read())).convert("RGB")
        return np.asarray(img)
    raise FileNotFoundError(f"No image_{view_idx} for key {key} in {tf.name}")


def _iter_label_members(tar_path: Path) -> Iterable[str]:
    cache_key = _tar_cache_key(tar_path)
    _member_index(cache_key)
    yield from _TAR_LABEL_KEYS_CACHE[cache_key]


def _manifest_specs(dataset_name: str, manifest_path: str | Path, root: Path | None = None) -> list[POEMSampleSpec]:
    specs: list[POEMSampleSpec] = []
    path = Path(manifest_path)
    if not path.exists():
        raise FileNotFoundError(f"{dataset_name} subset manifest not found: {path}")
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        key = str(row.get("key") or row.get("sample_key") or row.get("wds_key") or "").strip()
        if not key and row.get("label_member"):
            key = str(row["label_member"]).removesuffix(".label.pyd")
        tar_value = row.get("tar_path")
        if tar_value:
            tar_path = Path(str(tar_value))
        elif row.get("tar_name") and root is not None:
            tar_path = root / str(row["tar_name"])
        else:
            raise KeyError(f"{dataset_name} manifest {path}:{line_no} lacks tar_path/tar_name")
        if not key:
            raise KeyError(f"{dataset_name} manifest {path}:{line_no} lacks key/label_member")
        if not tar_path.exists():
            raise FileNotFoundError(f"{dataset_name} manifest {path}:{line_no} tar not found: {tar_path}")
        specs.append(POEMSampleSpec(dataset_name, str(tar_path), key))
    if not specs:
        raise RuntimeError(f"{dataset_name} subset manifest is empty: {path}")
    return specs


def _glob_wds_tars(root: Path, default_pattern: str, cfg: dict[str, Any], dataset_name: str, split: str) -> list[Path]:
    pattern_key = f"{dataset_name}_{split}"
    pattern = str(cfg.get("data", {}).get("tar_patterns", {}).get(pattern_key, default_pattern))
    paths = sorted(root.glob(pattern))
    if not paths and pattern == default_pattern:
        paths = sorted(root.glob(f"*_{split}-*.tar"))
    return paths


def build_poem_index(cfg: dict[str, Any], split: str = "train") -> list[POEMSampleSpec]:
    data_cfg = cfg["data"]
    roots = data_cfg["roots"]
    datasets = data_cfg.get("datasets", ["dexycb", "ho3d"])
    subset_manifests = data_cfg.get("subset_manifests", {}) or {}
    specs: list[POEMSampleSpec] = []
    if "dexycb" in datasets:
        root = Path(roots["dexycb_mv"])
        pattern = f"DexYCB_mv_{split}-*.tar" if split != "val" else "DexYCB_mv_val-*.tar"
        if split == "train":
            pattern = "DexYCB_mv_train-*.tar"
        for tar_path in sorted(root.glob(pattern)):
            for key in _iter_label_members(tar_path):
                specs.append(POEMSampleSpec("dexycb", str(tar_path), key))
    if "ho3d" in datasets:
        root_key = "ho3d_mv" if split == "train" else "ho3d_mv_test"
        root = Path(roots[root_key])
        pattern = "HO3D_mv_train-*.tar" if split == "train" else "HO3D_mv_test-*.tar"
        for tar_path in sorted(root.glob(pattern)):
            for key in _iter_label_members(tar_path):
                specs.append(POEMSampleSpec("ho3d", str(tar_path), key))
    if "oakink" in datasets:
        root = Path(roots["oakink_mv"])
        manifest = subset_manifests.get("oakink") if split == "train" else None
        if manifest:
            specs.extend(_manifest_specs("oakink", manifest, root=root))
        else:
            pattern = "Oakink_mv_train+val-*.tar" if split == "train" else "Oakink_mv_test-*.tar"
            for tar_path in sorted(root.glob(pattern)):
                for key in _iter_label_members(tar_path):
                    specs.append(POEMSampleSpec("oakink", str(tar_path), key))
    if "interhand" in datasets:
        root = Path(roots["interhand_mv"])
        pattern = "Interhand_mv_train-*.tar" if split == "train" else "Interhand_mv_val-*.tar"
        for tar_path in sorted(root.glob(pattern)):
            for key in _iter_label_members(tar_path):
                specs.append(POEMSampleSpec("interhand", str(tar_path), key))
    if "arctic" in datasets:
        root = Path(roots["arctic_mv"])
        default_pattern = "Arctic_mv_train-*.tar" if split == "train" else "Arctic_mv_test-*.tar"
        for tar_path in _glob_wds_tars(root, default_pattern, cfg, "arctic", split):
            for key in _iter_label_members(tar_path):
                specs.append(POEMSampleSpec("arctic", str(tar_path), key))
    if "freihand" in datasets:
        root = Path(roots["freihand_mv"])
        pattern = "Freihand_mv_train-*.tar" if split == "train" else "Freihand_mv_test-*.tar"
        for tar_path in sorted(root.glob(pattern)):
            for key in _iter_label_members(tar_path):
                specs.append(POEMSampleSpec("freihand", str(tar_path), key))
    if "hggt_synthetic" in datasets:
        root = Path(roots["hggt_synthetic"])
        split_name = "train" if split == "train" else "test"
        split_path = root / "splits" / f"{split_name}.txt"
        if split_path.exists():
            for line in split_path.read_text().splitlines():
                rel = line.strip().strip("/")
                if rel and (root / rel).is_dir():
                    specs.append(POEMSampleSpec("hggt_synthetic", str(root), rel))
        else:
            for seq_dir in sorted(root.glob("*/*/*/sequence_*")):
                specs.append(POEMSampleSpec("hggt_synthetic", str(root), str(seq_dir.relative_to(root))))
    max_samples = int(data_cfg.get("max_samples", 0) or 0)
    if max_samples > 0:
        specs = specs[:max_samples]
    if not specs:
        raise RuntimeError(f"No POEM-v2 WDS samples found for split={split}")
    return specs


def _hggt_sequence_dir(spec: POEMSampleSpec) -> Path:
    return Path(spec.tar_path) / spec.key


def _hggt_num_views(spec: POEMSampleSpec) -> int:
    seq_dir = _hggt_sequence_dir(spec)
    cache_key = str(seq_dir)
    cached = _HGGT_VIEW_COUNT_CACHE.get(cache_key)
    if cached is not None:
        return cached
    n = len(list((seq_dir / "images").glob("*.png")))
    _HGGT_VIEW_COUNT_CACHE[cache_key] = n
    return n


def _load_hggt_image(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def _as_array_list(x: Any, n: int | None = None) -> list[Any]:
    if isinstance(x, list):
        out = x
    elif isinstance(x, tuple):
        out = list(x)
    else:
        arr = np.asarray(x)
        if arr.ndim == 0:
            out = [arr]
        else:
            out = [arr[i] for i in range(arr.shape[0])]
    if n is not None:
        return out[:n]
    return out


def _bbox_from_center_scale(center: np.ndarray, scale: float) -> list[float]:
    cx, cy = float(center[0]), float(center[1])
    half = float(scale) * 0.5
    return [cx - half, cy - half, cx + half, cy + half]


def _crop_view_affine(
    image: np.ndarray,
    k: np.ndarray,
    center: np.ndarray,
    scale: float,
    crop_size: int,
    bbox_expand: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    bbox = _bbox_from_center_scale(center, scale)
    a, _ = square_affine_from_bbox(bbox, crop_size=crop_size, expand=bbox_expand)
    crop_rgb, _, _ = warp_rgb_depth_mask(image, None, a, crop_size)
    k_crop = a @ np.asarray(k, dtype=np.float64)
    return crop_rgb, k_crop.astype(np.float32), a.astype(np.float32)


def _is_virtual_crop_mode(crop_mode: str) -> bool:
    return str(crop_mode).lower() in {"virtual_camera", "centered_virtual_camera", "centered_virtual_crop"}


def _poem_cam_extr_is_w2c(dataset_name: str) -> bool:
    """Return True when POEM WDS cam_extr already maps world to camera.

    DexYCB/HO3D shards used by the original adapter store camera-to-world
    extrinsics.  OakInk and InterHand shards store per-view camera-frame MANO
    labels with world-to-camera extrinsics; treating them as c2w produces
    hundreds-of-pixels reprojection errors.
    """
    return str(dataset_name).lower() in {"oakink", "interhand", "arctic"}


def _poem_mano_convention_flat_hand_mean(dataset_name: str, default: bool = True) -> bool:
    """Return the MANO flat_hand_mean convention used by POEM WDS parameters."""
    if str(dataset_name).lower() in {"interhand", "arctic"}:
        return False
    return bool(default)


def _poem_use_mano_parameter_loss(dataset_name: str, dataset_flat_hand_mean: bool, model_flat_hand_mean: bool) -> bool:
    """Use MANO parameter loss only when label and model conventions match."""
    if str(dataset_name).lower() in {"interhand"}:
        return False
    return bool(dataset_flat_hand_mean) == bool(model_flat_hand_mean)


def _crop_view(
    image: np.ndarray,
    k: np.ndarray,
    center: np.ndarray,
    scale: float,
    crop_size: int,
    bbox_expand: float,
    crop_mode: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if _is_virtual_crop_mode(crop_mode):
        vc = virtual_camera_crop_rgb(image, k, center, scale, crop_size=crop_size)
        return (
            vc.crop_rgb,
            vc.k_virt.astype(np.float32),
            vc.homography_raw_to_virt.astype(np.float32),
            vc.q_orig_to_virt.astype(np.float32),
        )
    crop_rgb, k_crop, a = _crop_view_affine(image, k, center, scale, crop_size, bbox_expand)
    return crop_rgb, k_crop, a, np.eye(3, dtype=np.float32)


def _transform_points(t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, dtype=np.float64).reshape(-1, 3)
    pts_h = np.concatenate([pts, np.ones((pts.shape[0], 1), dtype=np.float64)], axis=1)
    return (np.asarray(t, dtype=np.float64) @ pts_h.T)[:3].T.astype(np.float32)


def _project(points: np.ndarray, k: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    z = np.clip(pts[:, 2:3], 1e-6, None)
    uv = pts[:, :2] / z
    fx, fy = k[0, 0], k[1, 1]
    cx, cy = k[0, 2], k[1, 2]
    return np.stack([uv[:, 0] * fx + cx, uv[:, 1] * fy + cy], axis=-1).astype(np.float32)


def _select_indices(
    num_views: int,
    dataset_name: str,
    cfg: dict[str, Any],
    train: bool,
    rng: random.Random,
    requested_views: int | None = None,
) -> list[int]:
    if not train:
        return list(range(num_views))
    if requested_views is not None:
        n = min(max(1, int(requested_views)), num_views)
    else:
        choices = cfg["data"].get("random_view_choices", {}).get(dataset_name, list(range(1, num_views + 1)))
        choices = [int(v) for v in choices if 1 <= int(v) <= num_views]
        if not choices:
            choices = [num_views]
        n = rng.choice(choices)
    idxs = list(range(num_views))
    rng.shuffle(idxs)
    idxs = idxs[:n]
    rng.shuffle(idxs)
    return idxs


class POEMHandCropDataset(Dataset):
    """POEM-v2 WDS hand-crop dataset used by GEAR-Hand.

    This reads the official POEM-v2 multiview tars directly. It uses the tar images,
    crop bbox center/scale and labels, so it does not require raw DexYCB/HO3D paths.
    """

    def __init__(self, cfg: dict[str, Any], split: str = "train", max_steps: int | None = None):
        self.cfg = cfg
        self.split = split
        self.specs = build_poem_index(cfg, split=split)
        self.specs_by_dataset: dict[str, list[POEMSampleSpec]] = {}
        for spec in self.specs:
            self.specs_by_dataset.setdefault(spec.dataset_name, []).append(spec)
        self.crop_size = int(cfg["image"].get("crop_size", 518))
        self.bbox_expand = float(cfg["image"].get("bbox_expand", 1.0))
        self.crop_mode = str(
            cfg.get("image", {}).get("crop_mode", cfg.get("preprocess", {}).get("crop_mode", "affine"))
        )
        self.use_virtual_crop = _is_virtual_crop_mode(self.crop_mode)
        self.seed = int(cfg.get("training", {}).get("seed", 2027))
        self.train = split == "train"
        self._mano_cpu: MANOWrapper | None = None
        if max_steps is not None and self.train:
            self.length = int(max_steps) * int(cfg.get("training", {}).get("batch_size", 1))
        else:
            self.length = int(cfg.get("data", {}).get("samples_per_epoch", 0) or len(self.specs)) if self.train else len(self.specs)
        self.length = max(self.length, 1)
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int | tuple[int, ...]) -> dict[str, Any]:
        requested_views = None
        requested_dataset = None
        if isinstance(idx, (tuple, list)):
            idx_tuple = tuple(idx)
            idx, requested_views = int(idx_tuple[0]), int(idx_tuple[1])
            if len(idx_tuple) >= 3:
                requested_dataset = str(idx_tuple[2])
        rng = random.Random(self.seed + self.epoch * max(1, self.length) + int(idx))
        pool = self.specs
        if self.train and requested_dataset:
            pool = self.specs_by_dataset.get(requested_dataset, [])
            if not pool:
                raise KeyError(f"No POEM specs available for requested dataset {requested_dataset!r}")
        spec = pool[rng.randrange(len(pool))] if self.train else self.specs[int(idx) % len(self.specs)]
        if self.train and requested_views is not None:
            # Dynamic image-budget batches request a fixed view count for every
            # sample in the micro-batch.  When the sampler also requests a
            # dataset, retry only within that dataset so high-view batches do not
            # silently change the DexYCB/HO3D mixture.
            for _ in range(128):
                candidate = pool[rng.randrange(len(pool))]
                if candidate.dataset_name == "hggt_synthetic":
                    n_views = _hggt_num_views(candidate)
                    if n_views >= int(requested_views):
                        indices = _select_indices(n_views, candidate.dataset_name, self.cfg, self.train, rng, requested_views)
                        return self._make_hggt_synthetic_sample(candidate, indices)
                    continue
                with tarfile.open(candidate.tar_path, "r") as tf:
                    label = _load_label_from_tar(tf, candidate.key)
                    n_views = len(_as_array_list(label.get("cam_intr", [])))
                    if n_views <= 0:
                        n_views = sum(1 for m in _member_index(candidate.tar_path) if m.startswith(candidate.key + ".image_"))
                    if n_views >= int(requested_views):
                        indices = _select_indices(n_views, candidate.dataset_name, self.cfg, self.train, rng, requested_views)
                        return self._make_sample(tf, candidate, label, indices)
        if spec.dataset_name == "hggt_synthetic":
            n_views = _hggt_num_views(spec)
            indices = _select_indices(n_views, spec.dataset_name, self.cfg, self.train, rng, requested_views)
            return self._make_hggt_synthetic_sample(spec, indices)
        with tarfile.open(spec.tar_path, "r") as tf:
            label = _load_label_from_tar(tf, spec.key)
            n_views = len(_as_array_list(label.get("cam_intr", [])))
            if n_views <= 0:
                n_views = sum(1 for m in _member_index(spec.tar_path) if m.startswith(spec.key + ".image_"))
            indices = _select_indices(n_views, spec.dataset_name, self.cfg, self.train, rng, requested_views)
            return self._make_sample(tf, spec, label, indices)

    def _get_mano_cpu(self) -> MANOWrapper:
        if self._mano_cpu is None:
            mano_cfg = self.cfg.get("mano", {})
            self._mano_cpu = MANOWrapper(
                mano_cfg.get("assets_root", "assets/mano_v1_2"),
                allow_mock=bool(mano_cfg.get("allow_mock", False)),
                flat_hand_mean=bool(mano_cfg.get("flat_hand_mean", True)),
            ).eval()
        return self._mano_cpu

    def _make_hggt_synthetic_sample(self, spec: POEMSampleSpec, indices: list[int]) -> dict[str, Any]:
        seq_dir = _hggt_sequence_dir(spec)
        image_paths = sorted((seq_dir / "images").glob("*.png"))
        if not image_paths:
            raise FileNotFoundError(f"No HGGT synthetic images found under {seq_dir / 'images'}")
        intrinsics_path = seq_dir / "camera" / "intrinsics.txt"
        extrinsics_dir = seq_dir / "camera" / "extrinsics"
        info_path = seq_dir / "info.json"
        if not intrinsics_path.exists() or not extrinsics_dir.exists() or not info_path.exists():
            raise FileNotFoundError(f"HGGT synthetic sample lacks camera/info files: {seq_dir}")

        k0 = np.loadtxt(intrinsics_path).astype(np.float32)
        info = json.loads(info_path.read_text())
        mano_params = info.get("mano_params", {})
        pose_world = np.concatenate(
            [
                np.asarray(mano_params["global_orient"], dtype=np.float32).reshape(3),
                np.asarray(mano_params["hand_pose"], dtype=np.float32).reshape(45),
            ],
            axis=0,
        )
        betas = np.asarray(mano_params["betas"], dtype=np.float32).reshape(10)
        transl_world = np.asarray(mano_params["transl"], dtype=np.float32).reshape(3)

        with torch.no_grad():
            mano_out = self._get_mano_cpu()(
                torch.from_numpy(pose_world[None]),
                torch.from_numpy(betas[None]),
                transl=torch.from_numpy(transl_world[None]),
            )
        verts_world = mano_out["verts"][0].detach().cpu().numpy().astype(np.float32)
        joints_world = mano_out["joints"][0].detach().cpu().numpy().astype(np.float32)

        crop_images: list[np.ndarray] = []
        crop_intr: list[np.ndarray] = []
        rel_extr: list[np.ndarray] = []
        virtual_w2c: list[np.ndarray] = []
        view_ids: list[str] = []

        for i in indices:
            img_path = image_paths[i]
            view_id = img_path.stem
            img = _load_hggt_image(img_path)
            h, w = img.shape[:2]
            center = np.array([(w - 1) / 2.0, (h - 1) / 2.0], dtype=np.float32)
            scale = float(max(h, w))
            crop_rgb, k_crop, _a, q = _crop_view(
                img, k0, center, scale, self.crop_size, self.bbox_expand, self.crop_mode
            )
            e_w2c = np.loadtxt(extrinsics_dir / f"{view_id}.txt").astype(np.float32)
            if e_w2c.shape == (3, 4):
                e4 = np.eye(4, dtype=np.float32)
                e4[:3, :4] = e_w2c
                e_w2c = e4
            if self.use_virtual_crop:
                e_virtual = virtualize_extrinsic_w2c(e_w2c, q).astype(np.float32)
            else:
                e_virtual = e_w2c.astype(np.float32)
            crop_images.append(np.moveaxis(crop_rgb.astype(np.float32) / 255.0, -1, 0))
            crop_intr.append(k_crop.astype(np.float32))
            virtual_w2c.append(e_virtual)
            view_ids.append(view_id)

        e_first = np.asarray(virtual_w2c[0], dtype=np.float64)
        for e_w2c in virtual_w2c:
            rel = np.asarray(e_w2c, dtype=np.float64) @ np.linalg.inv(e_first)
            rel_extr.append(rel.astype(np.float32))

        target_verts = _transform_points(e_first, verts_world)
        target_joints = _transform_points(e_first, joints_world)
        mano_pose = pose_world.copy()
        mano_pose[:3] = rotate_global_orient_axis_angle(mano_pose[:3], e_first[:3, :3])

        joints2d_crop: list[np.ndarray] = []
        joints_vis_crop: list[np.ndarray] = []
        for k_crop, rel in zip(crop_intr, rel_extr):
            joints_view = _transform_points(rel, target_joints)
            j2d = _project(joints_view, k_crop)
            z = joints_view[:, 2]
            inside = (
                (z > 1e-6)
                & np.isfinite(j2d).all(axis=1)
                & (j2d[:, 0] >= 0.0)
                & (j2d[:, 0] < float(self.crop_size))
                & (j2d[:, 1] >= 0.0)
                & (j2d[:, 1] < float(self.crop_size))
            )
            joints2d_crop.append(j2d.astype(np.float32))
            joints_vis_crop.append(inside.astype(bool))

        return {
            "images": torch.from_numpy(np.stack(crop_images, axis=0).astype(np.float32)),
            "intrinsics": torch.from_numpy(np.stack(crop_intr, axis=0).astype(np.float32)),
            "extrinsics_w2c": torch.from_numpy(np.stack(rel_extr, axis=0).astype(np.float32)),
            "target_joints_2d": torch.from_numpy(np.stack(joints2d_crop, axis=0).astype(np.float32)),
            "target_joints_2d_vis": torch.from_numpy(np.stack(joints_vis_crop, axis=0).astype(bool)),
            "target_joints_3d": torch.from_numpy(target_joints.astype(np.float32)),
            "target_verts_3d": torch.from_numpy(target_verts.astype(np.float32)),
            "mano_pose": torch.from_numpy(mano_pose.astype(np.float32)),
            "mano_shape": torch.from_numpy(betas.astype(np.float32)),
            "has_mano": torch.tensor(True, dtype=torch.bool),
            "mano_convention_flat_hand_mean": torch.tensor(
                bool(self.cfg.get("mano", {}).get("flat_hand_mean", True)),
                dtype=torch.bool,
            ),
            "mano_param_loss_mask": torch.tensor(True, dtype=torch.bool),
            "view_mask": torch.ones(len(indices), dtype=torch.bool),
            "dataset_name": spec.dataset_name,
            "scene_id": spec.key,
            "frame_id": Path(spec.key).name,
            "view_ids": view_ids,
        }

    def _make_sample(self, tf: tarfile.TarFile, spec: POEMSampleSpec, label: dict[str, Any], indices: list[int]) -> dict[str, Any]:
        crop_images: list[np.ndarray] = []
        crop_intr: list[np.ndarray] = []
        affine: list[np.ndarray] = []
        extr_raw: list[np.ndarray] = []
        virtual_w2c: list[np.ndarray] = []
        q_orig_to_virt: list[np.ndarray] = []
        joints2d_crop: list[np.ndarray] = []
        view_ids: list[str] = []
        cam_intr_list = _as_array_list(label["cam_intr"])
        cam_extr_list = _as_array_list(label["cam_extr"])
        bbox_centers = _as_array_list(label.get("bbox_center", label.get("target_bbox_center")))
        bbox_scales = _as_array_list(label.get("bbox_scale", label.get("target_bbox_scale")))
        serials = _as_array_list(label.get("cam_serial", list(range(len(cam_intr_list)))))
        raw_joints2d = label.get("joints_2d", label.get("target_joints_2d"))
        raw_joints2d_list = _as_array_list(raw_joints2d) if raw_joints2d is not None else [None] * len(cam_intr_list)
        raw_joints_vis = label.get("joints_vis", label.get("target_joints_vis"))
        raw_joints_vis_list = _as_array_list(raw_joints_vis) if raw_joints_vis is not None else [None] * len(cam_intr_list)
        joints_vis_crop: list[np.ndarray] = []
        extr_is_w2c = _poem_cam_extr_is_w2c(spec.dataset_name)
        model_flat_hand_mean = bool(self.cfg.get("mano", {}).get("flat_hand_mean", True))
        dataset_flat_hand_mean = _poem_mano_convention_flat_hand_mean(spec.dataset_name, model_flat_hand_mean)
        mano_param_loss_mask = _poem_use_mano_parameter_loss(
            spec.dataset_name,
            dataset_flat_hand_mean,
            model_flat_hand_mean,
        )
        for i in indices:
            img = _load_image_from_tar(tf, spec.key, i)
            k = np.asarray(cam_intr_list[i], dtype=np.float32)
            e = np.asarray(cam_extr_list[i], dtype=np.float32)
            if e.shape == (3, 4):
                e4 = np.eye(4, dtype=np.float32)
                e4[:3, :4] = e
                e = e4
            center = np.asarray(bbox_centers[i], dtype=np.float32).reshape(2)
            scale = float(np.asarray(bbox_scales[i]).reshape(-1)[0])
            crop_rgb, k_crop, a, q = _crop_view(
                img, k, center, scale, self.crop_size, self.bbox_expand, self.crop_mode
            )
            crop_images.append(np.moveaxis(crop_rgb.astype(np.float32) / 255.0, -1, 0))
            crop_intr.append(k_crop)
            affine.append(a)
            extr_raw.append(e.astype(np.float32))
            q_orig_to_virt.append(q.astype(np.float32))
            if self.use_virtual_crop:
                e_orig_w2c = np.asarray(e, dtype=np.float64) if extr_is_w2c else np.linalg.inv(np.asarray(e, dtype=np.float64))
                virtual_w2c.append(virtualize_extrinsic_w2c(e_orig_w2c, q).astype(np.float32))
            if raw_joints2d_list[i] is not None:
                j2d = np.asarray(raw_joints2d_list[i], dtype=np.float32).reshape(-1, 2)
                if self.use_virtual_crop:
                    j2d_crop = transform_pixels_with_homography(j2d, a)
                else:
                    pts_h = np.concatenate([j2d, np.ones((j2d.shape[0], 1), dtype=np.float32)], axis=1)
                    j2d_crop = (a @ pts_h.T).T[:, :2]
            else:
                j2d_crop = np.zeros((21, 2), dtype=np.float32)
            joints2d_crop.append(j2d_crop.astype(np.float32))
            if raw_joints_vis_list[i] is not None:
                joints_vis_crop.append((np.asarray(raw_joints_vis_list[i]).reshape(-1)[: j2d_crop.shape[0]] > 0).astype(bool))
            else:
                joints_vis_crop.append(np.ones((j2d_crop.shape[0],), dtype=bool))
            view_ids.append(str(serials[i]))

        rel_extr = []
        if self.use_virtual_crop:
            e_first_virtual = np.asarray(virtual_w2c[0], dtype=np.float64)
            for e_w2c in virtual_w2c:
                # Virtual crop rotates each camera frame by Q_orig_to_virt.
                # Targets below are rotated into the first virtual camera frame,
                # so X_s_virtual = E_s_virtual @ inv(E_1_virtual) @ X_1_virtual.
                rel = np.asarray(e_w2c, dtype=np.float64) @ np.linalg.inv(e_first_virtual)
                rel_extr.append(rel.astype(np.float32))
        else:
            e_first = extr_raw[0]
            for e in extr_raw:
                if extr_is_w2c:
                    # Some POEM-v2 WDS shards store cam_extr as world-to-camera.
                    # Targets are still in slot-0 camera frame, so:
                    # X_s = w2c_s @ inv(w2c_1) @ X_1.
                    rel = np.asarray(e, dtype=np.float64) @ np.linalg.inv(np.asarray(e_first, dtype=np.float64))
                else:
                    # DexYCB/HO3D WDS cam_extr is camera-to-world.  Targets are
                    # in the first input view frame, so:
                    # X_s = inv(c2w_s) @ c2w_first @ X_first.
                    rel = np.linalg.inv(np.asarray(e, dtype=np.float64)) @ np.asarray(e_first, dtype=np.float64)
                rel_extr.append(rel.astype(np.float32))

        master_idx_original = indices[0]
        joints_list = _as_array_list(label.get("joints_3d", label.get("target_joints_3d")))
        verts_list = _as_array_list(label.get("verts_3d", label.get("target_verts_3d")))
        target_joints = np.asarray(joints_list[master_idx_original], dtype=np.float32).reshape(-1, 3)[:21]
        target_verts = np.asarray(verts_list[master_idx_original], dtype=np.float32).reshape(-1, 3)[:778]
        q_first = q_orig_to_virt[0]
        if self.use_virtual_crop:
            target_joints = rotate_points(target_joints, q_first)
            target_verts = rotate_points(target_verts, q_first)
        mano_pose_arr = label.get("mano_pose")
        mano_shape_arr = label.get("mano_shape")
        has_mano = mano_pose_arr is not None and mano_shape_arr is not None
        if has_mano:
            mano_pose = np.asarray(_as_array_list(mano_pose_arr)[master_idx_original], dtype=np.float32).reshape(-1)[:48]
            if self.use_virtual_crop and mano_pose.shape[0] >= 3:
                mano_pose = mano_pose.copy()
                mano_pose[:3] = rotate_global_orient_axis_angle(mano_pose[:3], q_first)
            mano_shape = np.asarray(_as_array_list(mano_shape_arr)[master_idx_original], dtype=np.float32).reshape(-1)[:10]
        else:
            mano_pose = np.zeros(48, dtype=np.float32)
            mano_shape = np.zeros(10, dtype=np.float32)

        j2d = np.stack(joints2d_crop, axis=0).astype(np.float32)
        label_vis = np.stack(joints_vis_crop, axis=0).astype(bool)
        # Keep the POEM-v2 WDS joint-validity convention intact.  The training
        # loss combines this with view_mask, but does not add extra projection
        # or crop-bound rules.
        vis = label_vis
        return {
            "images": torch.from_numpy(np.stack(crop_images, axis=0).astype(np.float32)),
            "intrinsics": torch.from_numpy(np.stack(crop_intr, axis=0).astype(np.float32)),
            "extrinsics_w2c": torch.from_numpy(np.stack(rel_extr, axis=0).astype(np.float32)),
            "target_joints_2d": torch.from_numpy(j2d),
            "target_joints_2d_vis": torch.from_numpy(vis.astype(bool)),
            "target_joints_3d": torch.from_numpy(target_joints.astype(np.float32)),
            "target_verts_3d": torch.from_numpy(target_verts.astype(np.float32)),
            "mano_pose": torch.from_numpy(mano_pose),
            "mano_shape": torch.from_numpy(mano_shape),
            "has_mano": torch.tensor(bool(has_mano), dtype=torch.bool),
            "mano_convention_flat_hand_mean": torch.tensor(bool(dataset_flat_hand_mean), dtype=torch.bool),
            "mano_param_loss_mask": torch.tensor(bool(has_mano and mano_param_loss_mask), dtype=torch.bool),
            "view_mask": torch.ones(len(indices), dtype=torch.bool),
            "dataset_name": spec.dataset_name,
            "scene_id": spec.key,
            "frame_id": spec.key,
            "view_ids": view_ids,
        }


def poem_hand_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    b = len(batch)
    v_max = max(x["images"].shape[0] for x in batch)
    crop_size = batch[0]["images"].shape[-1]
    j = batch[0]["target_joints_2d"].shape[1]
    out: dict[str, Any] = {
        "images": torch.zeros(b, v_max, 3, crop_size, crop_size, dtype=torch.float32),
        "intrinsics": torch.zeros(b, v_max, 3, 3, dtype=torch.float32),
        "extrinsics_w2c": torch.zeros(b, v_max, 4, 4, dtype=torch.float32),
        "target_joints_2d": torch.zeros(b, v_max, j, 2, dtype=torch.float32),
        "target_joints_2d_vis": torch.zeros(b, v_max, j, dtype=torch.bool),
        "target_joints_3d": torch.zeros(b, 21, 3, dtype=torch.float32),
        "target_verts_3d": torch.zeros(b, 778, 3, dtype=torch.float32),
        "mano_pose": torch.zeros(b, 48, dtype=torch.float32),
        "mano_shape": torch.zeros(b, 10, dtype=torch.float32),
        "has_mano": torch.zeros(b, dtype=torch.bool),
        "mano_convention_flat_hand_mean": torch.ones(b, dtype=torch.bool),
        "mano_param_loss_mask": torch.zeros(b, dtype=torch.bool),
        "view_mask": torch.zeros(b, v_max, dtype=torch.bool),
        "dataset_name": [],
        "scene_id": [],
        "frame_id": [],
        "view_ids": [],
    }
    for i, x in enumerate(batch):
        v = x["images"].shape[0]
        for key in ["images", "intrinsics", "extrinsics_w2c", "target_joints_2d", "target_joints_2d_vis"]:
            out[key][i, :v] = x[key]
        for key in [
            "target_joints_3d",
            "target_verts_3d",
            "mano_pose",
            "mano_shape",
            "has_mano",
            "mano_convention_flat_hand_mean",
            "mano_param_loss_mask",
        ]:
            out[key][i] = x[key]
        out["view_mask"][i, :v] = True
        out["dataset_name"].append(x["dataset_name"])
        out["scene_id"].append(x["scene_id"])
        out["frame_id"].append(x["frame_id"])
        out["view_ids"].append(x["view_ids"])
    return out
