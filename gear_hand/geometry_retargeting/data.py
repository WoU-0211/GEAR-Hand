from __future__ import annotations

import random
import pickle
import tarfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from torch.utils.data import Dataset

from .adapters import DexYCBCropAdapter, HGGTSyntheticCropAdapter, HO3DCropAdapter
from .virtual_adapters import DexYCBVirtualCropAdapter, HGGTSyntheticVirtualCropAdapter, HO3DVirtualCropAdapter


@dataclass(frozen=True)
class SampleSpec:
    dataset_name: str
    cfg: dict[str, Any]


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_adapters(cfg: dict[str, Any]) -> dict[str, Any]:
    crop_size = int(cfg["image"]["crop_size"])
    expand = float(cfg["image"].get("bbox_expand", 2.0))
    paths = cfg["paths"]
    crop_mode = str(cfg.get("preprocess", {}).get("crop_mode", cfg.get("virtual_crop", {}).get("mode", "affine")))
    if crop_mode in {"virtual_camera", "centered_virtual_camera"}:
        return {
            "dexycb": DexYCBVirtualCropAdapter(paths["dexycb_root"], crop_size=crop_size),
            "ho3d": HO3DVirtualCropAdapter(paths["ho3d_root"], crop_size=crop_size),
            "hggt_synthetic": HGGTSyntheticVirtualCropAdapter(paths["hggt_synthetic_root"], crop_size=crop_size),
        }
    return {
        "dexycb": DexYCBCropAdapter(paths["dexycb_root"], crop_size=crop_size, bbox_expand=expand),
        "ho3d": HO3DCropAdapter(paths["ho3d_root"], crop_size=crop_size, bbox_expand=expand),
        "hggt_synthetic": HGGTSyntheticCropAdapter(paths["hggt_synthetic_root"], crop_size=crop_size),
    }


def build_sample_index(cfg: dict[str, Any], index_mode: str | None = None) -> dict[str, list[SampleSpec]]:
    ds_cfg = cfg["datasets"]
    mode = index_mode or ds_cfg.get("index_mode", "filesystem")
    ratios = ds_cfg.get("mix_ratio", {})

    def enabled(name: str) -> bool:
        return float(ratios.get(name, 1.0)) > 0.0

    if mode != "filesystem":
        raise ValueError(f"Unknown dataset index_mode {mode!r}")
    if cfg["datasets"].get("bbox_source", "poem_tars") == "poem_tars":
        return {
            "dexycb": _index_dexycb_poem_tars(cfg) if enabled("dexycb") else [],
            "ho3d": _index_ho3d_poem_tars(cfg) if enabled("ho3d") else [],
            "hggt_synthetic": _index_hggt(cfg) if enabled("hggt_synthetic") else [],
        }
    return {
        "dexycb": _index_dexycb(cfg) if enabled("dexycb") else [],
        "ho3d": _index_ho3d(cfg) if enabled("ho3d") else [],
        "hggt_synthetic": _index_hggt(cfg) if enabled("hggt_synthetic") else [],
    }


def _limit(items: list[SampleSpec], cfg: dict[str, Any], dataset_name: str) -> list[SampleSpec]:
    max_samples = int(cfg["datasets"].get("max_samples", {}).get(dataset_name, 0) or 0)
    return items[:max_samples] if max_samples > 0 else items


def _poem_cache_path(cfg: dict[str, Any], dataset_name: str) -> Path:
    output_root = Path(cfg["project"].get("output_root", "outputs/geometry_retargeting"))
    crop_mode = str(cfg.get("preprocess", {}).get("crop_mode", cfg.get("virtual_crop", {}).get("mode", "affine")))
    suffix = "virtual_v1" if crop_mode in {"virtual_camera", "centered_virtual_camera"} else "v2"
    return output_root / "cache" / f"poem_{dataset_name}_bbox_index_{suffix}.pkl"


def _load_or_build_poem_index(cfg: dict[str, Any], dataset_name: str, builder) -> list[SampleSpec]:
    cache_path = _poem_cache_path(cfg, dataset_name)
    if cache_path.exists():
        with cache_path.open("rb") as f:
            specs = pickle.load(f)
        return _limit(specs, cfg, dataset_name)
    specs = builder(cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(specs, f)
    return _limit(specs, cfg, dataset_name)


def _generic_cache_path(cfg: dict[str, Any], dataset_name: str, tag: str) -> Path:
    output_root = Path(cfg["project"].get("output_root", "outputs/geometry_retargeting"))
    crop_mode = str(cfg.get("preprocess", {}).get("crop_mode", cfg.get("virtual_crop", {}).get("mode", "affine")))
    suffix = "virtual_v1" if crop_mode in {"virtual_camera", "centered_virtual_camera"} else "v1"
    return output_root / "cache" / f"{dataset_name}_{tag}_{suffix}.pkl"


def _load_or_build_generic_index(cfg: dict[str, Any], dataset_name: str, tag: str, builder) -> list[SampleSpec]:
    cache_path = _generic_cache_path(cfg, dataset_name, tag)
    if cache_path.exists():
        with cache_path.open("rb") as f:
            specs = pickle.load(f)
        return _limit(specs, cfg, dataset_name)
    specs = builder(cfg)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as f:
        pickle.dump(specs, f)
    return _limit(specs, cfg, dataset_name)


def _iter_poem_labels(tar_dir: Path, pattern: str):
    for tar_path in sorted(tar_dir.glob(pattern)):
        with tarfile.open(tar_path, "r") as tf:
            for member in tf:
                if not member.isfile() or not member.name.endswith(".label.pyd"):
                    continue
                f = tf.extractfile(member)
                if f is None:
                    continue
                try:
                    label = pickle.load(f)
                except Exception:
                    continue
                yield tar_path.name, member.name.split(".")[0], label


def _poem_view_record(
    view_id: str,
    center: Any,
    scale: Any,
    image_path: str,
    joints_2d: Any | None = None,
    joints_3d: Any | None = None,
    joints_vis: Any | None = None,
) -> dict[str, Any]:
    rec = {
        "view_id": str(view_id),
        "bbox_center": [float(x) for x in np.asarray(center, dtype=np.float32).reshape(2)],
        "bbox_scale": float(scale),
        "image_path": str(image_path),
    }
    if joints_2d is not None:
        rec["joints_2d"] = np.asarray(joints_2d, dtype=np.float32).reshape(-1, 2).tolist()
    if joints_3d is not None:
        rec["joints_3d"] = np.asarray(joints_3d, dtype=np.float32).reshape(-1, 3).tolist()
    if joints_vis is not None:
        rec["joints_vis"] = np.asarray(joints_vis).reshape(-1).astype(bool).tolist()
    return {
        **rec,
    }


def _index_dexycb_poem_tars(cfg: dict[str, Any]) -> list[SampleSpec]:
    return _load_or_build_poem_index(cfg, "dexycb", _build_dexycb_poem_specs)


def _build_dexycb_poem_specs(cfg: dict[str, Any]) -> list[SampleSpec]:
    tar_dir = Path(cfg["paths"]["poem_v2_tars"]) / "DexYCB_mv"
    root_subdir = str(cfg["datasets"].get("dexycb_root_subdir", "extracted"))
    root = Path(cfg["paths"]["dexycb_root"])
    if root_subdir not in {"", "."}:
        root = root / root_subdir
    specs: list[SampleSpec] = []
    for tar_name, key, label in _iter_poem_labels(tar_dir, "DexYCB_mv_train-*.tar"):
        image_paths = list(label.get("image_path", []))
        centers = list(label.get("bbox_center", []))
        scales = list(label.get("bbox_scale", []))
        serials = list(label.get("cam_serial", []))
        joints2d = list(label.get("joints_2d", []))
        joints3d = list(label.get("joints_3d", []))
        joints_vis = list(label.get("joints_vis", []))
        if not image_paths or len(image_paths) != len(centers) or len(image_paths) != len(scales):
            continue
        views = []
        subject = sequence = None
        frame_id = None
        ok = True
        for i, image_path in enumerate(image_paths):
            parts = Path(image_path).parts
            try:
                j = parts.index("DexYCB")
                cur_subject, cur_sequence, serial = parts[j + 1], parts[j + 2], parts[j + 3]
                cur_frame = int(Path(parts[j + 4]).stem.split("_")[-1])
            except Exception:
                ok = False
                break
            subject = subject or cur_subject
            sequence = sequence or cur_sequence
            frame_id = frame_id if frame_id is not None else cur_frame
            if subject != cur_subject or sequence != cur_sequence or frame_id != cur_frame:
                ok = False
                break
            color = root / cur_subject / cur_sequence / serial / f"color_{cur_frame:06d}.jpg"
            depth = root / cur_subject / cur_sequence / serial / f"aligned_depth_to_color_{cur_frame:06d}.png"
            if not color.exists() or not depth.exists():
                ok = False
                break
            view_id = str(serials[i]) if i < len(serials) else serial
            views.append(
                _poem_view_record(
                    view_id,
                    centers[i],
                    scales[i],
                    image_path,
                    joints2d[i] if i < len(joints2d) else None,
                    joints3d[i] if i < len(joints3d) else None,
                    joints_vis[i] if i < len(joints_vis) else None,
                )
            )
        if ok and subject and sequence and frame_id is not None and views:
            specs.append(
                SampleSpec(
                    "dexycb",
                    {
                        "root_subdir": root_subdir,
                        "subject": subject,
                        "sequence": sequence,
                        "frame_id": frame_id,
                        "poem_tar": tar_name,
                        "poem_key": key,
                        "poem_views": views,
                    },
                )
            )
    return specs


def _index_ho3d_poem_tars(cfg: dict[str, Any]) -> list[SampleSpec]:
    return _load_or_build_poem_index(cfg, "ho3d", _build_ho3d_poem_specs)


def _build_ho3d_poem_specs(cfg: dict[str, Any]) -> list[SampleSpec]:
    tar_dir = Path(cfg["paths"]["poem_v2_tars"]) / "HO3D_mv"
    root = Path(cfg["paths"]["ho3d_root"])
    specs: list[SampleSpec] = []
    for tar_name, key, label in _iter_poem_labels(tar_dir, "HO3D_mv_train-*.tar"):
        image_paths = list(label.get("image_path", []))
        centers = list(label.get("bbox_center", []))
        scales = list(label.get("bbox_scale", []))
        joints2d = list(label.get("joints_2d", []))
        joints3d = list(label.get("joints_3d", []))
        joints_vis = list(label.get("joints_vis", []))
        if not image_paths or len(image_paths) != len(centers) or len(image_paths) != len(scales):
            continue
        views = []
        base_sequence = None
        frame_id = None
        ok = True
        for i, image_path in enumerate(image_paths):
            parts = Path(image_path).parts
            try:
                j = parts.index("HO3D_v3")
                seq = parts[j + 2]
                cur_frame = int(Path(parts[j + 4]).stem)
            except Exception:
                ok = False
                break
            cur_base = seq[:-1]
            base_sequence = base_sequence or cur_base
            frame_id = frame_id if frame_id is not None else cur_frame
            if base_sequence != cur_base or frame_id != cur_frame:
                ok = False
                break
            seq_dir = root / "train" / seq
            if not (seq_dir / "rgb" / f"{cur_frame:04d}.jpg").exists():
                ok = False
                break
            if not (seq_dir / "depth" / f"{cur_frame:04d}.png").exists():
                ok = False
                break
            meta_path = seq_dir / "meta" / f"{cur_frame:04d}.pkl"
            if not meta_path.exists():
                ok = False
                break
            views.append(
                _poem_view_record(
                    seq,
                    centers[i],
                    scales[i],
                    image_path,
                    joints2d[i] if i < len(joints2d) else None,
                    joints3d[i] if i < len(joints3d) else None,
                    joints_vis[i] if i < len(joints_vis) else None,
                )
            )
        if ok and base_sequence and frame_id is not None and views:
            specs.append(
                SampleSpec(
                    "ho3d",
                    {
                        "base_sequence": base_sequence,
                        "frame_id": frame_id,
                        "view_sequences": [v["view_id"] for v in views],
                        "poem_tar": tar_name,
                        "poem_key": key,
                        "poem_views": views,
                    },
                )
            )
    return specs


def _index_dexycb(cfg: dict[str, Any]) -> list[SampleSpec]:
    root_subdir = str(cfg["datasets"].get("dexycb_root_subdir", "extracted"))
    root = Path(cfg["paths"]["dexycb_root"])
    if root_subdir not in {"", "."}:
        root = root / root_subdir
    stride = int(cfg["datasets"].get("frame_stride", {}).get("dexycb", 1))
    specs: list[SampleSpec] = []
    for seq_dir in sorted(root.glob("*/*")):
        meta_path = seq_dir / "meta.yml"
        if not meta_path.exists():
            continue
        meta = yaml.load(meta_path.read_text(), Loader=yaml.UnsafeLoader)
        serials = [str(s) for s in meta.get("serials", [])]
        if not serials:
            continue
        label_dir = seq_dir / serials[0]
        for label_path in sorted(label_dir.glob("labels_*.npz"))[::stride]:
            frame_id = int(label_path.stem.split("_")[-1])
            specs.append(
                SampleSpec(
                    "dexycb",
                    {
                        "root_subdir": root_subdir,
                        "subject": seq_dir.parent.name,
                        "sequence": seq_dir.name,
                        "frame_id": frame_id,
                    },
                )
            )
    return _limit(specs, cfg, "dexycb")


def _index_ho3d(cfg: dict[str, Any]) -> list[SampleSpec]:
    root = Path(cfg["paths"]["ho3d_root"])
    stride = int(cfg["datasets"].get("frame_stride", {}).get("ho3d", 1))
    groups: dict[str, list[str]] = {}
    for seq_dir in sorted((root / "train").iterdir()):
        if not seq_dir.is_dir() or not seq_dir.name[-1:].isdigit():
            continue
        base = seq_dir.name[:-1]
        groups.setdefault(base, []).append(seq_dir.name)
    specs: list[SampleSpec] = []
    for base, seqs in sorted(groups.items()):
        calib_dir = root / "calibration" / base / "calibration"
        if not (calib_dir / "cam_orders.txt").exists():
            continue
        seqs = sorted(seqs)
        rgb_dir = root / "train" / seqs[0] / "rgb"
        for rgb_path in sorted(rgb_dir.glob("*.jpg"))[::stride]:
            frame_id = int(rgb_path.stem)
            if not _ho3d_frame_has_complete_supervision(root, seqs, frame_id):
                continue
            specs.append(
                SampleSpec(
                    "ho3d",
                    {"base_sequence": base, "frame_id": frame_id, "view_sequences": seqs},
                )
            )
    return _limit(specs, cfg, "ho3d")


def _ho3d_frame_has_complete_supervision(root: Path, seqs: list[str], frame_id: int) -> bool:
    for seq in seqs:
        seq_dir = root / "train" / seq
        if not (seq_dir / "rgb" / f"{frame_id:04d}.jpg").exists():
            return False
        if not (seq_dir / "depth" / f"{frame_id:04d}.png").exists():
            return False
        meta_path = seq_dir / "meta" / f"{frame_id:04d}.pkl"
        if not meta_path.exists():
            return False
        try:
            with meta_path.open("rb") as f:
                meta = pickle.load(f)
            joints = np.asarray(meta.get("handJoints3D"), dtype=np.float64)
            cam = np.asarray(meta.get("camMat"), dtype=np.float64)
        except Exception:
            return False
        if joints.ndim != 2 or joints.shape[1] != 3 or joints.shape[0] < 2:
            return False
        if not np.isfinite(joints).all():
            return False
        if cam.shape != (3, 3) or not np.isfinite(cam).all():
            return False
    return True


def _index_hggt(cfg: dict[str, Any]) -> list[SampleSpec]:
    return _load_or_build_generic_index(cfg, "hggt_synthetic", "filesystem_index", _build_hggt_specs)


def _build_hggt_specs(cfg: dict[str, Any]) -> list[SampleSpec]:
    root = Path(cfg["paths"]["hggt_synthetic_root"])
    specs: list[SampleSpec] = []
    extracted_root = root / "data" if (root / "data").is_dir() and not any((root / name).is_dir() for name in ["large", "medium", "small"]) else root
    for seq_dir in sorted(extracted_root.glob("*/*/*/sequence_*")):
        rel = seq_dir.relative_to(extracted_root).parts
        if len(rel) != 4:
            continue
        specs.append(
            SampleSpec(
                "hggt_synthetic",
                {"scale": rel[0], "object_uuid": rel[1], "motion_id": rel[2], "sequence": rel[3]},
            )
        )
    if specs:
        return specs
    tar_root = root / "data" if (root / "data").is_dir() else root
    max_per_scale = int(cfg["datasets"].get("hggt_tar_max_sequences_per_scale", 0) or 0)
    per_scale_counts: dict[str, int] = {}
    for tar_path in sorted(tar_root.glob("*/*.tar")):
        scale = tar_path.parent.name
        if max_per_scale > 0 and per_scale_counts.get(scale, 0) >= max_per_scale:
            continue
        with tarfile.open(tar_path, "r") as tf:
            prefixes = sorted(
                {
                    "/".join(name.split("/")[:3])
                    for name in tf.getnames()
                    if "/sequence_" in name and name.endswith("/info.json")
                }
            )
        for prefix in prefixes:
            if max_per_scale > 0 and per_scale_counts.get(scale, 0) >= max_per_scale:
                break
            parts = prefix.split("/")
            if len(parts) != 3:
                continue
            specs.append(
                SampleSpec(
                    "hggt_synthetic",
                    {
                        "scale": scale,
                        "object_uuid": parts[0],
                        "motion_id": parts[1],
                        "sequence": parts[2],
                        "tar_path": str(tar_path),
                        "sequence_prefix": prefix,
                    },
                )
            )
            per_scale_counts[scale] = per_scale_counts.get(scale, 0) + 1
    return specs


class HandCropMultiViewDataset(Dataset):
    def __init__(
        self,
        cfg: dict[str, Any],
        split: str = "train",
        index_mode: str | None = None,
        max_views: int | None = None,
    ):
        self.cfg = cfg
        self.split = split
        self.adapters = build_adapters(cfg)
        self.index = build_sample_index(cfg, index_mode=index_mode)
        self.dataset_names = [name for name, specs in self.index.items() if specs]
        if not self.dataset_names:
            raise RuntimeError("No hand-crop samples were indexed")
        ratios = cfg["datasets"].get("mix_ratio", {})
        self.weights = np.asarray([float(ratios.get(name, 1.0)) for name in self.dataset_names], dtype=np.float64)
        self.weights = self.weights / self.weights.sum()
        train_cfg = cfg.get("training", {})
        default_len = sum(len(v) for v in self.index.values())
        self.length = int(train_cfg.get("samples_per_epoch", default_len) if split == "train" else default_len)
        self.length = max(self.length, 1)
        self.seed = int(train_cfg.get("seed", 12345))
        self.epoch = 0
        self.max_views = max_views
        self.max_retries = int(train_cfg.get("sample_retries", 32))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, Any]:
        base_seed = self.seed + self.epoch * max(self.length, 1) + int(idx)
        return self.sample_random(random.Random(base_seed), max_views=self.max_views)

    def random_dataset_name(self, rng: random.Random) -> str:
        return rng.choices(self.dataset_names, weights=self.weights, k=1)[0]

    def sample_random(
        self,
        rng: random.Random,
        dataset_name: str | None = None,
        fixed_num_views: int | None = None,
        max_views: int | None = None,
    ) -> dict[str, Any]:
        last_error: Exception | None = None
        for attempt in range(self.max_retries):
            cur_dataset_name = dataset_name or self.random_dataset_name(rng)
            specs = self.index[cur_dataset_name]
            spec = specs[rng.randrange(len(specs))]
            try:
                sample = self.adapters[cur_dataset_name].load_example(spec.cfg)
                return sample_to_training_tensors(
                    sample,
                    self.cfg,
                    train=self.split == "train",
                    rng=rng,
                    max_views=self.max_views if max_views is None else max_views,
                    fixed_num_views=fixed_num_views,
                )
            except (FileNotFoundError, KeyError, ValueError, IndexError, RuntimeError) as exc:
                last_error = exc
                continue
        raise RuntimeError(f"Failed to load a valid hand-crop sample after {self.max_retries} retries") from last_error


def _dataset_view_limit(cfg: dict[str, Any], dataset_name: str, available: int, max_views: int | None) -> int:
    dataset_max = cfg["datasets"].get("max_views", {}).get(dataset_name)
    limit = int(dataset_max) if dataset_max is not None and int(dataset_max) > 0 else int(available)
    if max_views is not None:
        limit = min(limit, int(max_views))
    return max(1, min(int(available), limit))


def _view_choices(cfg: dict[str, Any], dataset_name: str, available: int, max_views: int | None) -> list[int]:
    limit = _dataset_view_limit(cfg, dataset_name, available, max_views)
    raw = cfg["datasets"].get("random_view_choices", {}).get(dataset_name, "auto")
    if raw == "auto":
        choices = list(range(1, limit + 1))
    else:
        choices = [int(v) for v in raw]
    choices = [v for v in choices if 1 <= v <= limit]
    return choices or [limit]


def configured_view_choices(cfg: dict[str, Any], dataset_name: str, max_views: int | None = None) -> list[int]:
    dataset_max = cfg["datasets"].get("max_views", {}).get(dataset_name)
    available = int(dataset_max) if dataset_max is not None and int(dataset_max) > 0 else int(max_views or 1)
    return _view_choices(cfg, dataset_name, available, max_views=max_views)


def _rotmat_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    r = np.asarray(r, dtype=np.float64).reshape(3, 3)
    trace = float(np.trace(r))
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        qw = 0.25 * s
        qx = (r[2, 1] - r[1, 2]) / s
        qy = (r[0, 2] - r[2, 0]) / s
        qz = (r[1, 0] - r[0, 1]) / s
    else:
        idx = int(np.argmax(np.diag(r)))
        if idx == 0:
            s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
            qw = (r[2, 1] - r[1, 2]) / s
            qx = 0.25 * s
            qy = (r[0, 1] + r[1, 0]) / s
            qz = (r[0, 2] + r[2, 0]) / s
        elif idx == 1:
            s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
            qw = (r[0, 2] - r[2, 0]) / s
            qx = (r[0, 1] + r[1, 0]) / s
            qy = 0.25 * s
            qz = (r[1, 2] + r[2, 1]) / s
        else:
            s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
            qw = (r[1, 0] - r[0, 1]) / s
            qx = (r[0, 2] + r[2, 0]) / s
            qy = (r[1, 2] + r[2, 1]) / s
            qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    q /= max(float(np.linalg.norm(q)), 1e-12)
    return q


def _camera_pose_target(extrinsics_w2c: np.ndarray, intrinsics: np.ndarray, image_hw: tuple[int, int]) -> np.ndarray:
    h, w = float(image_hw[0]), float(image_hw[1])
    pose = np.zeros((extrinsics_w2c.shape[0], 9), dtype=np.float32)
    for i, (e, k) in enumerate(zip(extrinsics_w2c, intrinsics)):
        pose[i, :3] = e[:3, 3].astype(np.float32)
        pose[i, 3:7] = _rotmat_to_quat_wxyz(e[:3, :3]).astype(np.float32)
        fy = max(float(k[1, 1]), 1e-6)
        fx = max(float(k[0, 0]), 1e-6)
        pose[i, 7] = np.float32(2.0 * np.arctan((h / 2.0) / fy))
        pose[i, 8] = np.float32(2.0 * np.arctan((w / 2.0) / fx))
    return pose


def sample_to_training_tensors(
    sample: dict[str, Any],
    cfg: dict[str, Any],
    train: bool,
    rng: random.Random,
    max_views: int | None = None,
    fixed_num_views: int | None = None,
) -> dict[str, Any]:
    views = list(sample["views"])
    if not views:
        raise RuntimeError(f"Sample {sample.get('scene_id')} has no views")
    if train:
        if fixed_num_views is None:
            choices = _view_choices(cfg, sample["dataset_name"], len(views), max_views=max_views)
            num_views = rng.choice(choices)
        else:
            limit = _dataset_view_limit(cfg, sample["dataset_name"], len(views), max_views=max_views)
            num_views = int(fixed_num_views)
            if num_views < 1 or num_views > limit:
                raise ValueError(
                    f"Requested {num_views} views for {sample['dataset_name']} sample {sample.get('scene_id')}, "
                    f"but only {limit} are allowed/available"
                )
        views = rng.sample(views, num_views)
        rng.shuffle(views)
    else:
        limit = _dataset_view_limit(cfg, sample["dataset_name"], len(views), max_views=max_views)
        views = views[:limit]
    first_e = views[0].extrinsic_w2c
    point_maps: list[np.ndarray] = []
    depth_targets: list[np.ndarray] = []
    point_masks: list[np.ndarray] = []
    images: list[np.ndarray] = []
    intrinsics: list[np.ndarray] = []
    relative_extrinsics: list[np.ndarray] = []
    view_ids: list[str] = []
    norm_chunks: list[np.ndarray] = []
    for view in views:
        depth = np.zeros((cfg["image"]["crop_size"], cfg["image"]["crop_size"]), dtype=np.float32)
        if view.crop_depth is not None:
            depth = view.crop_depth.astype(np.float32, copy=False)
        point_map, point_mask = _point_map_in_first_frame(depth, view.crop_k, view.extrinsic_w2c, first_e, view.point_mask)
        if np.any(point_mask):
            norm_chunks.append(np.linalg.norm(point_map[point_mask], axis=-1))
        point_maps.append(point_map)
        point_masks.append(point_mask)
        depth_targets.append(np.where(np.isfinite(depth), depth, 0.0).astype(np.float32))
        images.append(np.moveaxis(view.crop_rgb.astype(np.float32) / 255.0, -1, 0))
        intrinsics.append(view.crop_k.astype(np.float32))
        rel = (view.extrinsic_w2c @ np.linalg.inv(first_e)).astype(np.float32)
        relative_extrinsics.append(rel)
        view_ids.append(view.view_id)
    scale = float(np.mean(np.concatenate(norm_chunks))) if norm_chunks else 1.0
    scale = max(scale, 1e-6)
    intr_np = np.stack(intrinsics, axis=0).astype(np.float32)
    rel_scaled = np.stack(relative_extrinsics, axis=0).astype(np.float32)
    rel_scaled[:, :3, 3] /= scale
    camera_pose_target = _camera_pose_target(rel_scaled, intr_np, (int(cfg["image"]["crop_size"]), int(cfg["image"]["crop_size"])))
    depth_scaled = np.stack(depth_targets, axis=0).astype(np.float32) / scale
    point_scaled = np.stack(point_maps, axis=0).astype(np.float32) / scale
    loss_masks = sample.get("loss_masks", {})
    dataset_weight = float(cfg["datasets"].get("dataset_weight", {}).get(sample["dataset_name"], 1.0))
    return {
        "images": torch.from_numpy(np.stack(images, axis=0).astype(np.float32)),
        "depth": torch.from_numpy(depth_scaled),
        "depth_mask": torch.from_numpy(np.stack(point_masks, axis=0).astype(bool)),
        "point_map_first": torch.from_numpy(point_scaled),
        "point_mask": torch.from_numpy(np.stack(point_masks, axis=0).astype(bool)),
        "intrinsics": torch.from_numpy(intr_np),
        "extrinsics_w2c": torch.from_numpy(rel_scaled),
        "camera_pose_target": torch.from_numpy(camera_pose_target),
        "view_mask": torch.ones((len(views),), dtype=torch.bool),
        "loss_masks": {
            "camera": bool(loss_masks.get("camera", sample.get("has_camera", False))),
            "depth": bool(loss_masks.get("depth", sample.get("has_depth", False))),
            "point": bool(loss_masks.get("point", sample.get("has_point", False))),
        },
        "dataset_weight": torch.tensor(dataset_weight, dtype=torch.float32),
        "dataset_name": sample["dataset_name"],
        "scene_id": sample["scene_id"],
        "frame_id": str(sample["frame_id"]),
        "view_ids": view_ids,
        "scale": torch.tensor(scale, dtype=torch.float32),
    }


def _point_map_in_first_frame(
    depth: np.ndarray,
    k_crop: np.ndarray,
    e_w2c: np.ndarray,
    e_first_w2c: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    valid = np.asarray(mask, dtype=bool) & np.isfinite(depth) & (depth > 0)
    h, w = depth.shape
    point_map = np.zeros((h, w, 3), dtype=np.float32)
    ys, xs = np.nonzero(valid)
    if xs.size == 0:
        return point_map, valid
    z = depth[ys, xs].astype(np.float64)
    pix = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones_like(z)], axis=0)
    pts_cam = (np.linalg.inv(k_crop) @ pix) * z[None, :]
    pts_cam_h = np.vstack([pts_cam, np.ones((1, pts_cam.shape[1]), dtype=np.float64)])
    pts_first = (e_first_w2c @ np.linalg.inv(e_w2c) @ pts_cam_h)[:3].T.astype(np.float32)
    point_map[ys, xs] = pts_first
    return point_map, valid


def handcrop_collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    max_views = max(item["images"].shape[0] for item in batch)
    bsz = len(batch)
    _, h, w = batch[0]["depth"].shape
    out: dict[str, Any] = {
        "images": torch.zeros((bsz, max_views, 3, h, w), dtype=torch.float32),
        "depth": torch.zeros((bsz, max_views, h, w), dtype=torch.float32),
        "depth_mask": torch.zeros((bsz, max_views, h, w), dtype=torch.bool),
        "point_map_first": torch.zeros((bsz, max_views, h, w, 3), dtype=torch.float32),
        "point_mask": torch.zeros((bsz, max_views, h, w), dtype=torch.bool),
        "intrinsics": torch.zeros((bsz, max_views, 3, 3), dtype=torch.float32),
        "extrinsics_w2c": torch.zeros((bsz, max_views, 4, 4), dtype=torch.float32),
        "camera_pose_target": torch.zeros((bsz, max_views, 9), dtype=torch.float32),
        "view_mask": torch.zeros((bsz, max_views), dtype=torch.bool),
        "loss_masks": {
            "camera": torch.zeros((bsz,), dtype=torch.bool),
            "depth": torch.zeros((bsz,), dtype=torch.bool),
            "point": torch.zeros((bsz,), dtype=torch.bool),
        },
        "dataset_weight": torch.zeros((bsz,), dtype=torch.float32),
        "scale": torch.zeros((bsz,), dtype=torch.float32),
        "dataset_name": [],
        "scene_id": [],
        "frame_id": [],
        "view_ids": [],
    }
    for i, item in enumerate(batch):
        v = item["images"].shape[0]
        for key in ("images", "depth", "depth_mask", "point_map_first", "point_mask", "intrinsics", "extrinsics_w2c", "camera_pose_target"):
            out[key][i, :v] = item[key]
        out["view_mask"][i, :v] = True
        for key in ("camera", "depth", "point"):
            out["loss_masks"][key][i] = bool(item["loss_masks"][key])
        out["dataset_weight"][i] = item["dataset_weight"]
        out["scale"][i] = item["scale"]
        out["dataset_name"].append(item["dataset_name"])
        out["scene_id"].append(item["scene_id"])
        out["frame_id"].append(item["frame_id"])
        out["view_ids"].append(item["view_ids"])
    return out
