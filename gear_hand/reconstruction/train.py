from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, Sampler
from torch.utils.data.distributed import DistributedSampler
try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # pragma: no cover - optional runtime dependency
    SummaryWriter = None

from gear_hand.checkpoint import (
    extract_model_state,
    load_checkpoint_state,
    validate_inference_state_for_model,
    validate_mano_release_contract,
)
from gear_hand.config import validate_stage_initialization
from gear_hand.reproducibility import seed_everything, seed_worker
from gear_hand.reconstruction.data_wds import POEMHandCropDataset, poem_hand_collate, load_yaml_config
from gear_hand.reconstruction.losses import compute_losses
from gear_hand.reconstruction.model import GEARHandModel


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("GEAR-Hand training on multi-view hand crops")
    p.add_argument("--config", default="configs/coarse_stage_a.yaml")
    p.add_argument("--resume", default=None)
    p.add_argument("--warm-start", default=None, help="Load matching model weights only; optimizer/scheduler start fresh.")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--eval-only", action="store_true")
    return p.parse_args()


def setup_dist() -> tuple[bool, int, int, int]:
    world = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world > 1
    if distributed and not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = dist.get_rank() if distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return distributed, rank, local_rank, world


def is_rank0(rank: int) -> bool:
    return rank == 0


def move_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out = {}
    for k, v in batch.items():
        out[k] = v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
    return out


def _tensor_diagnostic_summary(x: torch.Tensor) -> dict[str, Any]:
    x_detached = x.detach()
    out: dict[str, Any] = {
        "shape": list(x_detached.shape),
        "dtype": str(x_detached.dtype),
        "device": str(x_detached.device),
        "numel": int(x_detached.numel()),
    }
    if x_detached.numel() == 0:
        out.update({"finite": True, "finite_count": 0, "nonfinite_count": 0})
        return out
    if torch.is_floating_point(x_detached) or torch.is_complex(x_detached):
        finite_mask = torch.isfinite(x_detached)
        finite_count = int(finite_mask.sum().item())
        out["finite"] = bool(finite_count == x_detached.numel())
        out["finite_count"] = finite_count
        out["nonfinite_count"] = int(x_detached.numel() - finite_count)
        if finite_count > 0:
            finite_vals = x_detached[finite_mask].float()
            out["min"] = float(finite_vals.min().item())
            out["max"] = float(finite_vals.max().item())
            out["mean"] = float(finite_vals.mean().item())
        return out
    vals = x_detached.float()
    out.update(
        {
            "finite": True,
            "finite_count": int(x_detached.numel()),
            "nonfinite_count": 0,
            "min": float(vals.min().item()),
            "max": float(vals.max().item()),
            "mean": float(vals.mean().item()),
        }
    )
    return out


def _safe_sequence_preview(value: Any, limit: int = 16) -> list[str]:
    if isinstance(value, (list, tuple)):
        return [str(v) for v in value[:limit]]
    return []


def _write_nonfinite_diagnostic(
    *,
    cfg: dict[str, Any],
    out_dir: Path,
    step: int,
    micro_step: int,
    rank: int,
    local_rank: int,
    loss: torch.Tensor,
    losses: dict[str, Any],
    pred: dict[str, Any],
    batch: dict[str, Any],
) -> Path:
    debug_dir = out_dir.parent / "debug" / "nonfinite"
    debug_dir.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S")
    path = debug_dir / f"nonfinite_step{step}_micro{micro_step}_rank{rank}_local{local_rank}_{stamp}.json"
    loss_summaries: dict[str, Any] = {}
    for key, value in sorted(losses.items()):
        if isinstance(value, torch.Tensor):
            loss_summaries[key] = _tensor_diagnostic_summary(value)
        elif isinstance(value, (int, float)):
            loss_summaries[key] = {
                "value": float(value),
                "finite": math.isfinite(float(value)),
            }
    tensor_keys = [
        "images",
        "intrinsics",
        "extrinsics_w2c",
        "target_joints_2d",
        "target_joints_2d_vis",
        "target_joints_3d",
        "target_verts_3d",
        "mano_pose",
        "mano_shape",
        "view_mask",
    ]
    pred_keys = [
        "pred_joints",
        "pred_verts",
        "pred_joints_2d",
        "pred_joints_z",
        "pred_root_uv",
        "pred_root_depth",
        "pred_betas",
        "pred_pose_rotmat",
        "pred_camera",
        "target_joints_3d_mesh",
        "target_joints_2d_mesh",
        "target_joints_z_mesh",
    ]
    batch_tensors = {k: _tensor_diagnostic_summary(batch[k]) for k in tensor_keys if isinstance(batch.get(k), torch.Tensor)}
    pred_tensors = {k: _tensor_diagnostic_summary(pred[k]) for k in pred_keys if isinstance(pred.get(k), torch.Tensor)}
    view_mask = batch.get("view_mask")
    view_counts = None
    if isinstance(view_mask, torch.Tensor):
        view_counts = [int(v) for v in view_mask.detach().sum(dim=1).cpu().tolist()]
    payload = {
        "event": "nonfinite_loss_diagnostic",
        "step": int(step),
        "micro_step": int(micro_step),
        "rank": int(rank),
        "local_rank": int(local_rank),
        "loss": str(loss.detach()),
        "loss_summary": _tensor_diagnostic_summary(loss),
        "dataset_name": _safe_sequence_preview(batch.get("dataset_name")),
        "scene_id": _safe_sequence_preview(batch.get("scene_id")),
        "view_ids": _safe_sequence_preview(batch.get("view_ids"), limit=8),
        "view_counts": view_counts,
        "losses": loss_summaries,
        "batch_tensors": batch_tensors,
        "pred_tensors": pred_tensors,
        "project_output_root": str(cfg.get("project", {}).get("output_root", "")),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


class WarmupCosine:
    def __init__(self, opt: torch.optim.Optimizer, base_lr: float, min_lr: float, warmup_steps: int, total_steps: int):
        self.opt = opt
        self.base_lr = base_lr
        self.min_lr = min_lr
        self.warmup_steps = int(warmup_steps)
        self.total_steps = max(int(total_steps), 1)
        for group in self.opt.param_groups:
            group.setdefault("base_lr", float(group.get("lr", base_lr)))
            group.setdefault("min_lr", float(group.get("min_lr", min_lr)))
        self.step_num = 0
        self.step()

    def state_dict(self):
        return {"step_num": self.step_num}

    def load_state_dict(self, s):
        self.step_num = int(s.get("step_num", 0)); self._set()

    def step(self):
        self.step_num += 1; self._set()

    def _set(self):
        if self.warmup_steps > 0 and self.step_num <= self.warmup_steps:
            factor = self.step_num / self.warmup_steps
            for g in self.opt.param_groups:
                g["lr"] = float(g.get("base_lr", self.base_lr)) * factor
        else:
            t = min(max(self.step_num - self.warmup_steps, 0) / max(self.total_steps - self.warmup_steps, 1), 1.0)
            for g in self.opt.param_groups:
                base_lr = float(g.get("base_lr", self.base_lr))
                min_lr = float(g.get("min_lr", self.min_lr))
                g["lr"] = min_lr + 0.5 * (base_lr - min_lr) * (1 + math.cos(math.pi * t))


def save_ckpt(
    model,
    opt,
    sched,
    scaler,
    step: int,
    cfg: dict[str, Any],
    output: Path,
    rank: int,
    filename: str = "checkpoint.pt",
):
    if not is_rank0(rank):
        return
    output.mkdir(parents=True, exist_ok=True)
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    checkpoint = {
        "step": step,
        "model": raw.state_dict(),
        "optimizer": opt.state_dict(),
        "scheduler": sched.state_dict(),
        "scaler": scaler.state_dict(),
        "config": cfg,
    }
    final_path = output / filename
    tmp_path = output / f"{final_path.stem}.tmp{final_path.suffix}"
    torch.save(checkpoint, tmp_path)
    tmp_path.replace(final_path)


def load_resume(
    model,
    opt,
    sched,
    scaler,
    path: str | Path,
    device: torch.device,
    rank: int,
    reset_optimizer: bool = False,
    reset_scheduler: bool = False,
    reset_scaler: bool = False,
) -> int:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    raw.load_state_dict(extract_model_state(ckpt), strict=True)
    if "optimizer" in ckpt and not reset_optimizer:
        opt.load_state_dict(ckpt["optimizer"])
    if "scheduler" in ckpt and not reset_scheduler:
        sched.load_state_dict(ckpt["scheduler"])
    if "scaler" in ckpt and not reset_scaler:
        scaler.load_state_dict(ckpt["scaler"])
    if is_rank0(rank):
        print(
            json.dumps(
                {
                    "event": "resume",
                    "path": str(path),
                    "step": int(ckpt.get("step", 0)),
                    "reset_optimizer": bool(reset_optimizer),
                    "reset_scheduler": bool(reset_scheduler),
                    "reset_scaler": bool(reset_scaler),
                },
                sort_keys=True,
            )
        )
    return int(ckpt.get("step", 0))


def warm_start_model(
    model,
    path: str | Path,
    device: torch.device,
    rank: int,
    exclude_prefixes: list[str] | tuple[str, ...] | None = None,
    require_full_model: bool = False,
) -> None:
    state, checkpoint_info = load_checkpoint_state(path)
    exclude_prefixes = tuple(str(x) for x in (exclude_prefixes or []))
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    validate_mano_release_contract(raw, checkpoint_info)
    if checkpoint_info["format"] in {"gear_hand_release_safetensors", "gear_hand_full_safetensors"}:
        validate_inference_state_for_model(raw, state)
    current = raw.state_dict()
    # Licensed MANO buffers are not trainable. Never silently change the pose
    # convention when loading weights from a historical model.
    mean_key = "mano.layer.th_hands_mean"
    if require_full_model and checkpoint_info["format"] == "pytorch_training_checkpoint" and mean_key not in state:
        raise ValueError("Full warm-start checkpoint is missing its saved MANO mean buffer")
    if mean_key in state and not torch.equal(state[mean_key].cpu(), current[mean_key].cpu()):
        raise ValueError(
            "Warm-start MANO mean buffer differs from the configured MANO convention. "
            "Use the checkpoint's effective flat_hand_mean setting; see docs/training.md."
        )
    matched = {}
    skipped_shape = []
    skipped_missing = []
    skipped_excluded = []
    for key, value in state.items():
        if exclude_prefixes and key.startswith(exclude_prefixes):
            skipped_excluded.append(key)
            continue
        if key not in current:
            skipped_missing.append(key)
            continue
        if tuple(current[key].shape) != tuple(value.shape):
            skipped_shape.append((key, tuple(value.shape), tuple(current[key].shape)))
            continue
        matched[key] = value
    required = {k for k in current if not k.startswith(("vggt.", "mano.", "refiner."))}
    required.update(k for k in current if k.endswith((".lora_A", ".lora_B")))
    if require_full_model:
        required.update(k for k in current if k.startswith("vggt."))
    missing_required = sorted(required.difference(matched))
    if missing_required:
        raise ValueError(f"Warm-start is missing required model tensors: {missing_required[:8]}")
    if skipped_shape:
        raise ValueError(f"Warm-start tensor shape mismatches: {skipped_shape[:8]}")
    missing, unexpected = raw.load_state_dict(matched, strict=False)
    if is_rank0(rank):
        print(
            json.dumps(
                {
                    "event": "warm_start",
                    "path": str(path),
                    "checkpoint_format": checkpoint_info["format"],
                    "checkpoint_step": int(checkpoint_info.get("step", 0)),
                    "matched_tensors": len(matched),
                    "exclude_prefixes": list(exclude_prefixes),
                    "skipped_excluded": len(skipped_excluded),
                    "skipped_missing": len(skipped_missing),
                    "skipped_shape": len(skipped_shape),
                    "new_or_unmatched_tensors": len(missing),
                    "unexpected_after_filter": len(unexpected),
                    "first_skipped_shape": skipped_shape[:8],
                    "first_new_or_unmatched": list(missing)[:12],
                },
                sort_keys=True,
            )
        )


def tensorboard_tag(key: str) -> str:
    if key == "loss_total":
        return "loss/total"
    if key.startswith("loss_raw_"):
        return f"loss/raw/{key.removeprefix('loss_raw_')}"
    if key.startswith("loss_weighted_"):
        return f"loss/weighted/{key.removeprefix('loss_weighted_')}"
    if key == "lr":
        return "optim/lr"
    if key == "max_mem_gb":
        return "system/max_mem_gb"
    if key in {
        "views_mean",
        "views_max",
        "view_slots",
        "batch_size_per_gpu",
        "batch_size_per_gpu_mean",
        "effective_batch_size",
        "effective_valid_images",
        "effective_processed_images",
        "valid_images_per_gpu",
        "processed_images_per_gpu",
        "grad_accum_steps",
        "micro_batches_accumulated",
    }:
        return f"data/{key}"
    if key.startswith("dataset_ratio_"):
        return f"data/{key}"
    if key.startswith("refiner_"):
        return f"refiner/{key.removeprefix('refiner_')}"
    if key.startswith("model_"):
        return f"model/{key.removeprefix('model_')}"
    return key


def _dynamic_view_choices(cfg: dict[str, Any]) -> list[int]:
    train_cfg = cfg.get("training", {})
    if train_cfg.get("dynamic_view_choices"):
        choices = [int(x) for x in train_cfg["dynamic_view_choices"]]
    else:
        choices_set: set[int] = set()
        datasets = cfg.get("data", {}).get("datasets", [])
        per_dataset = cfg.get("data", {}).get("random_view_choices", {})
        for name in datasets:
            choices_set.update(int(x) for x in per_dataset.get(name, []))
        choices = sorted(choices_set)
    return [v for v in choices if v > 0]


def _dataset_mix(cfg: dict[str, Any]) -> list[tuple[str, float]]:
    datasets = list(cfg.get("data", {}).get("datasets", []))
    raw = cfg.get("training", {}).get("dataset_mix", cfg.get("data", {}).get("dataset_mix", None))
    if isinstance(raw, dict):
        items = [(str(name), float(raw.get(name, 0.0))) for name in datasets]
    else:
        weight = 1.0 / max(len(datasets), 1)
        items = [(str(name), weight) for name in datasets]
    items = [(name, max(0.0, weight)) for name, weight in items]
    total = sum(weight for _, weight in items)
    if total <= 0:
        raise ValueError(f"Invalid dataset_mix={raw!r}; at least one dataset must have positive weight")
    return [(name, weight / total) for name, weight in items if weight > 0]


def _weighted_choice(rng: random.Random, items: list[tuple[str, float]]) -> str:
    r = rng.random()
    acc = 0.0
    for name, weight in items:
        acc += weight
        if r <= acc:
            return name
    return items[-1][0]


def _view_choices_for_dataset(cfg: dict[str, Any], dataset_name: str) -> list[int]:
    per_dataset = cfg.get("data", {}).get("random_view_choices", {})
    choices = [int(x) for x in per_dataset.get(dataset_name, []) if int(x) > 0]
    if not choices:
        choices = _dynamic_view_choices(cfg)
    return choices


class DynamicImageBudgetBatchSampler(Sampler[list[tuple[int, int, str]]]):
    """VGGT-style fixed image-budget sampler for variable-view hand batches.

    The official VGGT DynamicBatchSampler samples a random image/view count and
    computes ``batch_size = floor(max_img_per_gpu / num_images)`` so each GPU
    processes a roughly constant number of images.  This sampler adapts that
    idea to POEM-v2 hand crops by yielding dataset indices paired with the
    requested view count.  All ranks use the same requested view count for a
    given micro-step, while sample indices are rank-sharded.
    """

    def __init__(
        self,
        cfg: dict[str, Any],
        max_micro_batches: int,
        rank: int = 0,
        world_size: int = 1,
    ):
        self.cfg = cfg
        self.max_micro_batches = max(1, int(max_micro_batches))
        self.rank = int(rank)
        self.world_size = max(1, int(world_size))
        train_cfg = cfg.get("training", {})
        self.seed = int(train_cfg.get("seed", 2027))
        self.start_micro_batch = 0
        self.max_images_per_gpu = max(1, int(train_cfg.get("max_images_per_gpu", 16)))
        self.dataset_mix = _dataset_mix(cfg)
        self.view_choices_by_dataset = {name: _view_choices_for_dataset(cfg, name) for name, _ in self.dataset_mix}
        bad = [name for name, choices in self.view_choices_by_dataset.items() if not choices]
        if bad:
            raise ValueError(f"Dynamic image budget needs at least one positive view count for datasets: {bad}")

    def __iter__(self):
        rng = random.Random(self.seed)
        for micro_idx in range(self.max_micro_batches):
            dataset_name = _weighted_choice(rng, self.dataset_mix)
            requested_views = int(rng.choice(self.view_choices_by_dataset[dataset_name]))
            batch_size = max(1, self.max_images_per_gpu // max(1, requested_views))
            if micro_idx < self.start_micro_batch:
                continue
            base = micro_idx * batch_size * self.world_size + self.rank * batch_size
            yield [(base + i, requested_views, dataset_name) for i in range(batch_size)]

    def __len__(self) -> int:
        return max(0, self.max_micro_batches - self.start_micro_batch)

    def set_start_micro_batch(self, start_micro_batch: int) -> None:
        """Resume the deterministic dataset/view sequence at an optimizer-step boundary."""
        self.start_micro_batch = min(max(0, int(start_micro_batch)), self.max_micro_batches)


def _make_train_loader(
    cfg: dict[str, Any],
    dataset: POEMHandCropDataset,
    distributed: bool,
    rank: int,
    world: int,
    max_steps: int,
    grad_accum_steps: int,
):
    train_cfg = cfg.get("training", {})
    if bool(train_cfg.get("dynamic_image_budget", False)):
        sampler = None
        batch_sampler = DynamicImageBudgetBatchSampler(
            cfg,
            max_micro_batches=max_steps * max(1, grad_accum_steps),
            rank=rank,
            world_size=world,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=int(train_cfg.get("num_workers", 2)),
            pin_memory=True,
            collate_fn=poem_hand_collate,
            worker_init_fn=seed_worker,
        )
        return loader, sampler, batch_sampler
    sampler = DistributedSampler(dataset, shuffle=True) if distributed else None
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg.get("batch_size", 1)),
        sampler=sampler,
        shuffle=sampler is None,
        num_workers=int(train_cfg.get("num_workers", 2)),
        pin_memory=True,
        collate_fn=poem_hand_collate,
        worker_init_fn=seed_worker,
        drop_last=True,
    )
    return loader, sampler, None


def _batch_stats(batch: dict[str, Any], cfg: dict[str, Any]) -> dict[str, float]:
    view_counts = batch["view_mask"].sum(1).float()
    local_batch = int(batch["images"].shape[0])
    view_slots = int(batch["images"].shape[1])
    valid_images = float(view_counts.sum().detach().cpu())
    out = {
        "batch_size_per_gpu": float(local_batch),
        "views_mean": float(view_counts.mean().detach().cpu()),
        "views_max": float(view_counts.max().detach().cpu()),
        "view_slots": float(view_slots),
        "valid_images_per_gpu": valid_images,
        "processed_images_per_gpu": float(local_batch * view_slots),
    }
    names = batch.get("dataset_name", [])
    configured = [str(x) for x in cfg.get("data", {}).get("datasets", [])]
    for name in configured:
        count = sum(1 for x in names if str(x) == name)
        out[f"dataset_count_{name}"] = float(count)
        out[f"dataset_ratio_{name}"] = float(count) / max(local_batch, 1)
    return out


def _scalar_losses(losses: dict[str, torch.Tensor]) -> dict[str, float]:
    return {k: float(v.detach().float().cpu()) for k, v in losses.items()}


def _model_scalar_logs(pred: dict[str, Any]) -> dict[str, float]:
    logs: dict[str, float] = {}
    for key, value in pred.items():
        if not (
            key.startswith("refiner_")
            or key.startswith("coarse_dpt_")
            or key == "memory_token_count"
        ):
            continue
        if isinstance(value, torch.Tensor) and value.numel() == 1:
            logs[key if key.startswith("refiner_") else f"model_{key}"] = float(value.detach().float().cpu())
    return logs


def _average_micro_logs(micro_logs: list[dict[str, float]], world: int) -> dict[str, float]:
    if not micro_logs:
        return {}
    out: dict[str, float] = {}
    keys = sorted({k for row in micro_logs for k in row.keys()})
    for key in keys:
        vals = [float(row[key]) for row in micro_logs if key in row]
        if vals:
            out[key] = sum(vals) / len(vals)
    out["micro_batches_accumulated"] = float(len(micro_logs))
    out["batch_size_per_gpu_mean"] = out.get("batch_size_per_gpu", 0.0)
    out["effective_batch_size"] = sum(row.get("batch_size_per_gpu", 0.0) for row in micro_logs) * world
    out["effective_valid_images"] = sum(row.get("valid_images_per_gpu", 0.0) for row in micro_logs) * world
    out["effective_processed_images"] = sum(row.get("processed_images_per_gpu", 0.0) for row in micro_logs) * world
    _recompute_dataset_ratios(out)
    return out


def _recompute_dataset_ratios(logs: dict[str, float]) -> None:
    denom = float(logs.get("batch_size_per_gpu", logs.get("batch_size_per_gpu_mean", 0.0)))
    if denom <= 0:
        return
    for key, value in list(logs.items()):
        if key.startswith("dataset_count_"):
            name = key.removeprefix("dataset_count_")
            logs[f"dataset_ratio_{name}"] = float(value) / denom


def _average_logs_across_ranks(logs: dict[str, float], device: torch.device, distributed: bool) -> dict[str, float]:
    if not distributed or not dist.is_initialized():
        return logs
    keys = sorted(k for k, v in logs.items() if isinstance(v, (int, float)) and math.isfinite(float(v)))
    if not keys:
        return logs
    values = torch.tensor([float(logs[k]) for k in keys], device=device, dtype=torch.float64)
    dist.all_reduce(values, op=dist.ReduceOp.SUM)
    values /= float(dist.get_world_size())
    out = dict(logs)
    if "loss_total" in out:
        out["loss_total_rank0"] = float(out["loss_total"])
    for key, value in zip(keys, values.detach().cpu().tolist()):
        out[key] = float(value)
    _recompute_dataset_ratios(out)
    return out


def smoke_dataset_checks(cfg: dict[str, Any], rank: int) -> None:
    if not is_rank0(rank):
        return
    for dataset_name in ("dexycb", "ho3d"):
        one_cfg = copy.deepcopy(cfg)
        one_cfg["data"]["datasets"] = [dataset_name]
        one_cfg["data"]["max_samples"] = 4
        one_cfg["data"]["samples_per_epoch"] = 1
        ds = POEMHandCropDataset(one_cfg, split="train", max_steps=1)
        batch = poem_hand_collate([ds[0]])
        print(
            json.dumps(
                {
                    "smoke_dataset_batch": dataset_name,
                    "num_indexed": len(ds.specs),
                    "images_shape": list(batch["images"].shape),
                    "intrinsics_shape": list(batch["intrinsics"].shape),
                    "view_counts": batch["view_mask"].sum(dim=1).tolist(),
                    "scene_id": batch["scene_id"][0],
                    "view_ids": batch["view_ids"][0],
                    "joints2d_visible": int(batch["target_joints_2d_vis"].sum().item()),
                },
                sort_keys=True,
            )
        )


def _is_vggt_lora_param(name: str) -> bool:
    return name.startswith("vggt.") and (".lora_A" in name or ".lora_B" in name)


def _train_lora_enabled(cfg: dict[str, Any]) -> bool:
    return bool(cfg.get("model", {}).get("train_lora", False))


def assert_frozen_layout(model: GEARHandModel, cfg: dict[str, Any]) -> None:
    allow_lora = _train_lora_enabled(cfg)
    bad = [
        name
        for name, param in model.named_parameters()
        if name.startswith("vggt.")
        and param.requires_grad
        and not (allow_lora and _is_vggt_lora_param(name))
    ]
    if bad:
        raise RuntimeError(f"VGGT parameters must stay frozen, but require grad: {bad[:8]}")
    if allow_lora:
        lora_trainable = [
            name
            for name, param in model.named_parameters()
            if _is_vggt_lora_param(name) and param.requires_grad
        ]
        if not lora_trainable:
            raise RuntimeError("model.train_lora=true, but no VGGT LoRA parameters are trainable")
    trainable = [name for name, param in model.named_parameters() if param.requires_grad]
    if not trainable:
        raise RuntimeError("No trainable GEAR-Hand parameters found")


def apply_trainable_scope(model: GEARHandModel, cfg: dict[str, Any], rank: int) -> None:
    """Apply coarse experiment-level freezing without changing model forward."""
    scope = str(cfg.get("training", {}).get("trainable_scope", "decoder")).lower()
    if scope in {"", "decoder", "all_decoder", "all"}:
        return
    if scope in {"lora_decoder", "decoder_lora", "coarse_with_lora"}:
        prefixes = ("memory_builder.", "blocks.", "hand_tokens", "camera_proj.", "see_queries", "camera_head.", "hand_head.")
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith(prefixes) or _is_vggt_lora_param(name))
        if is_rank0(rank):
            print(
                json.dumps(
                    {
                        "event": "trainable_scope",
                        "scope": scope,
                        "trainable_prefixes": list(prefixes) + ["vggt.*.lora_A/B"],
                    },
                    sort_keys=True,
                )
            )
        return
    if scope in {"refiner_only", "refiner"}:
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith("refiner."))
        if is_rank0(rank):
            print(json.dumps({"event": "trainable_scope", "scope": scope, "trainable_prefixes": ["refiner."]}, sort_keys=True))
        return
    if scope in {"memory_only", "memory_builder", "memory"}:
        prefixes = ("memory_builder.",)
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith(prefixes))
        if is_rank0(rank):
            print(json.dumps({"event": "trainable_scope", "scope": scope, "trainable_prefixes": list(prefixes)}, sort_keys=True))
        return
    if scope in {"camera_head_only", "camera_head"}:
        prefixes = ("camera_head.",)
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith(prefixes))
        if is_rank0(rank):
            print(json.dumps({"event": "trainable_scope", "scope": scope, "trainable_prefixes": list(prefixes)}, sort_keys=True))
        return
    if scope in {"root_pose_heads", "root_pose_head", "pose_heads_only", "rotation_heads"}:
        prefixes = ("hand_head.root_head.", "hand_head.pose_head.", "hand_head.unified_pose_head.", "hand_head.parent_pose_head.")
        for name, param in model.named_parameters():
            param.requires_grad_(name.startswith(prefixes))
        if is_rank0(rank):
            print(json.dumps({"event": "trainable_scope", "scope": scope, "trainable_prefixes": list(prefixes)}, sort_keys=True))
        return
    if scope not in {"hand_head_only", "hand_head"}:
        raise ValueError(f"Unsupported training.trainable_scope={scope!r}")
    for name, param in model.named_parameters():
        param.requires_grad_(name.startswith("hand_head."))
    if is_rank0(rank):
        print(json.dumps({"event": "trainable_scope", "scope": scope, "trainable_prefixes": ["hand_head."]}, sort_keys=True))


def _named_trainable_params(model: torch.nn.Module) -> list[tuple[str, torch.nn.Parameter]]:
    return [(name, param) for name, param in model.named_parameters() if param.requires_grad]


def _group_name_for_param(name: str) -> str:
    if _is_vggt_lora_param(name):
        return "vggt_lora"
    if name.startswith("refiner."):
        return "refiner"
    if name.startswith("hand_head."):
        return "hand_head"
    if name.startswith("camera_head."):
        return "camera_head"
    if name.startswith("memory_builder."):
        return "memory"
    if (
        name.startswith("blocks.")
        or name.startswith("hand_tokens")
        or name.startswith("camera_proj.")
        or name.startswith("see_queries")
    ):
        return "decoder"
    return "other"


def build_optimizer(
    model: torch.nn.Module,
    opt_cfg: dict[str, Any],
    rank: int,
) -> tuple[torch.optim.Optimizer, list[torch.nn.Parameter]]:
    base_lr = float(opt_cfg.get("lr", 1e-4))
    base_min_lr = float(opt_cfg.get("min_lr", 1e-6))
    weight_decay = float(opt_cfg.get("weight_decay", 0.01))
    betas = tuple(opt_cfg.get("betas", [0.9, 0.95]))
    lr_groups = opt_cfg.get("param_groups", {}) or {}
    min_lr_groups = opt_cfg.get("param_group_min_lrs", {}) or {}
    named = _named_trainable_params(model)
    if not named:
        raise RuntimeError("No trainable parameters after applying trainable_scope")
    buckets: dict[str, list[tuple[str, torch.nn.Parameter]]] = {}
    for name, param in named:
        buckets.setdefault(_group_name_for_param(name), []).append((name, param))
    param_groups = []
    summary = []
    for group_name in ["vggt_lora", "refiner", "hand_head", "camera_head", "memory", "decoder", "other"]:
        entries = buckets.get(group_name, [])
        if not entries:
            continue
        group_lr = float(lr_groups.get(group_name, base_lr))
        # Keep the same cosine ratio for lower-LR groups unless explicitly overridden.
        group_min_lr = float(min_lr_groups.get(group_name, min(base_min_lr, group_lr)))
        group_params = [param for _, param in entries]
        param_groups.append(
            {
                "params": group_params,
                "lr": group_lr,
                "base_lr": group_lr,
                "min_lr": group_min_lr,
                "weight_decay": weight_decay,
                "name": group_name,
            }
        )
        summary.append(
            {
                "name": group_name,
                "lr": group_lr,
                "min_lr": group_min_lr,
                "tensors": len(group_params),
                "params": int(sum(p.numel() for p in group_params)),
                "first": [name for name, _ in entries[:4]],
            }
        )
    opt = torch.optim.AdamW(param_groups, lr=base_lr, betas=betas, weight_decay=weight_decay)
    if is_rank0(rank):
        print(json.dumps({"event": "optimizer_param_groups", "groups": summary}, sort_keys=True))
    return opt, [param for _, param in named]


def _lr_logs(opt: torch.optim.Optimizer) -> dict[str, float]:
    logs = {"lr": float(opt.param_groups[0]["lr"])}
    for group in opt.param_groups:
        name = group.get("name")
        if isinstance(name, str) and name:
            logs[f"lr_{name}"] = float(group["lr"])
    return logs


def smoke_grad_checks(
    model: torch.nn.Module,
    rank: int,
    require_lora_grad: bool = True,
) -> None:
    raw = model.module if isinstance(model, DistributedDataParallel) else model
    trainable_with_grad = []
    trainable_nonzero_grad = []
    frozen_with_grad = []
    vggt_bad_with_grad = []
    vggt_lora_nonzero_grad = []
    allow_lora = bool(getattr(raw, "train_lora", False))
    for name, param in raw.named_parameters():
        if param.grad is None:
            continue
        grad_norm = float(param.grad.detach().float().norm().cpu())
        if param.requires_grad:
            trainable_with_grad.append((name, grad_norm))
            if grad_norm > 0:
                trainable_nonzero_grad.append((name, grad_norm))
        else:
            frozen_with_grad.append((name, grad_norm))
        if name.startswith("vggt.") and grad_norm > 0:
            if allow_lora and _is_vggt_lora_param(name):
                vggt_lora_nonzero_grad.append((name, grad_norm))
            else:
                vggt_bad_with_grad.append((name, grad_norm))
    if not trainable_with_grad:
        raise RuntimeError("Smoke backward produced no gradients on trainable decoder/head parameters")
    if not trainable_nonzero_grad:
        raise RuntimeError("Smoke backward produced only zero gradients on trainable decoder/head parameters")
    if frozen_with_grad:
        raise RuntimeError(f"Frozen parameters unexpectedly have gradients: {frozen_with_grad[:8]}")
    if vggt_bad_with_grad:
        raise RuntimeError(f"Frozen VGGT parameters unexpectedly have gradients: {vggt_bad_with_grad[:8]}")
    if allow_lora and require_lora_grad and not vggt_lora_nonzero_grad:
        raise RuntimeError("model.train_lora=true, but smoke backward produced no nonzero VGGT LoRA gradients")
    if is_rank0(rank):
        print(
            json.dumps(
                {
                    "smoke_grad_check": "ok",
                    "trainable_grad_tensors": len(trainable_with_grad),
                    "trainable_nonzero_grad_tensors": len(trainable_nonzero_grad),
                    "first_nonzero_trainable_grads": trainable_nonzero_grad[:8],
                    "frozen_grad_tensors": len(frozen_with_grad),
                    "vggt_bad_grad_tensors": len(vggt_bad_with_grad),
                    "vggt_lora_nonzero_grad_tensors": len(vggt_lora_nonzero_grad),
                    "vggt_lora_grad_check": allow_lora and require_lora_grad,
                    "lora_grad_check_note": "ok" if (not allow_lora or require_lora_grad) else "skipped_before_zero-init heads receive first update",
                },
                sort_keys=True,
            )
        )


def main():
    args = parse_args()
    cfg = load_yaml_config(args.config)
    validate_stage_initialization(cfg, resume=args.resume, warm_start=args.warm_start)
    if args.smoke:
        cfg["data"]["max_samples"] = 8
        cfg["data"]["samples_per_epoch"] = 4
        cfg["training"]["max_steps"] = 1
        cfg["training"]["batch_size"] = 1
        cfg["training"]["grad_accum_steps"] = 1
        cfg["training"]["num_workers"] = 0
        cfg["training"]["dynamic_image_budget"] = False
        cfg["mano"]["allow_mock"] = bool(cfg.get("mano", {}).get("allow_mock", True))
    distributed, rank, local_rank, world = setup_dist()
    seed_everything(
        int(cfg["training"].get("seed", 2027)) + rank,
        deterministic=bool(cfg["training"].get("deterministic", False)),
    )
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    if is_rank0(rank): print(json.dumps({"rank": rank, "world": world, "device": str(device), "config": args.config}, sort_keys=True))
    if is_rank0(rank):
        print(json.dumps({"event": "loss_weights", "loss_weights": cfg.get("loss", {})}, sort_keys=True))
    if args.smoke:
        smoke_dataset_checks(cfg, rank)
    max_steps = int(args.max_steps or cfg["training"].get("max_steps", 10000))
    grad_accum_steps = max(1, int(cfg["training"].get("grad_accum_steps", 1)))
    dataset = POEMHandCropDataset(cfg, split="train", max_steps=max_steps)
    loader, sampler, batch_sampler = _make_train_loader(
        cfg,
        dataset,
        distributed=distributed,
        rank=rank,
        world=world,
        max_steps=max_steps,
        grad_accum_steps=grad_accum_steps,
    )
    model = GEARHandModel(cfg).to(device)
    apply_trainable_scope(model, cfg, rank)
    assert_frozen_layout(model, cfg)
    if is_rank0(rank):
        trainable_named = _named_trainable_params(model)
        print(f"Trainable decoder parameters: {sum(p.numel() for _, p in trainable_named):,}")
        print(f"Frozen VGGT parameters: {sum(p.numel() for p in model.vggt.parameters()):,}")
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False)
    opt_cfg = cfg["optimizer"]
    opt, params = build_optimizer(model.module if isinstance(model, DistributedDataParallel) else model, opt_cfg, rank)
    sched_total_steps = int(opt_cfg.get("total_steps", max_steps))
    sched = WarmupCosine(
        opt,
        float(opt_cfg.get("lr", 1e-4)),
        float(opt_cfg.get("min_lr", 1e-6)),
        int(opt_cfg.get("warmup_steps", 1000)),
        sched_total_steps,
    )
    amp_enabled = bool(cfg["training"].get("amp", True)) and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if cfg["training"].get("amp_dtype", "bf16") == "bf16" else torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled and amp_dtype == torch.float16)
    step = 0
    if args.resume:
        ckpt_cfg = cfg.get("checkpoint", {})
        step = load_resume(
            model,
            opt,
            sched,
            scaler,
            args.resume,
            device,
            rank,
            reset_optimizer=bool(ckpt_cfg.get("reset_optimizer", False)),
            reset_scheduler=bool(ckpt_cfg.get("reset_scheduler", False)),
            reset_scaler=bool(ckpt_cfg.get("reset_scaler", False)),
        )
    elif args.warm_start:
        warm_start_model(
            model,
            args.warm_start,
            device,
            rank,
            exclude_prefixes=cfg.get("checkpoint", {}).get("warm_start_exclude_prefixes", []),
            require_full_model=bool(cfg.get("checkpoint", {}).get("require_full_warm_start", False)),
        )
    out_dir = Path(cfg["project"].get("output_root", "outputs/gear_hand")) / "checkpoints"
    micro_step = step * grad_accum_steps
    if batch_sampler is not None:
        batch_sampler.set_start_micro_batch(micro_step)
    accum_micro_logs: list[dict[str, float]] = []
    writer = None
    tb_dir = cfg.get("logging", {}).get("tensorboard_dir")
    if is_rank0(rank) and tb_dir and SummaryWriter is not None:
        Path(tb_dir).mkdir(parents=True, exist_ok=True)
        writer = SummaryWriter(log_dir=str(Path(tb_dir)))
        print(json.dumps({"tensorboard_dir": str(Path(tb_dir).resolve())}, sort_keys=True))
    t0 = time.time()
    opt.zero_grad(set_to_none=True)
    while step < max_steps:
        if sampler is not None: sampler.set_epoch(step)
        for batch in loader:
            if step >= max_steps: break
            batch = move_to_device(batch, device)
            batch["_global_step"] = torch.tensor(step, device=device, dtype=torch.long)
            accum_idx = micro_step % grad_accum_steps
            should_step = accum_idx == grad_accum_steps - 1
            sync_ctx = model.no_sync() if distributed and isinstance(model, DistributedDataParallel) and not should_step else nullcontext()
            with sync_ctx:
                with torch.cuda.amp.autocast(enabled=amp_enabled, dtype=amp_dtype):
                    pred = model(batch)
                    losses = compute_losses(pred, batch, cfg)
                    loss = losses["loss_total"]
                if not torch.isfinite(loss):
                    diag_path = _write_nonfinite_diagnostic(
                        cfg=cfg,
                        out_dir=out_dir,
                        step=step,
                        micro_step=micro_step,
                        rank=rank,
                        local_rank=local_rank,
                        loss=loss,
                        losses=losses,
                        pred=pred,
                        batch=batch,
                    )
                    print(
                        json.dumps(
                            {
                                "event": "nonfinite_loss_diagnostic_saved",
                                "path": str(diag_path),
                                "rank": rank,
                                "local_rank": local_rank,
                                "step": step,
                                "micro_step": micro_step,
                                "loss": str(loss.detach()),
                            },
                            sort_keys=True,
                        ),
                        flush=True,
                    )
                    raise RuntimeError(f"Non-finite loss at step {step}: {loss}")
                scaled_loss = loss / float(grad_accum_steps)
                scaler.scale(scaled_loss).backward()
            micro_log = _scalar_losses(losses)
            micro_log.update(_model_scalar_logs(pred))
            micro_log.update(_batch_stats(batch, cfg))
            accum_micro_logs.append(micro_log)
            if args.smoke:
                # The MANO/camera prediction heads use zero-initialized final
                # layers for stable identity residuals. On the very first
                # backward pass this intentionally blocks gradients to the
                # upstream GGC memory and VGGT LoRA adapters. Smoke therefore
                # checks those upstream gradients from the second backward pass onward.
                smoke_grad_checks(model, rank, require_lora_grad=step > 0)
            micro_step += 1
            if not should_step:
                continue
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, float(opt_cfg.get("grad_clip", 1.0)), error_if_nonfinite=True)
            scaler.step(opt); scaler.update(); sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            should_log = step == 1 or step % int(cfg.get("logging", {}).get("log_every_steps", 10)) == 0
            if should_log:
                logs = _average_micro_logs(accum_micro_logs, world=world)
                logs = _average_logs_across_ranks(logs, device=device, distributed=distributed)
                logs.update({
                    "event": "train_step",
                    "step": step,
                    "micro_step": micro_step,
                    "grad_accum_steps": grad_accum_steps,
                    "elapsed_sec": round(time.time() - t0, 2),
                    "dynamic_image_budget": bool(cfg.get("training", {}).get("dynamic_image_budget", False)),
                })
                logs.update(_lr_logs(opt))
                if torch.cuda.is_available():
                    logs["max_mem_gb"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
            if is_rank0(rank) and should_log:
                print(json.dumps(logs, sort_keys=True))
                if writer is not None:
                    for k, v in logs.items():
                        if isinstance(v, (int, float)):
                            writer.add_scalar(tensorboard_tag(k), v, step)
                    writer.flush()
            accum_micro_logs.clear()
            if not args.smoke:
                ckpt_cfg = cfg.get("checkpoint", {})
                save_every = int(ckpt_cfg.get("save_every_steps", 1000))
                keep_steps = {int(s) for s in ckpt_cfg.get("keep_steps", [])}
                if save_every > 0 and step % save_every == 0:
                    save_ckpt(model, opt, sched, scaler, step, cfg, out_dir, rank)
                if step in keep_steps:
                    save_ckpt(model, opt, sched, scaler, step, cfg, out_dir, rank, f"checkpoint_step{step}.pt")
    if not args.smoke:
        save_ckpt(model, opt, sched, scaler, step, cfg, out_dir, rank)
    if writer is not None:
        writer.close()
    if distributed and dist.is_initialized(): dist.destroy_process_group()


if __name__ == "__main__":
    main()
