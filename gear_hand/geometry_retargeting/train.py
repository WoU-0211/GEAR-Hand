from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter

from vggt.models.vggt import VGGT

from .data import HandCropMultiViewDataset, handcrop_collate, load_yaml_config
from .lora import (
    assert_lora_only_trainable,
    count_parameters,
    inject_aggregator_attention_lora,
    load_lora_state_dict,
    lora_state_dict,
)
from .losses import compute_handcrop_loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Geometry-first VGGT aggregator LoRA retargeting.")
    parser.add_argument("--config", default="configs/geometry_retargeting_virtualcrop.yaml")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--index-mode", choices=["filesystem"], default=None)
    parser.add_argument("--max-views", type=int, default=None)
    parser.add_argument("--smoke-forward-backward", action="store_true")
    parser.add_argument("--small-overfit", action="store_true")
    parser.add_argument("--fixed-overfit-batch", action="store_true")
    parser.add_argument("--no-save", action="store_true")
    return parser.parse_args()


def setup_distributed() -> tuple[bool, int, int, int]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed and not dist.is_initialized():
        dist.init_process_group(backend="nccl")
    rank = dist.get_rank() if distributed else 0
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    return distributed, rank, local_rank, world_size


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def is_rank0(rank: int) -> bool:
    return rank == 0


def build_tensorboard_writer(cfg: dict[str, Any], rank: int) -> SummaryWriter | None:
    log_cfg = cfg.get("logging", {})
    if not is_rank0(rank) or not bool(log_cfg.get("tensorboard", True)):
        return None
    output_root = Path(cfg["project"].get("output_root", "outputs/geometry_retargeting"))
    tb_root = Path(log_cfg.get("tensorboard_dir", output_root / "tensorboard"))
    if not tb_root.is_absolute():
        tb_root = Path(cfg["project"].get("official_vggt_path", ".")) / tb_root
    run_name = str(log_cfg.get("run_name") or time.strftime("run_%Y%m%d_%H%M%S"))
    writer = SummaryWriter(log_dir=str(tb_root / run_name))
    print(f"TensorBoard log dir: {tb_root / run_name}")
    return writer


def build_model(cfg: dict[str, Any], device: torch.device, rank: int) -> torch.nn.Module:
    model = VGGT(img_size=int(cfg["image"]["crop_size"]), enable_track=False)
    checkpoint_path = cfg["project"].get("official_checkpoint_path")
    if checkpoint_path:
        load_base_checkpoint(model, checkpoint_path, rank=rank)
    report = inject_aggregator_attention_lora(
        model,
        rank=int(cfg["lora"]["rank"]),
        alpha=float(cfg["lora"]["alpha"]),
        dropout=float(cfg["lora"].get("dropout", 0.0)),
        target_modules=tuple(cfg["lora"].get("modules", ["qkv", "proj"])),
    )
    assert_lora_only_trainable(model)
    if is_rank0(rank):
        print(f"Injected {len(report.module_names)} LoRA Linear modules")
        print(f"Trainable parameters: {report.trainable_params:,} / {report.total_params:,}")
        print("First LoRA modules:", ", ".join(report.module_names[:6]))
    return model.to(device)


def load_base_checkpoint(model: torch.nn.Module, checkpoint_path: str | Path, rank: int = 0) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(ckpt, dict) and "model" in ckpt:
        state = ckpt["model"]
    elif isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        state = ckpt
    else:
        raise TypeError(f"Unsupported checkpoint type: {type(ckpt)!r}")
    clean_state = {}
    for key, value in state.items():
        clean_key = key[7:] if key.startswith("module.") else key
        clean_state[clean_key] = value
    missing, unexpected = model.load_state_dict(clean_state, strict=False)
    if is_rank0(rank):
        print(f"Loaded VGGT checkpoint: {checkpoint_path}")
        print(f"Missing keys: {len(missing)}; unexpected keys: {len(unexpected)}")
        if missing:
            print("Missing sample:", missing[:8])
        if unexpected:
            print("Unexpected sample:", unexpected[:8])


def build_optimizer(model: torch.nn.Module, cfg: dict[str, Any]) -> torch.optim.Optimizer:
    opt_cfg = cfg["optimizer"]
    params = [p for p in model.parameters() if p.requires_grad]
    return torch.optim.AdamW(
        params,
        lr=float(opt_cfg["lr"]),
        betas=tuple(float(x) for x in opt_cfg.get("betas", [0.9, 0.95])),
        weight_decay=float(opt_cfg.get("weight_decay", 0.01)),
    )


class WarmupCosine:
    def __init__(self, optimizer: torch.optim.Optimizer, base_lr: float, warmup_steps: int, total_steps: int, min_lr: float):
        self.optimizer = optimizer
        self.base_lr = float(base_lr)
        self.warmup_steps = int(warmup_steps)
        self.total_steps = max(int(total_steps), 1)
        self.min_lr = float(min_lr)
        self.step_num = 0
        self.step()

    def state_dict(self) -> dict[str, Any]:
        return {"step_num": self.step_num}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.step_num = int(state.get("step_num", 0))
        self._apply_lr()

    def step(self) -> None:
        self.step_num += 1
        self._apply_lr()

    def _apply_lr(self) -> None:
        if self.warmup_steps > 0 and self.step_num <= self.warmup_steps:
            lr = self.base_lr * self.step_num / float(self.warmup_steps)
        else:
            span = max(self.total_steps - self.warmup_steps, 1)
            t = min(max(self.step_num - self.warmup_steps, 0) / span, 1.0)
            lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1.0 + math.cos(math.pi * t))
        for group in self.optimizer.param_groups:
            group["lr"] = lr


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device, non_blocking=True)
        elif isinstance(value, dict):
            out[key] = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in value.items()}
        else:
            out[key] = value
    return out


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    scaler: torch.cuda.amp.GradScaler,
    step: int,
    cfg: dict[str, Any],
    output_dir: Path,
    rank: int,
) -> None:
    if not is_rank0(rank):
        return
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    lora = lora_state_dict(raw_model)
    torch.save({"step": step, "lora": lora, "config": cfg}, output_dir / "lora.pt")
    torch.save(
        {
            "step": step,
            "model": raw_model.state_dict(),
            "lora": lora,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "config": cfg,
        },
        output_dir / "checkpoint.pt",
    )


def resume_training(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: WarmupCosine,
    scaler: torch.cuda.amp.GradScaler,
    resume_path: str | Path,
    device: torch.device,
    rank: int,
) -> int:
    ckpt = torch.load(resume_path, map_location=device)
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    if "model" in ckpt:
        raw_model.load_state_dict(ckpt["model"], strict=False)
    elif "lora" in ckpt:
        load_lora_state_dict(raw_model, ckpt["lora"], strict=False)
    if "optimizer" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer"])
    if "scheduler" in ckpt:
        scheduler.load_state_dict(ckpt["scheduler"])
    if "scaler" in ckpt:
        scaler.load_state_dict(ckpt["scaler"])
    start = int(ckpt.get("step", 0))
    if is_rank0(rank):
        print(f"Resumed from {resume_path} at step {start}")
    return start


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    if args.small_overfit:
        cfg["training"]["samples_per_epoch"] = 16
        cfg["training"]["max_steps"] = 300
        cfg["scheduler"]["warmup_steps"] = 0
        cfg["project"]["output_root"] = "outputs/geometry_retargeting/small_overfit"
        cfg.setdefault("logging", {})["log_every_steps"] = 1
        cfg["logging"]["run_name"] = cfg["logging"].get("run_name") or "small_overfit_fixed_batch"
        args.fixed_overfit_batch = True
        args.max_views = args.max_views or 2
    if args.smoke_forward_backward:
        cfg["training"]["samples_per_epoch"] = 1
        cfg["training"]["max_steps"] = 1
        cfg.setdefault("logging", {})["tensorboard"] = False
        args.max_views = args.max_views or 1
        args.no_save = True
    distributed, rank, local_rank, world_size = setup_distributed()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    model = build_model(cfg, device=device, rank=rank)
    optimizer = build_optimizer(model, cfg)
    max_steps = int(args.max_steps or cfg["training"].get("max_steps", 1000))
    scheduler = WarmupCosine(
        optimizer,
        base_lr=float(cfg["optimizer"]["lr"]),
        warmup_steps=int(cfg["scheduler"].get("warmup_steps", 2000)),
        total_steps=max_steps,
        min_lr=float(cfg["scheduler"].get("min_lr", 1e-6)),
    )
    scaler = torch.cuda.amp.GradScaler(enabled=bool(cfg["training"].get("mixed_precision", True)) and device.type == "cuda")
    if distributed:
        model = DistributedDataParallel(model, device_ids=[local_rank], find_unused_parameters=False)
    start_step = 0
    if args.resume:
        start_step = resume_training(model, optimizer, scheduler, scaler, args.resume, device=device, rank=rank)
    dataset = HandCropMultiViewDataset(
        cfg,
        split="train",
        index_mode=args.index_mode,
        max_views=args.max_views,
    )
    sampler = DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=True,
        seed=int(cfg.get("training", {}).get("seed", 12345)),
        drop_last=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(args.batch_size or cfg["training"].get("batch_size", 1)),
        shuffle=False,
        sampler=sampler,
        num_workers=int(args.num_workers if args.num_workers is not None else cfg["training"].get("num_workers", 0)),
        pin_memory=device.type == "cuda",
        collate_fn=handcrop_collate,
        drop_last=False,
    )
    if is_rank0(rank):
        print(f"Dataset names: {dataset.dataset_names}")
        print(f"Indexed counts: {json.dumps({k: len(v) for k, v in dataset.index.items()}, sort_keys=True)}")
    writer = build_tensorboard_writer(cfg, rank)
    fixed_batch = None
    if args.fixed_overfit_batch:
        fixed_batch = move_batch_to_device(next(iter(loader)), device)
        if is_rank0(rank):
            print(
                "Fixed overfit batch:",
                json.dumps(
                    {
                        "dataset_name": fixed_batch["dataset_name"],
                        "scene_id": fixed_batch["scene_id"],
                        "view_ids": fixed_batch["view_ids"],
                        "num_views": fixed_batch["view_mask"].sum(dim=1).detach().cpu().tolist(),
                    },
                    sort_keys=True,
                ),
            )
    ckpt_dir = Path(cfg["project"].get("output_root", "outputs/geometry_retargeting")) / "checkpoints"
    step = start_step
    model.train()
    t0 = time.time()
    while step < max_steps:
        if fixed_batch is not None:
            batches = [fixed_batch]
        else:
            epoch = step // max(len(loader), 1)
            batch_offset = step % max(len(loader), 1)
            dataset.set_epoch(epoch)
            sampler.set_epoch(epoch)
            batches = loader
        for batch_index, batch in enumerate(batches):
            if fixed_batch is None and batch_index < batch_offset:
                continue
            if step >= max_steps:
                break
            if fixed_batch is None:
                batch = move_batch_to_device(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(
                enabled=bool(cfg["training"].get("mixed_precision", True)) and device.type == "cuda",
                dtype=torch.float16,
            ):
                predictions = model(batch["images"])
                losses = compute_handcrop_loss(predictions, batch, cfg)
                loss = losses["loss_total"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at step {step}: {float(loss.detach().cpu())}")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [p for p in (model.module if isinstance(model, DistributedDataParallel) else model).parameters() if p.requires_grad],
                float(cfg["optimizer"].get("grad_clip", 1.0)),
            )
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1
            if is_rank0(rank) and (step == 1 or step % int(cfg["logging"].get("log_every_steps", 10)) == 0):
                msg = {
                    "step": step,
                    "lr": optimizer.param_groups[0]["lr"],
                    "elapsed_sec": round(time.time() - t0, 2),
                    **{k: float(v.detach().cpu()) for k, v in losses.items()},
                }
                print(json.dumps(msg, sort_keys=True))
            if writer is not None:
                writer.add_scalar("optim/lr", optimizer.param_groups[0]["lr"], step)
                for key, value in losses.items():
                    writer.add_scalar(f"loss/{key}", float(value.detach().cpu()), step)
                writer.add_scalar("data/num_views", float(batch["view_mask"].sum(dim=1).float().mean().detach().cpu()), step)
            if not args.no_save and step % int(cfg["checkpoint"].get("save_every_steps", 500)) == 0:
                save_checkpoint(model, optimizer, scheduler, scaler, step, cfg, ckpt_dir, rank)
    if not args.no_save:
        save_checkpoint(model, optimizer, scheduler, scaler, step, cfg, ckpt_dir, rank)
    raw_model = model.module if isinstance(model, DistributedDataParallel) else model
    assert_lora_only_trainable(raw_model)
    trainable, total = count_parameters(raw_model)
    if is_rank0(rank):
        print(f"Finished at step {step}. Trainable parameters: {trainable:,} / {total:,}")
    if writer is not None:
        writer.flush()
        writer.close()
    cleanup_distributed()


if __name__ == "__main__":
    main()
