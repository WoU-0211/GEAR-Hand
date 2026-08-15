from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from gear_hand.checkpoint import load_checkpoint_state, validate_inference_state_for_model
from gear_hand.reconstruction.data_wds import POEMHandCropDataset, load_yaml_config, poem_hand_collate
from gear_hand.reconstruction.metrics import EvalAccumulator
from gear_hand.reconstruction.model import GEARHandModel


REFERENCE_NOTES = [
    "MPJPE/MPVPE and PCK/AUC follow the POEM-v2 evaluation convention.",
    "PA alignment follows the WiLoR batched SVD implementation.",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Evaluate a GEAR-Hand checkpoint on multi-view hand crops")
    parser.add_argument("--config", default="configs/reconstruction_refiner.yaml")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Training checkpoint.pt or a downloaded GEAR-Hand Safetensors release directory.",
    )
    parser.add_argument(
        "--protocol",
        choices=["ho3d", "dexycb", "oakink", "all", "all3"],
        default="all",
        help="'all' keeps the legacy HO3D+DexYCB eval; 'all3' evaluates HO3D+DexYCB+OakInk.",
    )
    parser.add_argument("--output-dir", default="outputs/eval/checkpoint")
    parser.add_argument("--device", default=None, help="Defaults to cuda if available, otherwise cpu.")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--split", default=None, help="Default: test for HO3D, DexYCB and OakInk.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--ho3d-batch-size", type=int, default=8, help="Override --batch-size for HO3D.")
    parser.add_argument("--dexycb-batch-size", type=int, default=6, help="Override --batch-size for DexYCB.")
    parser.add_argument("--oakink-batch-size", type=int, default=4, help="Override --batch-size for OakInk.")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--ho3d-num-workers", type=int, default=-1, help="Override --num-workers for HO3D.")
    parser.add_argument("--dexycb-num-workers", type=int, default=-1, help="Override --num-workers for DexYCB.")
    parser.add_argument("--oakink-num-workers", type=int, default=-1, help="Override --num-workers for OakInk.")
    parser.add_argument("--auc-steps", type=int, default=100)
    parser.add_argument("--amp", dest="amp", action="store_true", default=True, help="Use eval autocast. Enabled by default.")
    parser.add_argument("--no-amp", dest="amp", action="store_false", help="Disable eval autocast.")
    parser.add_argument(
        "--no-auto-reduce-batch-on-oom",
        action="store_true",
        help="Disable automatic per-protocol batch-size halving after CUDA OOM.",
    )
    return parser.parse_args()


def move_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if isinstance(value, torch.Tensor) else value
    return out


def load_checkpoint(model: GEARHandModel, checkpoint_path: str | Path, device: torch.device) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    state, checkpoint_info = load_checkpoint_state(checkpoint_path)
    validate_inference_state_for_model(model, state)
    incompatible = model.load_state_dict(state, strict=False)
    # These tensors may come from the separately downloaded official VGGT
    # checkpoint and MANO assets before GEAR-Hand learned tensors load.
    missing_keys = [
        key
        for key in incompatible.missing_keys
        if not key.startswith("mano.")
        and not (
            key.startswith("vggt.")
            and not key.endswith((".lora_A", ".lora_B"))
        )
    ]
    return {
        "checkpoint": str(checkpoint_path.resolve()),
        **checkpoint_info,
        "missing_keys": missing_keys,
        "unexpected_keys": list(incompatible.unexpected_keys),
    }


def _protocol_threshold(protocol: str) -> float:
    return 50.0 if protocol == "ho3d" else 20.0


def _default_split(protocol: str, split: str | None) -> str:
    if split:
        return split
    return "test"


def _protocol_batch_size(args: argparse.Namespace, protocol: str) -> int:
    if protocol == "ho3d" and int(args.ho3d_batch_size) > 0:
        return int(args.ho3d_batch_size)
    if protocol == "dexycb" and int(args.dexycb_batch_size) > 0:
        return int(args.dexycb_batch_size)
    if protocol == "oakink" and int(args.oakink_batch_size) > 0:
        return int(args.oakink_batch_size)
    return int(args.batch_size)


def _protocol_num_workers(args: argparse.Namespace, protocol: str) -> int:
    if protocol == "ho3d" and int(args.ho3d_num_workers) >= 0:
        return int(args.ho3d_num_workers)
    if protocol == "dexycb" and int(args.dexycb_num_workers) >= 0:
        return int(args.dexycb_num_workers)
    if protocol == "oakink" and int(args.oakink_num_workers) >= 0:
        return int(args.oakink_num_workers)
    return int(args.num_workers)


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    msg = str(exc).lower()
    return "cuda out of memory" in msg or "outofmemoryerror" in msg


def _batch_size_retry_schedule(initial_batch_size: int) -> list[int]:
    batch_size = max(1, int(initial_batch_size))
    schedule: list[int] = []
    while batch_size >= 1:
        schedule.append(batch_size)
        if batch_size == 1:
            break
        batch_size = max(1, batch_size // 2)
    return schedule


def _dataset_cfg(base_cfg: dict[str, Any], protocol: str, split: str, max_samples: int) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("data", {})
    cfg["data"]["datasets"] = [protocol]
    cfg["data"]["max_samples"] = int(max_samples or 0)
    cfg["data"]["samples_per_epoch"] = 0
    cfg.setdefault("training", {})
    cfg["training"]["batch_size"] = 1
    return cfg


def _jsonify_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    out = {}
    for key, value in metrics.items():
        if isinstance(value, (int, float, str)) or value is None:
            out[key] = value
        else:
            out[key] = value
    return out


def evaluate_protocol(
    model: GEARHandModel,
    base_cfg: dict[str, Any],
    protocol: str,
    split: str,
    output_dir: Path,
    device: torch.device,
    max_samples: int = 0,
    batch_size: int = 1,
    num_workers: int = 0,
    auc_steps: int = 100,
    amp: bool = False,
) -> dict[str, Any]:
    cfg = _dataset_cfg(base_cfg, protocol, split, max_samples)
    try:
        dataset = POEMHandCropDataset(cfg, split=split)
    except RuntimeError as exc:
        if protocol == "dexycb" and split == "test":
            raise RuntimeError(
                "DexYCB test split was requested, but DexYCB_mv_test-*.tar was not found. "
                "Refusing to silently evaluate on train split."
            ) from exc
        if protocol == "oakink" and split == "test":
            raise RuntimeError(
                "OakInk test split was requested, but Oakink_mv_test-*.tar was not found. "
                "Refusing to silently evaluate on train/val split."
            ) from exc
        raise

    loader_kwargs = {
        "batch_size": int(batch_size),
        "shuffle": False,
        "num_workers": int(num_workers),
        "pin_memory": device.type == "cuda",
        "collate_fn": poem_hand_collate,
        "drop_last": False,
    }
    if int(num_workers) > 0:
        loader_kwargs.update({"persistent_workers": True, "prefetch_factor": 2})
    loader = DataLoader(dataset, **loader_kwargs)
    accumulator = EvalAccumulator(
        protocol=protocol,
        auc_threshold_max_mm=_protocol_threshold(protocol),
        auc_steps=int(auc_steps),
        pa_mpvpe_alignment_source="vertices",
    )
    print(
        json.dumps(
            {
                "event": "eval_start",
                "protocol": protocol,
                "split": split,
                "num_samples": len(dataset),
                "batch_size": batch_size,
                "num_workers": int(num_workers),
                "amp": bool(amp and device.type == "cuda"),
                "deterministic_views": True,
                "shuffle": False,
            },
            sort_keys=True,
        ),
        flush=True,
    )
    dtype = torch.bfloat16 if base_cfg.get("training", {}).get("amp_dtype", "bf16") == "bf16" else torch.float16
    eval_cfg = base_cfg.get("eval", {})
    loss_cfg = base_cfg.get("loss", {})
    joint_target = str(eval_cfg.get("joint_target", loss_cfg.get("joint_target", "raw"))).lower()
    joint2d_target = str(eval_cfg.get("joint2d_target", loss_cfg.get("joint2d_target", "raw"))).lower()
    use_mesh_joint_target = joint_target in {"mesh", "mesh_from_verts", "mano_mesh", "mesh_derived"}
    use_mesh_joint2d_target = joint2d_target in {"mesh", "mesh_projected", "mesh_from_verts", "mano_mesh"}
    model.eval()
    t0 = time.time()
    with torch.inference_mode():
        for step, batch_cpu in enumerate(loader, start=1):
            batch = move_to_device(batch_cpu, device)
            with torch.autocast(device_type="cuda", enabled=amp and device.type == "cuda", dtype=dtype):
                out = model(batch)
            gt_joints = out.get("target_joints_3d_mesh", batch["target_joints_3d"]) if use_mesh_joint_target else batch["target_joints_3d"]
            metric_batch = batch
            if use_mesh_joint2d_target and "target_joints_2d_mesh" in out:
                metric_batch = dict(batch)
                metric_batch["target_joints_2d_raw"] = batch["target_joints_2d"]
                metric_batch["target_joints_2d"] = out["target_joints_2d_mesh"]
            accumulator.update(
                pred_joints=out["pred_joints"].float(),
                pred_verts=out["pred_verts"].float(),
                gt_joints=gt_joints.float(),
                gt_verts=batch["target_verts_3d"].float(),
                batch=metric_batch,
                pred_joints_2d=out.get("pred_joints_2d"),
            )
            if step == 1 or step % 20 == 0 or step == len(loader):
                elapsed = max(time.time() - t0, 1e-6)
                print(
                    json.dumps(
                        {
                            "event": "eval_progress",
                            "protocol": protocol,
                            "batches_done": step,
                            "batches_total": len(loader),
                            "samples_done": len(accumulator.per_sample),
                            "elapsed_sec": round(elapsed, 2),
                            "samples_per_sec": round(len(accumulator.per_sample) / elapsed, 4),
                        },
                        sort_keys=True,
                    ),
                    flush=True,
                )

    metrics = accumulator.summarize()
    metrics.update(
        {
            "split": split,
            "batch_size": batch_size,
            "max_samples": int(max_samples or 0),
            "reference_notes": REFERENCE_NOTES,
            "headline_metrics": ["rr_mpjpe_mm", "rr_mpvpe_mm", "pa_mpjpe_mm", "pa_mpvpe_mm", "auc_j", "auc_v"],
            "auc_j_auc_v_are_rr_auc_for_backward_compatibility": True,
            "table_metrics": [
                "rr_mpjpe_mm",
                "rr_auc_j",
                "rr_mpvpe_mm",
                "rr_auc_v",
                "pa_mpjpe_mm",
                "pa_auc_j",
                "pa_mpvpe_mm",
                "pa_auc_v",
            ],
            "absolute_metrics_are_diagnostic_only": True,
        }
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / f"{protocol}_metrics.json"
    per_sample_path = output_dir / f"per_sample_{protocol}.jsonl"
    metrics_path.write_text(json.dumps(_jsonify_metrics(metrics), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with per_sample_path.open("w", encoding="utf-8") as f:
        for row in accumulator.per_sample:
            f.write(json.dumps(row, sort_keys=True) + "\n")
    print(json.dumps({"event": "eval_done", "protocol": protocol, "metrics_path": str(metrics_path), **metrics}, sort_keys=True), flush=True)
    return metrics


def evaluate_protocol_with_oom_retry(
    model: GEARHandModel,
    base_cfg: dict[str, Any],
    protocol: str,
    split: str,
    output_dir: Path,
    device: torch.device,
    max_samples: int = 0,
    batch_size: int = 1,
    num_workers: int = 0,
    auc_steps: int = 100,
    amp: bool = False,
    auto_reduce_batch_on_oom: bool = True,
) -> dict[str, Any]:
    schedule = _batch_size_retry_schedule(batch_size) if auto_reduce_batch_on_oom else [max(1, int(batch_size))]
    last_oom_message = ""
    for attempt_idx, attempt_batch_size in enumerate(schedule, start=1):
        try:
            print(
                json.dumps(
                    {
                        "event": "eval_attempt",
                        "protocol": protocol,
                        "attempt": attempt_idx,
                        "batch_size": attempt_batch_size,
                        "auto_reduce_batch_on_oom": auto_reduce_batch_on_oom,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            return evaluate_protocol(
                model=model,
                base_cfg=base_cfg,
                protocol=protocol,
                split=split,
                output_dir=output_dir,
                device=device,
                max_samples=max_samples,
                batch_size=attempt_batch_size,
                num_workers=num_workers,
                auc_steps=auc_steps,
                amp=amp,
            )
        except BaseException as exc:
            if not _is_cuda_oom(exc) or attempt_batch_size == 1 or not auto_reduce_batch_on_oom:
                raise
            last_oom_message = str(exc).splitlines()[0]
            next_batch_size = schedule[attempt_idx] if attempt_idx < len(schedule) else None
            print(
                json.dumps(
                    {
                        "event": "eval_oom_retry",
                        "protocol": protocol,
                        "failed_batch_size": attempt_batch_size,
                        "next_batch_size": next_batch_size,
                        "error": last_oom_message,
                    },
                    sort_keys=True,
                ),
                flush=True,
            )
            exc.__traceback__ = None
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)
    raise RuntimeError(f"Evaluation failed after OOM retries for protocol={protocol}: {last_oom_message}") from None


def combine_metrics(results: dict[str, dict[str, Any]], output_dir: Path) -> dict[str, Any]:
    total = sum(int(m.get("num_samples", 0)) for m in results.values())
    combined: dict[str, Any] = {
        "protocol": "all",
        "num_samples": total,
        "protocols": results,
        "reference_notes": REFERENCE_NOTES,
        "headline_metrics": ["rr_mpjpe_mm", "rr_mpvpe_mm", "pa_mpjpe_mm", "pa_mpvpe_mm", "auc_j", "auc_v"],
        "auc_j_auc_v_are_rr_auc_for_backward_compatibility": True,
        "table_metrics": [
            "rr_mpjpe_mm",
            "rr_auc_j",
            "rr_mpvpe_mm",
            "rr_auc_v",
            "pa_mpjpe_mm",
            "pa_auc_j",
            "pa_mpvpe_mm",
            "pa_auc_v",
        ],
        "absolute_metrics_are_diagnostic_only": True,
        "auc_note": "AUC is reported per protocol because HO3D and DexYCB use different threshold ranges.",
    }
    metric_keys = [
        "rr_mpjpe_mm",
        "rr_mpvpe_mm",
        "pa_mpjpe_mm",
        "pa_mpvpe_mm",
        "joint2d_l1_px",
        "joint2d_l2_px",
        "absolute_mpjpe_mm_diagnostic",
        "absolute_mpvpe_mm_diagnostic",
        "root_mpjpe_mm_diagnostic",
    ]
    for key in metric_keys:
        vals = []
        weights = []
        for metric in results.values():
            value = metric.get(key)
            n = int(metric.get("num_samples", 0))
            if isinstance(value, (int, float)) and n > 0:
                vals.append(float(value) * n)
                weights.append(n)
        combined[f"weighted_{key}"] = sum(vals) / sum(weights) if weights else float("nan")
    path = output_dir / "metrics_all.json"
    path.write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return combined


def main() -> None:
    args = parse_args()
    cfg = load_yaml_config(args.config)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(json.dumps({"event": "metric_references", "reference_notes": REFERENCE_NOTES}, sort_keys=True), flush=True)
    model = GEARHandModel(cfg).to(device)
    ckpt_info = load_checkpoint(model, args.checkpoint, device)
    model.eval()
    print(json.dumps({"event": "checkpoint_loaded", **ckpt_info}, sort_keys=True), flush=True)
    if ckpt_info["missing_keys"] or ckpt_info["unexpected_keys"]:
        print(json.dumps({"event": "checkpoint_load_warning", **ckpt_info}, sort_keys=True), flush=True)

    if args.protocol == "all":
        protocols = ["ho3d", "dexycb"]
    elif args.protocol == "all3":
        protocols = ["ho3d", "dexycb", "oakink"]
    else:
        protocols = [args.protocol]
    results: dict[str, dict[str, Any]] = {}
    for protocol in protocols:
        split = _default_split(protocol, args.split)
        results[protocol] = evaluate_protocol_with_oom_retry(
            model=model,
            base_cfg=cfg,
            protocol=protocol,
            split=split,
            output_dir=output_dir,
            device=device,
            max_samples=args.max_samples,
            batch_size=_protocol_batch_size(args, protocol),
            num_workers=_protocol_num_workers(args, protocol),
            auc_steps=args.auc_steps,
            amp=args.amp,
            auto_reduce_batch_on_oom=not args.no_auto_reduce_batch_on_oom,
        )
    if args.protocol in {"all", "all3"}:
        combined = combine_metrics(results, output_dir)
        print(json.dumps({"event": "eval_all_done", "metrics_all_path": str(output_dir / "metrics_all.json"), **combined}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
