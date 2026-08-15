from __future__ import annotations

import argparse
import json
import math
import random
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from gear_hand.geometry_retargeting.data import (
    build_adapters,
    build_sample_index,
    handcrop_collate,
    load_yaml_config,
    sample_to_training_tensors,
)
from gear_hand.geometry_retargeting.geometry import colorize_depth, make_grid, save_image, save_json, save_ply
from gear_hand.geometry_retargeting.lora import load_lora_state_dict
from gear_hand.geometry_retargeting.losses import compute_handcrop_loss
from gear_hand.geometry_retargeting.train import build_model
from vggt.utils.pose_enc import extri_intri_to_pose_encoding


VIEW_COUNTS = {
    "dexycb": (1, 2, 5, 8),
    "ho3d": (1, 2, 5),
    "hggt_synthetic": (1, 2, 5, 8),
}


def _to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor):
            out[key] = value.to(device, non_blocking=True)
        elif isinstance(value, dict):
            out[key] = {k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in value.items()}
        else:
            out[key] = value
    return out


def _pick_sample(dataset_name: str, cfg: dict[str, Any], seed: int, max_scan: int) -> tuple[Any, dict[str, Any]]:
    adapters = build_adapters(cfg)
    index = build_sample_index(cfg, index_mode="filesystem")
    specs = list(index[dataset_name])
    rng = random.Random(seed + hash(dataset_name) % 100003)
    rng.shuffle(specs)
    min_views = max(VIEW_COUNTS[dataset_name])
    if dataset_name == "ho3d":
        min_views = 5
    last_error = None
    for spec in specs[:max_scan]:
        try:
            sample = adapters[dataset_name].load_example(spec.cfg)
        except Exception as exc:
            last_error = repr(exc)
            continue
        if len(sample.get("views", [])) >= min_views and sample.get("has_depth") and sample.get("has_point"):
            return spec, sample
    raise RuntimeError(f"Could not find valid {dataset_name} sample in first {max_scan} shuffled specs; last={last_error}")


def _tensor_to_rgb(images: torch.Tensor) -> list[np.ndarray]:
    arr = images.detach().cpu().numpy()
    out = []
    for img in arr:
        out.append(np.clip(np.moveaxis(img, 0, -1) * 255.0, 0, 255).astype(np.uint8))
    return out


def _masked_metrics(pred: np.ndarray, gt: np.ndarray, mask: np.ndarray, kind: str) -> dict[str, float]:
    valid = mask.astype(bool) & np.isfinite(pred).all(axis=-1) if pred.ndim == gt.ndim and pred.ndim == 4 else mask.astype(bool)
    if pred.ndim == gt.ndim and pred.ndim == 4:
        err = np.linalg.norm(pred - gt, axis=-1)
    else:
        err = np.abs(pred - gt)
    valid = valid & np.isfinite(err)
    if not np.any(valid):
        return {f"{kind}_valid_pixels": 0.0}
    vals = err[valid].astype(np.float64)
    return {
        f"{kind}_valid_pixels": float(vals.size),
        f"{kind}_mae": float(vals.mean()),
        f"{kind}_median": float(np.median(vals)),
        f"{kind}_p90": float(np.percentile(vals, 90)),
        f"{kind}_p95": float(np.percentile(vals, 95)),
        f"{kind}_rmse": float(np.sqrt(np.mean(vals * vals))),
    }


def _point_arrays_to_ply(path: Path, points: np.ndarray, colors: np.ndarray, mask: np.ndarray, max_points: int = 220000) -> None:
    pts = points[mask.astype(bool)]
    cols = colors[mask.astype(bool)]
    if pts.shape[0] > max_points:
        idx = np.linspace(0, pts.shape[0] - 1, max_points).astype(np.int64)
        pts = pts[idx]
        cols = cols[idx]
    save_ply(path, pts, cols, max_points=None)


def _backproject_depth_scaled_to_first_map(
    depth_scaled: np.ndarray,
    k_crop: np.ndarray,
    rel_w2c_scaled: np.ndarray,
    mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Backproject scaled crop depth into the scaled first-view frame.

    The training target stores depth/points divided by the per-sample scale and
    relative world-to-camera translations divided by the same scale. Using these
    scaled quantities together keeps the output in the same coordinate system as
    the model's point-head target.
    """
    valid = mask.astype(bool) & np.isfinite(depth_scaled) & (depth_scaled > 0)
    h, w = depth_scaled.shape
    point_map = np.zeros((h, w, 3), dtype=np.float32)
    ys, xs = np.nonzero(valid)
    if xs.size == 0:
        return point_map, valid
    z = depth_scaled[ys, xs].astype(np.float64)
    pix = np.stack([xs.astype(np.float64), ys.astype(np.float64), np.ones_like(z)], axis=0)
    points_cam = (np.linalg.inv(k_crop.astype(np.float64)) @ pix) * z[None, :]
    points_cam_h = np.vstack([points_cam, np.ones((1, points_cam.shape[1]), dtype=np.float64)])
    rel = rel_w2c_scaled.astype(np.float64)
    points_first = (np.linalg.inv(rel) @ points_cam_h)[:3].T.astype(np.float32)
    point_map[ys, xs] = points_first
    return point_map, valid


def _render_points(points: np.ndarray, colors: np.ndarray, title: str, size: int = 900) -> Image.Image:
    finite = np.isfinite(points).all(axis=1)
    pts = points[finite]
    cols = colors[finite]
    if pts.shape[0] == 0:
        im = Image.new("RGB", (size, size), (18, 18, 18))
        ImageDraw.Draw(im).text((20, 20), f"{title}: empty", fill=(255, 255, 255))
        return im
    if pts.shape[0] > 250000:
        idx = np.linspace(0, pts.shape[0] - 1, 250000).astype(np.int64)
        pts = pts[idx]
        cols = cols[idx]
    center = np.median(pts, axis=0)
    dist = np.linalg.norm(pts - center, axis=1)
    keep = dist <= np.percentile(dist, 99.0)
    pts = pts[keep]
    cols = cols[keep]
    x = pts - np.median(pts, axis=0)
    try:
        _, _, vh = np.linalg.svd(x[:: max(1, len(x) // 50000)], full_matrices=False)
        coords = x @ vh[:3].T
    except Exception:
        coords = x
    xy = coords[:, :2]
    z = coords[:, 2]
    lo = np.percentile(xy, 1.0, axis=0)
    hi = np.percentile(xy, 99.0, axis=0)
    span = np.maximum(hi - lo, 1e-6)
    norm = ((xy - lo) / span) * 0.84 + 0.08
    px = np.rint(norm[:, 0] * (size - 1)).astype(np.int32)
    py = np.rint((1.0 - norm[:, 1]) * (size - 1)).astype(np.int32)
    valid = (px >= 0) & (px < size) & (py >= 0) & (py < size)
    px, py, z, cols = px[valid], py[valid], z[valid], cols[valid]
    order = np.argsort(z)
    px, py, cols = px[order], py[order], cols[order]
    canvas = np.full((size, size, 3), 18, dtype=np.uint8)
    canvas[py, px] = cols
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        canvas[np.clip(py + dy, 0, size - 1), np.clip(px + dx, 0, size - 1)] = cols
    im = Image.fromarray(canvas, "RGB")
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, size, 34], fill=(0, 0, 0))
    draw.text((12, 9), title, fill=(255, 255, 255))
    return im


def _save_point_preview(path: Path, points: np.ndarray, colors: np.ndarray, mask: np.ndarray, title: str) -> None:
    pts = points[mask.astype(bool)]
    cols = colors[mask.astype(bool)]
    path.parent.mkdir(parents=True, exist_ok=True)
    _render_points(pts, cols, title).save(path)


def _save_error_vis(path: Path, err: np.ndarray, mask: np.ndarray, label: str) -> None:
    out = np.zeros((*err.shape, 3), dtype=np.uint8)
    valid = mask.astype(bool) & np.isfinite(err)
    if np.any(valid):
        hi = float(np.percentile(err[valid], 95))
        hi = max(hi, 1e-6)
        norm = np.clip(err / hi, 0, 1)
        # Simple blue-red ramp without depending on matplotlib.
        out[..., 0] = (norm * 255).astype(np.uint8)
        out[..., 1] = ((1.0 - np.abs(norm - 0.5) * 2.0) * 180).astype(np.uint8)
        out[..., 2] = ((1.0 - norm) * 255).astype(np.uint8)
        out[~valid] = 0
    im = Image.fromarray(out, "RGB")
    draw = ImageDraw.Draw(im)
    draw.rectangle([0, 0, min(360, im.width), 24], fill=(0, 0, 0))
    draw.text((8, 6), label, fill=(255, 255, 255))
    path.parent.mkdir(parents=True, exist_ok=True)
    im.save(path)


def _write_subset_outputs(
    out_dir: Path,
    item: dict[str, Any],
    predictions: dict[str, torch.Tensor],
    losses: dict[str, torch.Tensor],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    scale = float(item["scale"].item())
    images = item["images"]
    rgb = _tensor_to_rgb(images)
    mask = item["point_mask"].detach().cpu().numpy().astype(bool)
    gt_depth_scaled = item["depth"].detach().cpu().numpy()
    gt_depth_m = gt_depth_scaled * scale
    gt_points_scaled = item["point_map_first"].detach().cpu().numpy()
    gt_points_m = gt_points_scaled * scale
    pred_depth_scaled = predictions["depth"][0].squeeze(-1).detach().float().cpu().numpy()
    pred_depth_m = pred_depth_scaled * scale
    pred_points_scaled = predictions["world_points"][0].detach().float().cpu().numpy()
    pred_points_m = pred_points_scaled * scale
    intrinsics = item["intrinsics"].detach().cpu().numpy()
    extrinsics_w2c_scaled = item["extrinsics_w2c"].detach().cpu().numpy()
    depth_backproj_scaled = np.zeros_like(pred_points_scaled, dtype=np.float32)
    depth_backproj_mask = np.zeros_like(mask, dtype=bool)
    for i in range(pred_depth_scaled.shape[0]):
        depth_backproj_scaled[i], depth_backproj_mask[i] = _backproject_depth_scaled_to_first_map(
            pred_depth_scaled[i], intrinsics[i], extrinsics_w2c_scaled[i], mask[i]
        )
    depth_backproj_m = depth_backproj_scaled * scale
    pred_pose = predictions["pose_enc"][0].detach().float().cpu().numpy()
    target_pose = extri_intri_to_pose_encoding(
        item["extrinsics_w2c"][None, :, :3, :4],
        item["intrinsics"][None],
        item["images"].shape[-2:],
    )[0].detach().float().cpu().numpy()

    np.savez_compressed(
        out_dir / "gt_pred_values.npz",
        images=images.detach().cpu().numpy(),
        depth_mask=mask,
        scale=np.asarray(scale, dtype=np.float32),
        gt_depth_scaled=gt_depth_scaled,
        pred_depth_scaled=pred_depth_scaled,
        gt_depth_m=gt_depth_m,
        pred_depth_m=pred_depth_m,
        gt_point_first_scaled=gt_points_scaled,
        pred_point_first_scaled=pred_points_scaled,
        pred_depth_backproj_point_first_scaled=depth_backproj_scaled,
        gt_point_first_m=gt_points_m,
        pred_point_first_m=pred_points_m,
        pred_depth_backproj_point_first_m=depth_backproj_m,
        pred_depth_backproj_mask=depth_backproj_mask,
        target_pose_enc=target_pose,
        pred_pose_enc=pred_pose,
        intrinsics=intrinsics,
        extrinsics_w2c=extrinsics_w2c_scaled,
    )

    labels = [str(v) for v in item["view_ids"]]
    make_grid(rgb, labels).save(out_dir / "crop_rgb_grid.png")
    make_grid([colorize_depth(gt_depth_m[i], mask[i]) for i in range(len(rgb))], labels).save(out_dir / "gt_depth_m_grid.png")
    make_grid([colorize_depth(pred_depth_m[i], mask[i]) for i in range(len(rgb))], labels).save(out_dir / "pred_depth_m_grid.png")
    depth_err = np.abs(pred_depth_m - gt_depth_m)
    err_imgs = []
    for i in range(len(rgb)):
        p = out_dir / "views" / labels[i] / "depth_abs_error_m.png"
        _save_error_vis(p, depth_err[i], mask[i], "depth abs err (m)")
        err_imgs.append(np.asarray(Image.open(p).convert("RGB")))
    make_grid(err_imgs, labels).save(out_dir / "depth_abs_error_m_grid.png")

    view_summaries = []
    all_gt_pts, all_pred_pts, all_depth_backproj_pts, all_cols, all_depth_backproj_cols = [], [], [], [], []
    for i, view_id in enumerate(labels):
        view_dir = out_dir / "views" / view_id
        view_dir.mkdir(parents=True, exist_ok=True)
        save_image(view_dir / "crop_rgb.png", rgb[i])
        save_image(view_dir / "gt_depth_m_vis.png", colorize_depth(gt_depth_m[i], mask[i]))
        save_image(view_dir / "pred_depth_m_vis.png", colorize_depth(pred_depth_m[i], mask[i]))
        save_image(view_dir / "depth_mask.png", (mask[i].astype(np.uint8) * 255))
        _point_arrays_to_ply(view_dir / "gt_point_first_m.ply", gt_points_m[i], rgb[i], mask[i])
        _point_arrays_to_ply(view_dir / "pred_point_first_m.ply", pred_points_m[i], rgb[i], mask[i])
        _point_arrays_to_ply(
            view_dir / "pred_depth_backproj_point_first_m.ply",
            depth_backproj_m[i],
            rgb[i],
            depth_backproj_mask[i],
        )
        _save_point_preview(view_dir / "gt_point_first_preview.png", gt_points_m[i], rgb[i], mask[i], f"{view_id} GT first-frame")
        _save_point_preview(view_dir / "pred_point_first_preview.png", pred_points_m[i], rgb[i], mask[i], f"{view_id} pred first-frame")
        _save_point_preview(
            view_dir / "pred_depth_backproj_point_first_preview.png",
            depth_backproj_m[i],
            rgb[i],
            depth_backproj_mask[i],
            f"{view_id} pred-depth backproj",
        )
        point_err = np.linalg.norm(pred_points_m[i] - gt_points_m[i], axis=-1)
        depth_backproj_point_err = np.linalg.norm(depth_backproj_m[i] - gt_points_m[i], axis=-1)
        _save_error_vis(view_dir / "point_l2_error_m.png", point_err, mask[i], "point L2 err (m)")
        _save_error_vis(
            view_dir / "pred_depth_backproj_point_l2_error_m.png",
            depth_backproj_point_err,
            depth_backproj_mask[i],
            "pred-depth point L2 err (m)",
        )
        metrics = {}
        metrics.update(_masked_metrics(pred_depth_m[i], gt_depth_m[i], mask[i], "depth_m"))
        metrics.update(_masked_metrics(pred_points_m[i : i + 1], gt_points_m[i : i + 1], mask[i : i + 1], "point_m"))
        metrics.update(
            _masked_metrics(
                depth_backproj_m[i : i + 1],
                gt_points_m[i : i + 1],
                depth_backproj_mask[i : i + 1],
                "depth_backproj_point_m",
            )
        )
        metrics["view_id"] = view_id
        metrics["gt_pose_enc"] = target_pose[i].tolist()
        metrics["pred_pose_enc"] = pred_pose[i].tolist()
        save_json(view_dir / "metrics.json", metrics)
        view_summaries.append(metrics)
        all_gt_pts.append(gt_points_m[i][mask[i]])
        all_pred_pts.append(pred_points_m[i][mask[i]])
        all_depth_backproj_pts.append(depth_backproj_m[i][depth_backproj_mask[i]])
        all_cols.append(rgb[i][mask[i]])
        all_depth_backproj_cols.append(rgb[i][depth_backproj_mask[i]])

    if all_gt_pts:
        gt_pts = np.concatenate(all_gt_pts, axis=0)
        pred_pts = np.concatenate(all_pred_pts, axis=0)
        depth_backproj_pts = np.concatenate(all_depth_backproj_pts, axis=0)
        cols = np.concatenate(all_cols, axis=0)
        depth_backproj_cols = np.concatenate(all_depth_backproj_cols, axis=0)
        save_ply(out_dir / "fused_gt_point_first_m.ply", gt_pts, cols, max_points=350000)
        save_ply(out_dir / "fused_pred_point_first_m.ply", pred_pts, cols, max_points=350000)
        save_ply(
            out_dir / "fused_pred_depth_backproj_point_first_m.ply",
            depth_backproj_pts,
            depth_backproj_cols,
            max_points=350000,
        )
        _render_points(gt_pts, cols, "fused GT first-frame").save(out_dir / "fused_gt_point_first_preview.png")
        _render_points(pred_pts, cols, "fused pred first-frame").save(out_dir / "fused_pred_point_first_preview.png")
        _render_points(depth_backproj_pts, depth_backproj_cols, "fused pred-depth backproj").save(
            out_dir / "fused_pred_depth_backproj_point_first_preview.png"
        )

    pred_panels = [
        np.asarray(Image.open(out_dir / "crop_rgb_grid.png").convert("RGB")),
        np.asarray(Image.open(out_dir / "gt_depth_m_grid.png").convert("RGB")),
        np.asarray(Image.open(out_dir / "pred_depth_m_grid.png").convert("RGB")),
        np.asarray(Image.open(out_dir / "depth_abs_error_m_grid.png").convert("RGB")),
        np.asarray(Image.open(out_dir / "fused_gt_point_first_preview.png").convert("RGB")),
        np.asarray(Image.open(out_dir / "fused_pred_point_first_preview.png").convert("RGB")),
        np.asarray(Image.open(out_dir / "fused_pred_depth_backproj_point_first_preview.png").convert("RGB")),
    ]
    make_grid(
        pred_panels,
        ["crop RGB", "GT depth", "pred depth", "depth error", "GT points", "point-head points", "pred-depth backproj"],
        tile=330,
    ).save(out_dir / "review_prediction_grid.png")
    summary = {
        "scale": scale,
        "view_ids": labels,
        "losses": {k: float(v.detach().cpu()) for k, v in losses.items()},
        "view_metrics": view_summaries,
        "mean_depth_mae_m": float(np.mean([m["depth_m_mae"] for m in view_summaries if "depth_m_mae" in m])),
        "mean_point_mae_m": float(np.mean([m["point_m_mae"] for m in view_summaries if "point_m_mae" in m])),
        "mean_depth_backproj_point_mae_m": float(
            np.mean([m["depth_backproj_point_m_mae"] for m in view_summaries if "depth_backproj_point_m_mae" in m])
        ),
    }
    save_json(out_dir / "summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/geometry_retargeting_virtualcrop.yaml")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output-dir", default="outputs/geometry_retargeting/checkpoint_eval_samples")
    parser.add_argument("--seed", type=int, default=20260430)
    parser.add_argument("--max-scan", type=int, default=2000)
    parser.add_argument("--snapshot-checkpoint", action="store_true")
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = Path(cfg["project"]["official_vggt_path"]) / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    checkpoint = Path(args.checkpoint)
    if args.snapshot_checkpoint:
        snap = output_root / f"checkpoint_snapshot_{checkpoint.name}"
        shutil.copy2(checkpoint, snap)
        checkpoint = snap

    ckpt = torch.load(checkpoint, map_location="cpu")
    ckpt_step = int(ckpt.get("step", -1)) if isinstance(ckpt, dict) else -1
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg, device, rank=0)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"], strict=False)
    elif isinstance(ckpt, dict) and "lora" in ckpt:
        load_lora_state_dict(model, ckpt["lora"], strict=False)
    else:
        raise RuntimeError(f"Unsupported checkpoint keys: {type(ckpt)}")
    model.eval()

    manifest = {
        "output_root": str(output_root),
        "checkpoint": str(checkpoint),
        "checkpoint_step": ckpt_step,
        "device": str(device),
        "datasets": {},
    }
    for dataset_name in ("dexycb", "ho3d", "hggt_synthetic"):
        spec, sample = _pick_sample(dataset_name, cfg, seed=args.seed, max_scan=args.max_scan)
        safe_scene = str(sample["scene_id"]).replace("/", "_").replace(" ", "_")
        dataset_dir = output_root / f"{dataset_name}_{safe_scene}_{sample['frame_id']}"
        dataset_summary = {
            "scene_id": sample["scene_id"],
            "frame_id": sample["frame_id"],
            "available_views": len(sample["views"]),
            "available_view_ids": sample["view_ids"],
            "sample_spec": spec.cfg,
            "subsets": {},
        }
        for count in VIEW_COUNTS[dataset_name]:
            item = sample_to_training_tensors(sample, cfg, train=False, rng=random.Random(args.seed), max_views=count)
            batch = handcrop_collate([item])
            batch_dev = _to_device(batch, device)
            with torch.no_grad(), torch.cuda.amp.autocast(enabled=device.type == "cuda", dtype=torch.float16):
                preds = model(batch_dev["images"])
                losses = compute_handcrop_loss(preds, batch_dev, cfg)
            subset_dir = dataset_dir / f"views_{count}"
            # Write from CPU tensors; keep item unbatched for easier arrays.
            item_cpu = {k: v for k, v in item.items()}
            preds_cpu = {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in preds.items()}
            losses_cpu = {k: v.detach().cpu() for k, v in losses.items()}
            summary = _write_subset_outputs(subset_dir, item_cpu, preds_cpu, losses_cpu)
            dataset_summary["subsets"][str(count)] = {
                "output_dir": str(subset_dir),
                "used_views": int(item["images"].shape[0]),
                "view_ids": item["view_ids"],
                "summary": summary,
            }
            torch.cuda.empty_cache()
        manifest["datasets"][dataset_name] = dataset_summary

    save_json(output_root / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
