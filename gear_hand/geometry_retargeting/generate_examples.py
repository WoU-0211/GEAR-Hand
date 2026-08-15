from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .data import build_adapters, build_sample_index, load_yaml_config
from .geometry import (
    colorize_depth,
    draw_bbox,
    make_grid,
    save_image,
    save_json,
    save_matrix_txt,
    save_ply,
)


def _write_sample(sample: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    views = sample.get("views", [])
    raw_grid = []
    bbox_grid = []
    raw_depth_bbox_grid = []
    crop_grid = []
    depth_grid = []
    mask_grid = []
    point_mask_grid = []
    labels = []
    all_points = []
    all_master_points = []
    all_official_master_points = []
    all_colors = []
    all_official_colors = []
    view_meta = []
    pc_dir = out_dir / "pointclouds"
    pc_dir.mkdir(parents=True, exist_ok=True)

    for i, view in enumerate(views):
        labels.append(view.view_id)
        view_dir = out_dir / "views" / view.view_id
        view_dir.mkdir(parents=True, exist_ok=True)
        save_image(view_dir / "raw_rgb.png", view.rgb)
        save_image(view_dir / "raw_rgb_bbox.png", draw_bbox(view.rgb, view.bbox_xyxy))
        save_image(view_dir / "crop_rgb.png", view.crop_rgb)
        if view.crop_depth is not None:
            depth_m = np.where(view.crop_mask, view.crop_depth, 0.0).astype(np.float32)
            np.save(view_dir / "crop_depth_m.npy", depth_m)
            depth_mm = np.clip(depth_m * 1000.0, 0.0, 65535.0).astype(np.uint16)
            Image.fromarray(depth_mm).save(view_dir / "crop_depth_mm_uint16.png")
            save_image(view_dir / "crop_depth_vis.png", colorize_depth(view.crop_depth, view.crop_mask))
            save_image(view_dir / "crop_valid_mask.png", (view.crop_mask.astype(np.uint8) * 255))
            save_image(view_dir / "crop_point_mask.png", (view.point_mask.astype(np.uint8) * 255))
        save_matrix_txt(view_dir / "original_K.txt", view.original_k)
        save_matrix_txt(view_dir / "crop_K.txt", view.crop_k)
        save_matrix_txt(view_dir / "affine_A.txt", view.affine_a)
        save_matrix_txt(view_dir / "extrinsic_w2c.txt", view.extrinsic_w2c)
        save_matrix_txt(view_dir / "T_cam_to_master.txt", view.t_cam_to_master)
        save_matrix_txt(view_dir / "relative_extrinsic_to_first.txt", view.relative_extrinsic_to_first)
        save_ply(view_dir / "pointcloud_first_frame.ply", view.points_first, view.colors)
        save_ply(view_dir / "pointcloud_master_vggt518.ply", view.points_master, view.colors)
        official_master = view.official_points_master if view.official_points_master is not None else view.points_master
        official_colors = view.official_colors if view.official_colors is not None else view.colors
        save_ply(view_dir / "pointcloud_master_official_poem256.ply", official_master, official_colors, max_points=None)
        save_ply(pc_dir / f"{view.view_id}_crop_K_fixed_master.ply", official_master, official_colors, max_points=None)

        raw_grid.append(view.rgb)
        bbox_grid.append(draw_bbox(view.rgb, view.bbox_xyxy))
        crop_grid.append(view.crop_rgb)
        if view.crop_depth is not None:
            raw_depth_bbox_grid.append(draw_bbox(colorize_depth(view.depth, np.isfinite(view.depth) & (view.depth > 0)), view.bbox_xyxy))
            depth_grid.append(colorize_depth(view.crop_depth, view.crop_mask))
            mask_grid.append((view.crop_mask.astype(np.uint8) * 255))
            point_mask_grid.append((view.point_mask.astype(np.uint8) * 255))
        if view.points_first.size:
            all_points.append(view.points_first)
            all_master_points.append(view.points_master)
            all_colors.append(view.colors)
        if official_master.size:
            all_official_master_points.append(official_master)
            all_official_colors.append(official_colors)
        meta = dict(view.metadata)
        meta.update(
            {
                "bbox_xyxy": view.bbox_xyxy,
                "crop_params": view.crop_params,
                "original_K": view.original_k.tolist(),
                "crop_K": view.crop_k.tolist(),
                "affine_A": view.affine_a.tolist(),
                "extrinsic_w2c": view.extrinsic_w2c.tolist(),
                "T_cam_to_master": view.t_cam_to_master.tolist(),
                "relative_extrinsic_to_first": view.relative_extrinsic_to_first.tolist(),
            }
        )
        save_json(view_dir / "metadata.json", meta)
        view_meta.append(meta)

    if raw_grid:
        make_grid(raw_grid, labels).save(out_dir / "all_views_raw_rgb.png")
        make_grid(bbox_grid, labels).save(out_dir / "all_views_raw_rgb_bbox.png")
        make_grid(crop_grid, labels).save(out_dir / "all_views_crop_rgb.png")
        if raw_depth_bbox_grid:
            make_grid(raw_depth_bbox_grid, labels).save(out_dir / "all_views_raw_depth_bbox.png")
    if depth_grid:
        make_grid(depth_grid, labels).save(out_dir / "all_views_crop_depth_vis.png")
        make_grid(mask_grid, labels).save(out_dir / "all_views_crop_valid_mask.png")
        make_grid(point_mask_grid, labels).save(out_dir / "all_views_crop_point_mask.png")
    if all_points:
        save_ply(out_dir / "fused_first_frame_pointcloud.ply", np.concatenate(all_points, axis=0), np.concatenate(all_colors, axis=0), max_points=300000)
        save_ply(out_dir / "fused_master_pointcloud_vggt518.ply", np.concatenate(all_master_points, axis=0), np.concatenate(all_colors, axis=0), max_points=300000)
    if all_official_master_points:
        save_ply(out_dir / "fused_master_pointcloud.ply", np.concatenate(all_official_master_points, axis=0), np.concatenate(all_official_colors, axis=0), max_points=None)
        save_ply(pc_dir / "fused_crop_K_fixed_master.ply", np.concatenate(all_official_master_points, axis=0), np.concatenate(all_official_colors, axis=0), max_points=None)

    norms = []
    for pts in all_points:
        if pts.size:
            norms.append(np.linalg.norm(pts, axis=1))
    scale = float(np.mean(np.concatenate(norms))) if norms else 1.0
    top_meta = {
        "dataset_name": sample["dataset_name"],
        "scene_id": sample["scene_id"],
        "frame_id": sample["frame_id"],
        "view_ids": sample["view_ids"],
        "has_camera": sample["has_camera"],
        "has_depth": sample["has_depth"],
        "has_point": sample["has_point"],
        "loss_masks": sample["loss_masks"],
        "scale_mean_norm_first_frame": scale,
        "views": view_meta,
    }
    if "metadata" in sample:
        top_meta["adapter_metadata"] = sample["metadata"]
    save_json(out_dir / "metadata.json", top_meta)
    return top_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate centered virtual-crop preprocessing examples.")
    parser.add_argument("--config", default="configs/geometry_retargeting_virtualcrop.yaml")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-scan", type=int, default=200)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    output_root = Path(args.output_dir or cfg.get("examples", {}).get("output_dir", "outputs/geometry_retargeting/examples"))
    if not output_root.is_absolute():
        output_root = Path(cfg["project"]["official_vggt_path"]) / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    adapters = build_adapters(cfg)
    index = build_sample_index(cfg, index_mode="filesystem")
    summary = {
        "output_root": str(output_root),
        "crop_mode": cfg.get("preprocess", {}).get("crop_mode"),
        "samples": [],
    }
    for dataset_name, specs in index.items():
        if not specs:
            continue
        sample = None
        last_error = None
        for spec in specs[: int(args.max_scan)]:
            try:
                sample = adapters[dataset_name].load_example(spec.cfg)
                break
            except Exception as exc:
                last_error = repr(exc)
        if sample is None:
            raise RuntimeError(
                f"Could not load a {dataset_name} preprocessing example from the first "
                f"{min(len(specs), int(args.max_scan))} indexed samples. Last error: {last_error}"
            )
        safe_scene = str(sample["scene_id"]).replace("/", "_").replace(" ", "_")
        out_dir = output_root / f"{sample['dataset_name']}_{safe_scene}_{sample['frame_id']}"
        meta = _write_sample(sample, out_dir)
        summary["samples"].append({"dataset_name": sample["dataset_name"], "output_dir": str(out_dir), "metadata": meta})
        print(f"Wrote {sample['dataset_name']} example: {out_dir}")
    with (output_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"Wrote summary: {output_root / 'summary.json'}")


if __name__ == "__main__":
    main()
