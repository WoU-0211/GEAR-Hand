from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from .data import build_adapters, build_sample_index, load_yaml_config, sample_to_training_tensors
from .generate_examples import _write_sample


VIEW_COUNTS = (1, 2, 5, 8)


def _subset_sample(sample: dict[str, Any], requested_views: int) -> dict[str, Any]:
    used = min(int(requested_views), len(sample["views"]))
    subset = dict(sample)
    subset["views"] = list(sample["views"][:used])
    subset["view_ids"] = [v.view_id for v in subset["views"]]
    metadata = dict(sample.get("metadata", {}))
    metadata.update(
        {
            "requested_views": int(requested_views),
            "used_views": int(used),
            "available_views": int(len(sample["views"])),
            "view_subset_policy": "first_N_views_from_preprocessed_adapter_order",
        }
    )
    if used < int(requested_views):
        metadata["unavailable_reason"] = (
            f"requested {requested_views} views, but this dataset sample only has {len(sample['views'])} available views"
        )
    subset["metadata"] = metadata
    return subset


def _sample_training_targets(sample: dict[str, Any], cfg: dict[str, Any], out_dir: Path, seed: int = 0) -> dict[str, Any]:
    item = sample_to_training_tensors(sample, cfg, train=False, rng=random.Random(seed), max_views=len(sample["views"]))
    target_meta = {
        "images_shape": list(item["images"].shape),
        "depth_shape": list(item["depth"].shape),
        "point_map_first_shape": list(item["point_map_first"].shape),
        "depth_is_scaled_by_sample_mean_norm": True,
        "point_map_is_scaled_by_sample_mean_norm": True,
        "scale_mean_norm_first_frame": float(item["scale"].item()),
        "view_ids": item["view_ids"],
        "loss_masks": item["loss_masks"],
    }
    out_path = out_dir / "training_targets_metadata.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(target_meta, f, indent=2, sort_keys=True)
    return target_meta


def _load_first_valid_sample(
    dataset_name: str,
    specs: list[Any],
    adapter: Any,
    min_available_views: int,
    max_scan: int,
) -> tuple[Any, dict[str, Any]]:
    last_error: str | None = None
    for spec in specs[:max_scan]:
        try:
            sample = adapter.load_example(spec.cfg)
        except Exception as exc:
            last_error = repr(exc)
            continue
        if len(sample.get("views", [])) >= min_available_views and sample.get("has_depth") and sample.get("has_point"):
            return spec, sample
    raise RuntimeError(
        f"Could not find valid {dataset_name} sample with at least {min_available_views} views "
        f"in first {min(max_scan, len(specs))} indexed specs. Last error: {last_error}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate GT depth/point-cloud subsets for VGGT hand-crop preprocessing.")
    parser.add_argument("--config", default="configs/geometry_retargeting_virtualcrop.yaml")
    parser.add_argument("--output-dir", default="outputs/geometry_retargeting/gt_view_samples")
    parser.add_argument("--index-mode", default="filesystem", choices=["filesystem"])
    parser.add_argument("--max-scan", type=int, default=200)
    args = parser.parse_args()

    cfg = load_yaml_config(args.config)
    output_root = Path(args.output_dir)
    if not output_root.is_absolute():
        output_root = Path(cfg["project"]["official_vggt_path"]) / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    adapters = build_adapters(cfg)
    index = build_sample_index(cfg, index_mode=args.index_mode)
    min_views = {
        "dexycb": min(8, int(cfg["datasets"].get("max_views", {}).get("dexycb", 8))),
        "ho3d": min(5, int(cfg["datasets"].get("max_views", {}).get("ho3d", 5))),
        "hggt_synthetic": min(8, int(cfg["datasets"].get("max_views", {}).get("hggt_synthetic", 8))),
    }

    summary: dict[str, Any] = {
        "output_root": str(output_root),
        "config": str(Path(args.config).resolve()),
        "index_mode": args.index_mode,
        "view_counts_requested": list(VIEW_COUNTS),
        "datasets": {},
    }
    for dataset_name in ("dexycb", "ho3d", "hggt_synthetic"):
        spec, sample = _load_first_valid_sample(
            dataset_name,
            index[dataset_name],
            adapters[dataset_name],
            min_available_views=min_views[dataset_name],
            max_scan=int(args.max_scan),
        )
        safe_scene = str(sample["scene_id"]).replace("/", "_").replace(" ", "_")
        dataset_dir = output_root / f"{dataset_name}_{safe_scene}_{sample['frame_id']}"
        dataset_summary: dict[str, Any] = {
            "scene_id": sample["scene_id"],
            "frame_id": sample["frame_id"],
            "available_view_ids": sample["view_ids"],
            "available_views": len(sample["views"]),
            "sample_spec": spec.cfg,
            "subsets": {},
        }
        for count in VIEW_COUNTS:
            subset = _subset_sample(sample, count)
            subset_dir = dataset_dir / f"views_{count}"
            meta = _write_sample(subset, subset_dir)
            target_meta = _sample_training_targets(subset, cfg, subset_dir)
            dataset_summary["subsets"][str(count)] = {
                "output_dir": str(subset_dir),
                "requested_views": count,
                "used_views": len(subset["views"]),
                "view_ids": subset["view_ids"],
                "metadata": meta,
                "training_targets": target_meta,
            }
            print(f"Wrote {dataset_name} {count}-view GT sample: {subset_dir}")
        summary["datasets"][dataset_name] = dataset_summary

    with (output_root / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
    print(f"Wrote summary: {output_root / 'summary.json'}")


if __name__ == "__main__":
    main()
