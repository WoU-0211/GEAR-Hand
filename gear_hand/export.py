"""Export one complete inference checkpoint, excluding licensed MANO assets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from gear_hand.checkpoint import (
    _validate_release_component,
    extract_model_state,
)


def export_checkpoint(checkpoint: Path, output: Path) -> dict:
    """Export full VGGT + LoRA + Coarse + Refiner in one Safetensors file.

    The MANO convention is inferred from the *saved buffer*, not just the old
    config: historical warm starts could restore a nonzero hands-mean buffer.
    MANO model data itself is never exported.
    """
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    state = extract_model_state(raw)
    mean = state.get("mano.layer.th_hands_mean")
    if mean is None:
        raise ValueError("Cannot establish the saved MANO convention without th_hands_mean")
    components = {"lora": {}, "coarse": {}, "refiner": {}}
    for key, value in state.items():
        if key.startswith("mano."):
            continue
        if key.startswith("vggt."):
            if key.endswith((".lora_A", ".lora_B")):
                components["lora"][key] = value
        else:
            components["refiner" if key.startswith("refiner.") else "coarse"][key] = value
    for component, values in components.items():
        _validate_release_component(component, values)
    output.mkdir(parents=True)
    manifest = {
        "release_format": "single_complete_model",
        "mano_flat_hand_mean": bool(torch.count_nonzero(mean) == 0),
    }
    values = {k: v for k, v in state.items() if not k.startswith("mano.")}
    path = output / "model.safetensors"
    save_file({k: v.detach().cpu().contiguous() for k, v in values.items()}, str(path))
    restored = load_file(str(path))
    if set(restored) != set(values) or not all(torch.equal(restored[k], v) for k, v in values.items()):
        raise RuntimeError("Full model tensor round-trip mismatch")
    (output / "weights_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trusted full final Coarse-to-Fine checkpoint")
    parser.add_argument("--output", type=Path, required=True, help="New release directory; never overwritten")
    args = parser.parse_args()
    print(json.dumps(export_checkpoint(args.checkpoint, args.output), indent=2))


if __name__ == "__main__":
    main()
