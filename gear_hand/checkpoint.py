from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch


_LEGACY_KEY_RENAMES = (
    ("refiner.vertex_token_head.", "refiner.residual_head."),
)

RELEASE_WEIGHT_FILES = {
    "lora": "final_lora.safetensors",
    "coarse": "coarse_decoder.safetensors",
    "refiner": "refiner.safetensors",
}


def extract_model_state(checkpoint: Any) -> dict[str, torch.Tensor]:
    """Extract and normalize a model state dictionary from common checkpoints."""
    if not isinstance(checkpoint, Mapping):
        raise TypeError(f"Unsupported checkpoint object type: {type(checkpoint)!r}")
    for key in ("model", "model_state", "state_dict"):
        value = checkpoint.get(key)
        if isinstance(value, Mapping):
            return migrate_legacy_state_dict(value)
    return migrate_legacy_state_dict(checkpoint)


def migrate_legacy_state_dict(state: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Map pre-release names onto the public GEAR-Hand module names.

    The migration changes names only; tensor values and model semantics remain
    untouched. It lets the released code evaluate checkpoints trained before
    ``OrderedVertexResidualHead`` received its final public name.
    """
    migrated: dict[str, torch.Tensor] = {}
    for raw_key, value in state.items():
        if not isinstance(value, torch.Tensor):
            continue
        key = raw_key[7:] if raw_key.startswith("module.") else raw_key
        for old, new in _LEGACY_KEY_RENAMES:
            key = key.replace(old, new)
        migrated[key] = value
    return migrated


def _load_safetensors(path: Path) -> dict[str, torch.Tensor]:
    try:
        from safetensors.torch import load_file
    except ImportError as exc:
        raise ImportError(
            "Loading the public GEAR-Hand weights requires safetensors. "
            "Install it with `pip install safetensors`."
        ) from exc
    return migrate_legacy_state_dict(load_file(str(path), device="cpu"))


def _resolve_release_weights_dir(path: Path) -> Path:
    candidates = (path / "weights", path)
    for candidate in candidates:
        if all((candidate / filename).is_file() for filename in RELEASE_WEIGHT_FILES.values()):
            return candidate
    expected = ", ".join(RELEASE_WEIGHT_FILES.values())
    raise FileNotFoundError(
        f"{path} is not a GEAR-Hand release directory. Expected {expected} "
        "either directly in that directory or in its weights/ subdirectory."
    )


def _validate_release_component(component: str, state: Mapping[str, torch.Tensor]) -> None:
    if not state:
        raise RuntimeError(f"The release component {component!r} contains no tensors")

    if component == "lora":
        invalid = [
            key
            for key in state
            if not key.startswith("vggt.aggregator.")
            or not key.endswith((".lora_A", ".lora_B"))
        ]
    elif component == "coarse":
        invalid = [key for key in state if key.startswith(("vggt.", "mano.", "refiner."))]
    elif component == "refiner":
        invalid = [key for key in state if not key.startswith("refiner.")]
    else:
        raise ValueError(f"Unknown release component: {component}")

    if invalid:
        preview = ", ".join(invalid[:5])
        raise RuntimeError(
            f"Unexpected tensor names in {RELEASE_WEIGHT_FILES[component]}: {preview}"
        )


def load_release_state_dict(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load and merge the three public inference-only weight components.

    ``path`` may point to the downloaded Hugging Face repository root or to its
    ``weights`` directory. Official VGGT parameters and MANO assets are not part
    of this state and are loaded by :class:`GEARHandModel` before this function
    is used.
    """
    release_path = Path(path).expanduser()
    weights_dir = _resolve_release_weights_dir(release_path)
    merged: dict[str, torch.Tensor] = {}
    component_counts: dict[str, int] = {}

    for component, filename in RELEASE_WEIGHT_FILES.items():
        component_state = _load_safetensors(weights_dir / filename)
        _validate_release_component(component, component_state)
        duplicates = sorted(set(merged).intersection(component_state))
        if duplicates:
            raise RuntimeError(
                f"Duplicate tensor names across release components: {', '.join(duplicates[:5])}"
            )
        merged.update(component_state)
        component_counts[component] = len(component_state)

    return merged, {
        "format": "gear_hand_release_safetensors",
        "step": -1,
        "weights_dir": str(weights_dir.resolve()),
        "component_tensor_counts": component_counts,
    }


def load_checkpoint_state(path: str | Path) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Load either public Safetensors weights or a trusted training checkpoint."""
    checkpoint_path = Path(path).expanduser()
    if checkpoint_path.is_dir():
        return load_release_state_dict(checkpoint_path)
    if checkpoint_path.suffix.lower() == ".safetensors":
        raise ValueError(
            "A single Safetensors file is not a complete GEAR-Hand model. "
            "Pass the release root or weights/ directory so final_lora, "
            "coarse_decoder, and refiner load together."
        )
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

    # PyTorch checkpoints use pickle and must only be loaded from trusted
    # sources. Public distribution uses the non-executable Safetensors format.
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    return extract_model_state(checkpoint), {
        "format": "pytorch_training_checkpoint",
        "step": int(checkpoint.get("step", -1)) if isinstance(checkpoint, Mapping) else -1,
    }


def validate_inference_state_for_model(
    model: torch.nn.Module,
    state: Mapping[str, torch.Tensor],
) -> None:
    """Fail early when learned inference tensors are missing or incompatible.

    Official VGGT base tensors and MANO assets may be absent because the model
    constructor loads them from their separately licensed sources. LoRA,
    Coarse, and enabled Refiner tensors must all be present.
    """
    model_state = model.state_dict()
    unexpected = sorted(set(state).difference(model_state))
    shape_mismatches = sorted(
        key
        for key, value in state.items()
        if key in model_state and tuple(value.shape) != tuple(model_state[key].shape)
    )

    def required_release_key(key: str) -> bool:
        if key.startswith("vggt."):
            return key.endswith((".lora_A", ".lora_B"))
        return not key.startswith("mano.")

    required = {key for key in model_state if required_release_key(key)}
    missing = sorted(required.difference(state))
    if not (unexpected or shape_mismatches or missing):
        return

    details = []
    if missing:
        details.append(f"missing={missing[:5]}")
    if unexpected:
        details.append(f"unexpected={unexpected[:5]}")
    if shape_mismatches:
        details.append(f"shape_mismatches={shape_mismatches[:5]}")
    raise RuntimeError(
        "The checkpoint is incomplete or incompatible with the configured GEAR-Hand model: "
        + "; ".join(details)
    )
