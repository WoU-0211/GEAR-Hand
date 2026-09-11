"""YAML loading with explicit, file-relative recipe inheritance."""
from copy import deepcopy
from pathlib import Path

import yaml


def _merge(base: dict, override: dict) -> dict:
    result = deepcopy(base)
    for key, value in override.items():
        result[key] = _merge(result[key], value) if isinstance(value, dict) and isinstance(result.get(key), dict) else deepcopy(value)
    return result


def load_config(path: str | Path, _seen: tuple[Path, ...] = ()) -> dict:
    path = Path(path).expanduser().resolve()
    if path in _seen:
        raise ValueError(f"Cyclic config inheritance: {path.name}")
    config = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    parent = config.pop("extends", None)
    if parent is not None:
        config = _merge(load_config(path.parent / parent, (*_seen, path)), config)
    return config


def validate_stage_initialization(config: dict, *, resume=None, warm_start=None) -> None:
    """Reject accidental old-decoder warm starts or random frozen backbones."""
    if resume and warm_start:
        raise ValueError("--resume and --warm-start are mutually exclusive")
    mode = config.get("checkpoint", {}).get("initialization")
    if mode not in (None, "retargeted_lora", "previous_stage"):
        raise ValueError(f"Unsupported checkpoint.initialization: {mode!r}")
    if mode == "retargeted_lora" and warm_start:
        raise ValueError("Stage A starts new Coarse modules; do not supply --warm-start")
    if resume:
        return
    if mode == "previous_stage" and not warm_start:
        raise ValueError("This stage requires --warm-start from the complete previous-stage model")
    if mode == "retargeted_lora":
        model = config.get("model", {})
        if model.get("train_lora", False):
            raise ValueError("Stage A must freeze the geometry-retargeted LoRA")
        for key in ("official_checkpoint_path", "lora_checkpoint"):
            value = model.get(key)
            if not value or not Path(value).expanduser().is_file():
                raise FileNotFoundError(f"Stage A requires model.{key}: {value!r}")
