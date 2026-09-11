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
