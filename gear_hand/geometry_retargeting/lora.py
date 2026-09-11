from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """LoRA adapter around a frozen Linear layer."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        if not isinstance(base, nn.Linear):
            raise TypeError(f"LoRALinear expects nn.Linear, got {type(base)!r}")
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        self.base = base
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.dropout = nn.Dropout(float(dropout)) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.rank, base.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        lora = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B)
        return base_out + lora * self.scaling


@dataclass(frozen=True)
class LoRAInjectionReport:
    module_names: tuple[str, ...]
    trainable_params: int
    total_params: int


def _set_child_module(parent: nn.Module, child_name: str, module: nn.Module) -> None:
    if not hasattr(parent, child_name):
        raise AttributeError(f"{parent.__class__.__name__} has no child {child_name!r}")
    setattr(parent, child_name, module)


def inject_aggregator_attention_lora(
    model: nn.Module,
    rank: int = 64,
    alpha: float = 128.0,
    dropout: float = 0.0,
    target_modules: Iterable[str] = ("qkv", "proj"),
) -> LoRAInjectionReport:
    """Inject LoRA only into official VGGT aggregator alternating-attention qkv/proj layers."""

    if not hasattr(model, "aggregator"):
        raise AttributeError("Expected a VGGT model with an aggregator attribute")
    target_modules = tuple(target_modules)
    injected: list[str] = []
    aggregator = model.aggregator
    for block_group_name in ("frame_blocks", "global_blocks"):
        blocks = getattr(aggregator, block_group_name, None)
        if blocks is None:
            raise AttributeError(f"VGGT aggregator missing {block_group_name}")
        for block_idx, block in enumerate(blocks):
            attn = getattr(block, "attn", None)
            if attn is None:
                raise AttributeError(f"{block_group_name}.{block_idx} has no attn module")
            for child_name in target_modules:
                child = getattr(attn, child_name, None)
                if child is None:
                    raise AttributeError(f"{block_group_name}.{block_idx}.attn has no {child_name}")
                if isinstance(child, LoRALinear):
                    continue
                if not isinstance(child, nn.Linear):
                    raise TypeError(
                        f"{block_group_name}.{block_idx}.attn.{child_name} must be nn.Linear, got {type(child)!r}"
                    )
                _set_child_module(attn, child_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
                injected.append(f"aggregator.{block_group_name}.{block_idx}.attn.{child_name}")
    if not injected:
        raise RuntimeError("No LoRA modules were injected")
    freeze_non_lora_parameters(model)
    trainable, total = count_parameters(model)
    return LoRAInjectionReport(tuple(injected), trainable_params=trainable, total_params=total)


def freeze_non_lora_parameters(model: nn.Module) -> None:
    for name, param in model.named_parameters():
        param.requires_grad_(("lora_A" in name) or ("lora_B" in name))


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: param.detach().cpu()
        for name, param in model.state_dict().items()
        if ".lora_A" in name or ".lora_B" in name
    }


def load_lora_state_dict(model: nn.Module, state_dict: dict[str, torch.Tensor], strict: bool = True) -> None:
    current = model.state_dict()
    expected = {k for k in current if k.endswith((".lora_A", ".lora_B"))}
    matched = {}
    for name, value in state_dict.items():
        name = name.removeprefix("module.").removeprefix("vggt.")
        if not name.endswith((".lora_A", ".lora_B")):
            continue
        if name not in expected or not isinstance(value, torch.Tensor):
            raise KeyError(f"Unexpected LoRA tensor: {name}")
        if value.shape != current[name].shape:
            raise ValueError(f"LoRA shape mismatch for {name}: {value.shape} vs {current[name].shape}")
        matched[name] = value
    if not matched or (strict and expected.difference(matched)):
        raise KeyError(f"Incomplete LoRA checkpoint; missing: {sorted(expected.difference(matched))[:8]}")
    with torch.no_grad():
        for name, value in matched.items():
            current[name].copy_(value)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return int(trainable), int(total)


def assert_lora_only_trainable(model: nn.Module) -> None:
    bad = [name for name, param in model.named_parameters() if param.requires_grad and "lora_" not in name]
    if bad:
        raise AssertionError(f"Non-LoRA parameters are trainable: {bad[:20]}")
    good = [name for name, param in model.named_parameters() if param.requires_grad and "lora_" in name]
    if not good:
        raise AssertionError("No LoRA parameters are trainable")
