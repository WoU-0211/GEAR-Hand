from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from vggt.heads.dpt_head import (
    _make_fusion_block,
    _make_scratch,
    create_uv_grid,
    custom_interpolate,
    position_grid_to_embed,
)


def _view_patch_valid_mask(
    batch_size: int,
    num_views: int,
    num_patches: int,
    view_mask: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    if view_mask is None:
        return None
    return view_mask.bool().to(device)[:, :, None].expand(batch_size, num_views, num_patches)


class DPTFeatureMemory(nn.Module):
    """VGGT DPT-style top-down fusion for the Coarse decoder memory.

    The module adapts VGGT's official DPTHead feature-fusion recipe to the
    Coarse decoder memory contract. It accepts the four VGGT patch-token
    layers [4, 11, 17, 23] and returns [B, V * 1369, decoder_dim], matching
    the decoder memory contract so downstream task-token blocks are unchanged.
    """

    def __init__(
        self,
        vggt_dim: int,
        decoder_dim: int,
        num_layers: int,
        patch_grid_size: int = 37,
        internal_features: int = 256,
        out_channels: list[int] | tuple[int, ...] | None = None,
        pos_embed: bool = True,
        use_detail_residual: bool = True,
        detail_gamma_init: float = 0.05,
        layer_indices: list[int] | tuple[int, ...] | None = None,
        detail_layers: list[int] | tuple[int, ...] | None = None,
        final_upsample: bool = False,
    ):
        super().__init__()
        if num_layers != 4:
            raise ValueError("DPTFeatureMemory expects exactly four VGGT layers, e.g. [4, 11, 17, 23]")
        self.num_layers = int(num_layers)
        self.patch_grid_size = int(patch_grid_size)
        self.internal_features = int(internal_features)
        self.decoder_dim = int(decoder_dim)
        self.pos_embed = bool(pos_embed)
        self.use_detail_residual = bool(use_detail_residual)
        self.final_upsample = bool(final_upsample)
        self.layer_indices = list(layer_indices or range(num_layers))
        if len(self.layer_indices) != num_layers:
            raise ValueError("layer_indices length must match num_layers")
        out_channels = list(out_channels or [256, 512, 1024, 1024])
        if len(out_channels) != num_layers:
            raise ValueError("out_channels length must match num_layers")
        self.out_channels = [int(x) for x in out_channels]

        self.norm = nn.LayerNorm(vggt_dim)
        self.projects = nn.ModuleList(
            [nn.Conv2d(vggt_dim, oc, kernel_size=1, stride=1, padding=0) for oc in self.out_channels]
        )
        self.resize_layers = nn.ModuleList(
            [
                nn.ConvTranspose2d(self.out_channels[0], self.out_channels[0], kernel_size=4, stride=4, padding=0),
                nn.ConvTranspose2d(self.out_channels[1], self.out_channels[1], kernel_size=2, stride=2, padding=0),
                nn.Identity(),
                nn.Conv2d(self.out_channels[3], self.out_channels[3], kernel_size=3, stride=2, padding=1),
            ]
        )
        self.scratch = _make_scratch(self.out_channels, self.internal_features, expand=False)
        self.scratch.refinenet1 = _make_fusion_block(self.internal_features)
        self.scratch.refinenet2 = _make_fusion_block(self.internal_features)
        self.scratch.refinenet3 = _make_fusion_block(self.internal_features)
        self.scratch.refinenet4 = _make_fusion_block(self.internal_features, has_residual=False)
        self.scratch.output_conv1 = nn.Conv2d(self.internal_features, self.internal_features, kernel_size=3, stride=1, padding=1)
        self.output_proj = nn.Conv2d(self.internal_features, self.decoder_dim, kernel_size=1, stride=1, padding=0)

        detail_layers = list(detail_layers or [self.layer_indices[0], self.layer_indices[1]])
        detail_positions = []
        for layer in detail_layers:
            if layer in self.layer_indices:
                detail_positions.append(self.layer_indices.index(layer))
            elif isinstance(layer, int) and 0 <= layer < num_layers:
                detail_positions.append(int(layer))
        self.detail_positions = sorted(set(detail_positions))
        self.detail_projections = nn.ModuleDict(
            {str(pos): nn.Linear(vggt_dim, self.decoder_dim) for pos in self.detail_positions}
        )
        self.detail_gamma = nn.Parameter(torch.tensor(float(detail_gamma_init), dtype=torch.float32))
        self.last_logs: dict[str, torch.Tensor] = {}

    def _apply_pos_embed(self, x: torch.Tensor, ratio: float = 0.1) -> torch.Tensor:
        patch_h, patch_w = x.shape[-2], x.shape[-1]
        pos_embed = create_uv_grid(patch_w, patch_h, aspect_ratio=1.0, dtype=x.dtype, device=x.device)
        pos_embed = position_grid_to_embed(pos_embed, x.shape[1]) * ratio
        pos_embed = pos_embed.permute(2, 0, 1)[None].expand(x.shape[0], -1, -1, -1)
        return x + pos_embed

    def _tokens_to_map(self, patch: torch.Tensor) -> torch.Tensor:
        b, v, p, c = patch.shape
        expected = self.patch_grid_size * self.patch_grid_size
        if p != expected:
            raise ValueError(f"DPTFeatureMemory expected {expected} patch tokens, got {p}")
        x = patch.reshape(b * v, p, c)
        x = self.norm(x)
        return x.permute(0, 2, 1).reshape(b * v, c, self.patch_grid_size, self.patch_grid_size)

    def _scratch_forward(self, features: list[torch.Tensor]) -> torch.Tensor:
        layer_1, layer_2, layer_3, layer_4 = features
        layer_1_rn = self.scratch.layer1_rn(layer_1)
        layer_2_rn = self.scratch.layer2_rn(layer_2)
        layer_3_rn = self.scratch.layer3_rn(layer_3)
        layer_4_rn = self.scratch.layer4_rn(layer_4)

        out = self.scratch.refinenet4(layer_4_rn, size=layer_3_rn.shape[2:])
        out = self.scratch.refinenet3(out, layer_3_rn, size=layer_2_rn.shape[2:])
        out = self.scratch.refinenet2(out, layer_2_rn, size=layer_1_rn.shape[2:])
        if self.final_upsample:
            out = self.scratch.refinenet1(out, layer_1_rn)
        else:
            # The official DPT block is preserved, but the last 2x dense-map
            # upsample is disabled for Coarse memory efficiency.
            out = self.scratch.refinenet1(out, layer_1_rn, size=layer_1_rn.shape[2:])
        return self.scratch.output_conv1(out)

    def forward(self, patch_layers: list[torch.Tensor], view_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor | None]:
        if len(patch_layers) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} patch layers, got {len(patch_layers)}")
        b, v, p = patch_layers[0].shape[:3]
        features = []
        input_norms = []
        for patch, project, resize in zip(patch_layers, self.projects, self.resize_layers):
            x = self._tokens_to_map(patch)
            input_norms.append(x.detach().float().norm(dim=1).mean())
            x = project(x)
            if self.pos_embed:
                x = self._apply_pos_embed(x)
            features.append(resize(x))

        fused = self._scratch_forward(features)
        fused = custom_interpolate(
            fused,
            size=(self.patch_grid_size, self.patch_grid_size),
            mode="bilinear",
            align_corners=True,
        )
        memory_map = self.output_proj(fused)
        memory = memory_map.flatten(2).transpose(1, 2).reshape(b, v, p, self.decoder_dim)

        detail_norm = memory.new_zeros(())
        if self.use_detail_residual and self.detail_positions:
            detail = 0.0
            for pos in self.detail_positions:
                detail = detail + self.detail_projections[str(pos)](patch_layers[pos])
            detail = detail / float(len(self.detail_positions))
            detail_norm = detail.detach().float().norm(dim=-1).mean()
            memory = memory + self.detail_gamma.to(dtype=memory.dtype) * detail

        valid = _view_patch_valid_mask(b, v, p, view_mask, memory.device)
        if valid is not None:
            memory = memory * valid[:, :, :, None].to(dtype=memory.dtype)
        flat_memory = memory.reshape(b, v * p, self.decoder_dim)
        key_padding = None if valid is None else ~valid.reshape(b, v * p)
        self.last_logs = {
            "coarse_dpt_memory_norm": flat_memory.detach().float().norm(dim=-1).mean(),
            "coarse_dpt_detail_norm": detail_norm,
            "coarse_dpt_detail_gamma": self.detail_gamma.detach().float(),
        }
        for layer_value, norm_value in zip(self.layer_indices, input_norms):
            self.last_logs[f"coarse_dpt_layer_input_norm_l{layer_value}"] = norm_value
        return flat_memory, key_padding

    def load_official_dpt_state(self, checkpoint_path: str | Path, source_head: str = "point_head") -> dict[str, int]:
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            return {"matched": 0, "skipped_missing": 0, "skipped_shape": 0}
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(checkpoint, dict):
            source = checkpoint.get("model", checkpoint.get("state_dict", checkpoint.get("model_state", checkpoint)))
        else:
            source = checkpoint
        prefix = f"{source_head}."
        own = self.state_dict()
        matched = {}
        skipped_missing = 0
        skipped_shape = 0
        for key, value in source.items():
            key = key[7:] if key.startswith("module.") else key
            if not key.startswith(prefix):
                continue
            target_key = key[len(prefix) :]
            if target_key not in own:
                skipped_missing += 1
                continue
            if tuple(own[target_key].shape) != tuple(value.shape):
                skipped_shape += 1
                continue
            matched[target_key] = value
        self.load_state_dict(matched, strict=False)
        return {"matched": len(matched), "skipped_missing": skipped_missing, "skipped_shape": skipped_shape}
