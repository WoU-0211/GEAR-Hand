from __future__ import annotations

import math
from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rotation_utils import matrix_to_axis_angle, rot6d_to_matrix


class MeshRefinementOutput(NamedTuple):
    pose6d: torch.Tensor
    pose_axis: torch.Tensor
    pose_rotmat: torch.Tensor
    betas: torch.Tensor
    root_uv: torch.Tensor
    root_depth: torch.Tensor
    delta_pose6d: torch.Tensor
    delta_betas: torch.Tensor
    delta_root_uv: torch.Tensor
    delta_log_depth: torch.Tensor
    sampled_valid_ratio: torch.Tensor
    gate_mean: torch.Tensor
    gate_active_ratio: torch.Tensor
    view_confidence: torch.Tensor
    view_confidence_entropy: torch.Tensor


def _mlp(in_dim: int, hidden_dim: int, out_dim: int, depth: int = 2, dropout: float = 0.0) -> nn.Sequential:
    depth = max(2, int(depth))
    layers: list[nn.Module] = [nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU()]
    if dropout > 0:
        layers.append(nn.Dropout(dropout))
    for _ in range(depth - 2):
        layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
    layers.append(nn.Linear(hidden_dim, out_dim))
    return nn.Sequential(*layers)


class DenseMeshFeatureSampler(nn.Module):
    """Paper Eqs. (6)-(7): project coarse vertices and bilinearly sample features."""
    def __init__(self, image_size: int = 518, depth_eps: float = 1e-5):
        super().__init__()
        self.image_size = int(image_size)
        self.depth_eps = float(depth_eps)

    def project(self, verts_first: torch.Tensor, extr: torch.Tensor, intr: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        b, s = extr.shape[:2]
        n = verts_first.shape[1]
        ones = torch.ones(b, n, 1, device=verts_first.device, dtype=verts_first.dtype)
        verts_h = torch.cat([verts_first, ones], dim=-1)
        cam = torch.einsum("bsij,bkj->bski", extr[:, :, :3, :4], verts_h)
        z = cam[..., 2]
        z_safe = z.clamp_min(1e-6)
        u = cam[..., 0] / z_safe
        v = cam[..., 1] / z_safe
        fx = intr[..., 0, 0][:, :, None]
        fy = intr[..., 1, 1][:, :, None]
        cx = intr[..., 0, 2][:, :, None]
        cy = intr[..., 1, 2][:, :, None]
        uv = torch.stack([u * fx + cx, v * fy + cy], dim=-1)
        return uv, z

    def sample(
        self,
        features: torch.Tensor,
        uv: torch.Tensor,
        z: torch.Tensor,
        view_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, v, c, _h, _w = features.shape
        n = uv.shape[2]
        grid_x = uv[..., 0] / float(self.image_size - 1) * 2.0 - 1.0
        grid_y = uv[..., 1] / float(self.image_size - 1) * 2.0 - 1.0
        grid = torch.stack([grid_x, grid_y], dim=-1).reshape(b * v, n, 1, 2)
        feat = features.reshape(b * v, c, features.shape[-2], features.shape[-1])
        sampled = F.grid_sample(feat, grid, mode="bilinear", padding_mode="zeros", align_corners=True)
        sampled = sampled[:, :, :, 0].permute(0, 2, 1).reshape(b, v, n, c)
        valid = (
            (z > self.depth_eps)
            & (uv[..., 0] >= 0)
            & (uv[..., 0] <= self.image_size - 1)
            & (uv[..., 1] >= 0)
            & (uv[..., 1] <= self.image_size - 1)
        )
        if view_mask is not None:
            valid = valid & view_mask.bool().to(valid.device)[:, :, None]
        sampled = sampled * valid[:, :, :, None].to(dtype=sampled.dtype)
        return sampled, valid


class ThreeScaleLayerPyramid(nn.Module):
    """Build the 37/74/148 hierarchy used by paper Sec. 3.3.

    The VGGT patch grid remains 37x37.  The 74/148 maps are learned upsampling
    features used only by the vertex sampler; they are not a new VGGT backbone.
    """

    def __init__(
        self,
        vggt_dim: int,
        num_layers: int,
        dim37: int = 256,
        dim74: int = 128,
        dim148: int = 64,
    ):
        super().__init__()
        self.projections = nn.ModuleList([nn.Conv2d(vggt_dim, dim37, kernel_size=1) for _ in range(num_layers)])
        self.up74 = nn.Sequential(
            nn.ConvTranspose2d(dim37, dim74, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=max(1, min(32, dim74 // 8)), num_channels=dim74),
            nn.GELU(),
            nn.Conv2d(dim74, dim74, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.up148 = nn.Sequential(
            nn.ConvTranspose2d(dim74, dim148, kernel_size=4, stride=2, padding=1, bias=False),
            nn.GroupNorm(num_groups=max(1, min(32, dim148 // 8)), num_channels=dim148),
            nn.GELU(),
            nn.Conv2d(dim148, dim148, kernel_size=3, padding=1),
            nn.GELU(),
        )
        self.num_layers = int(num_layers)

    def forward(self, patch_layers: list[torch.Tensor]) -> list[list[torch.Tensor]]:
        if len(patch_layers) != self.num_layers:
            raise ValueError(f"Expected {self.num_layers} patch layers, got {len(patch_layers)}")
        pyramids: list[list[torch.Tensor]] = []
        for patch, proj in zip(patch_layers, self.projections):
            b, v, p, c = patch.shape
            side = int(round(math.sqrt(p)))
            if side * side != p:
                raise ValueError(f"Expected square patch grid, got P={p}")
            feat = patch.reshape(b * v, side, side, c).permute(0, 3, 1, 2).contiguous()
            f37 = proj(feat)
            f74 = self.up74(f37)
            f148 = self.up148(f74)
            pyramids.append(
                [
                    f37.reshape(b, v, f37.shape[1], f37.shape[2], f37.shape[3]),
                    f74.reshape(b, v, f74.shape[1], f74.shape[2], f74.shape[3]),
                    f148.reshape(b, v, f148.shape[1], f148.shape[2], f148.shape[3]),
                ]
            )
        return pyramids


class VertexConditionedSigmoidGate(nn.Module):
    """Paper Eq. (8): fuse layer/scale samples with independent sigmoid gates.

    This intentionally avoids softmax layer competition.  Each layer-scale
    sample can be independently opened or suppressed for each view and vertex.
    """

    def __init__(
        self,
        scale_dims: list[int],
        num_layers: int,
        gate_dim: int = 128,
        hidden_dim: int = 256,
        image_size: int = 518,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.scale_projs = nn.ModuleList([nn.Linear(dim, gate_dim) for dim in scale_dims])
        self.layer_embed = nn.Parameter(torch.zeros(num_layers, gate_dim))
        self.scale_embed = nn.Parameter(torch.zeros(len(scale_dims), gate_dim))
        self.uv_mlp = _mlp(2, hidden_dim, gate_dim, depth=2, dropout=dropout)
        self.xyz_mlp = _mlp(3, hidden_dim, gate_dim, depth=2, dropout=dropout)
        self.gate_mlp = _mlp(gate_dim, hidden_dim, 1, depth=3, dropout=dropout)
        self.image_size = int(image_size)
        self.num_layers = int(num_layers)
        self.num_scales = int(len(scale_dims))

    def forward(
        self,
        sampled: list[list[torch.Tensor]],
        valid: list[list[torch.Tensor]],
        uv: torch.Tensor,
        verts_first: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        b, v, n = uv.shape[:3]
        uv_norm = uv / float(self.image_size - 1) * 2.0 - 1.0
        uv_ctx = self.uv_mlp(uv_norm)
        xyz = verts_first.float()
        xyz = xyz - xyz[:, :1]
        xyz_scale = xyz.detach().norm(dim=-1).mean(dim=-1, keepdim=True).clamp_min(1e-4)
        xyz_ctx = self.xyz_mlp(xyz / xyz_scale[:, None, :])[:, None].expand(-1, v, -1, -1)

        feats = []
        gates = []
        valids = []
        for layer_idx in range(self.num_layers):
            for scale_idx in range(self.num_scales):
                feat = self.scale_projs[scale_idx](sampled[layer_idx][scale_idx])
                ctx = (
                    feat
                    + self.layer_embed[layer_idx].to(device=feat.device, dtype=feat.dtype)
                    + self.scale_embed[scale_idx].to(device=feat.device, dtype=feat.dtype)
                    + uv_ctx.to(dtype=feat.dtype)
                    + xyz_ctx.to(dtype=feat.dtype)
                )
                gate = torch.sigmoid(self.gate_mlp(ctx))
                mask = valid[layer_idx][scale_idx][:, :, :, None].to(device=gate.device, dtype=gate.dtype)
                feats.append(feat)
                gates.append(gate * mask)
                valids.append(mask)

        feat_stack = torch.stack(feats, dim=3)  # [B, V, N, K, D]
        gate_stack = torch.stack(gates, dim=3)  # [B, V, N, K, 1]
        valid_stack = torch.stack(valids, dim=3)
        denom = gate_stack.sum(dim=3).clamp_min(1e-6)
        fused = (feat_stack * gate_stack).sum(dim=3) / denom

        gate_mean = []
        gate_active = []
        for k in range(gate_stack.shape[3]):
            m = valid_stack[:, :, :, k]
            g = gate_stack[:, :, :, k]
            gate_mean.append(g.sum() / m.sum().clamp_min(1.0))
            gate_active.append(((g > 0.5) & (m > 0)).to(dtype=g.dtype).sum() / m.sum().clamp_min(1.0))
        gate_mean_tensor = torch.stack(gate_mean).reshape(self.num_layers, self.num_scales)
        gate_active_tensor = torch.stack(gate_active).reshape(self.num_layers, self.num_scales)
        any_valid = valid_stack.squeeze(-1).any(dim=3)
        return fused, any_valid, gate_mean_tensor, gate_active_tensor


class CrossViewConfidenceFusion(nn.Module):
    """Paper Eq. (9): projection-masked confidence fusion across input views."""

    def __init__(self, dim: int, hidden_dim: int = 128):
        super().__init__()
        self.conf_head = _mlp(dim, hidden_dim, 1, depth=2, dropout=0.0)

    def forward(
        self,
        feats: torch.Tensor,
        valid: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.conf_head(feats).squeeze(-1)
        logits = logits.masked_fill(~valid, -1.0e4)
        alpha = torch.softmax(logits, dim=1) * valid.to(dtype=feats.dtype)
        alpha = alpha / alpha.sum(dim=1, keepdim=True).clamp_min(1e-8)
        conf = (alpha[:, :, :, None] * feats).sum(dim=1)
        num_valid_views = valid.sum(dim=1).clamp_min(1)
        entropy = -(alpha * alpha.clamp_min(1e-8).log()).sum(dim=1)
        entropy = (entropy / num_valid_views.float().log().clamp_min(1.0)).mean()
        return conf, alpha, entropy


class OrderedVertexResidualHead(nn.Module):
    """Paper Eqs. (10)-(11): predict residuals from ordered MANO vertex features.

    A small per-vertex channel projection keeps the fixed 778-vertex topology
    intact before flattening. This avoids global mean/max pooling without the
    prohibitively large 778*128 -> hidden projection of a raw flatten head.
    """

    def __init__(
        self,
        vertex_dim: int,
        num_vertices: int = 778,
        bottleneck_dim: int = 16,
        hidden_dim: int = 512,
        depth: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        if bottleneck_dim <= 0:
            raise ValueError(f"bottleneck_dim must be positive, got {bottleneck_dim}")
        self.num_vertices = int(num_vertices)
        self.vertex_proj = nn.Sequential(
            nn.LayerNorm(vertex_dim),
            nn.Linear(vertex_dim, bottleneck_dim),
            nn.GELU(),
        )

        flat_dim = self.num_vertices * int(bottleneck_dim)
        depth = max(2, int(depth))
        trunk: list[nn.Module] = [
            nn.LayerNorm(flat_dim),
            nn.Linear(flat_dim, hidden_dim),
            nn.GELU(),
        ]
        if dropout > 0:
            trunk.append(nn.Dropout(dropout))
        for _ in range(depth - 2):
            trunk.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
            if dropout > 0:
                trunk.append(nn.Dropout(dropout))
        self.trunk = nn.Sequential(*trunk)
        self.pose_adapter = nn.Linear(hidden_dim, 16 * 6)
        self.betas_adapter = nn.Linear(hidden_dim, 10)
        self.root_uvd_adapter = nn.Linear(hidden_dim, 3)
        nn.init.zeros_(self.pose_adapter.weight)
        nn.init.zeros_(self.pose_adapter.bias)
        nn.init.zeros_(self.betas_adapter.weight)
        nn.init.zeros_(self.betas_adapter.bias)
        nn.init.zeros_(self.root_uvd_adapter.weight)
        nn.init.zeros_(self.root_uvd_adapter.bias)

    def forward(self, vertex_feats: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if vertex_feats.ndim != 3:
            raise ValueError(f"Expected [B,N,C] vertex features, got {tuple(vertex_feats.shape)}")
        if vertex_feats.shape[1] != self.num_vertices:
            raise ValueError(f"Expected {self.num_vertices} vertices, got {vertex_feats.shape[1]}")
        feat = self.vertex_proj(vertex_feats).flatten(1)
        feat = self.trunk(feat)
        return self.pose_adapter(feat), self.betas_adapter(feat), self.root_uvd_adapter(feat)


class MeshAlignedVertexRefiner(nn.Module):
    """Paper Sec. 3.3: 3-scale hierarchy- and view-aware residual refiner.

    Coarse remains frozen in refiner-only training.  This module uses projected
    coarse MANO vertices to sample shallow/mid VGGT local features and predicts
    additive MANO/root residuals.
    """

    def __init__(
        self,
        vggt_dim: int,
        num_layers: int,
        image_size: int = 518,
        dim37: int = 256,
        dim74: int = 128,
        dim148: int = 64,
        gate_dim: int = 128,
        gate_hidden_dim: int = 256,
        head_hidden_dim: int = 512,
        head_depth: int = 3,
        view_aggregation: str = "confidence_only",
        residual_head_mode: str = "ordered_vertex_mlp",
        vertex_bottleneck_dim: int = 16,
        num_vertices: int = 778,
        dropout: float = 0.0,
        root_uv_delta_scale: float = 32.0,
        log_depth_delta_scale: float = 0.25,
    ):
        super().__init__()
        self.pyramid = ThreeScaleLayerPyramid(
            vggt_dim=vggt_dim,
            num_layers=num_layers,
            dim37=dim37,
            dim74=dim74,
            dim148=dim148,
        )
        self.sampler = DenseMeshFeatureSampler(image_size=image_size)
        self.gate = VertexConditionedSigmoidGate(
            scale_dims=[dim37, dim74, dim148],
            num_layers=num_layers,
            gate_dim=gate_dim,
            hidden_dim=gate_hidden_dim,
            image_size=image_size,
            dropout=dropout,
        )
        if str(view_aggregation).lower() != "confidence_only":
            raise ValueError("The submitted refiner supports view_aggregation='confidence_only' only")
        if str(residual_head_mode).lower() != "ordered_vertex_mlp":
            raise ValueError("The submitted refiner supports residual_head_mode='ordered_vertex_mlp' only")
        self.view_agg = CrossViewConfidenceFusion(gate_dim, hidden_dim=gate_hidden_dim)
        self.residual_head_mode = str(residual_head_mode).lower()
        self.residual_head = OrderedVertexResidualHead(
            vertex_dim=gate_dim,
            num_vertices=num_vertices,
            bottleneck_dim=vertex_bottleneck_dim,
            hidden_dim=head_hidden_dim,
            depth=head_depth,
            dropout=dropout,
        )
        self.root_uv_delta_scale = float(root_uv_delta_scale)
        self.log_depth_delta_scale = float(log_depth_delta_scale)
        self.image_size = int(image_size)
        self.num_layers = int(num_layers)
        self.num_scales = 3

    def forward(
        self,
        patch_layers: list[torch.Tensor],
        coarse: dict[str, torch.Tensor],
        extr: torch.Tensor,
        intr: torch.Tensor,
        view_mask: torch.Tensor | None,
    ) -> MeshRefinementOutput:
        pyramids = self.pyramid(patch_layers)
        uv, z = self.sampler.project(coarse["pred_verts"].float(), extr.float(), intr.float())
        sampled: list[list[torch.Tensor]] = []
        valid: list[list[torch.Tensor]] = []
        for layer_feats in pyramids:
            sampled_scales = []
            valid_scales = []
            for feat in layer_feats:
                sample, sample_valid = self.sampler.sample(feat, uv, z, view_mask)
                sampled_scales.append(sample)
                valid_scales.append(sample_valid)
            sampled.append(sampled_scales)
            valid.append(valid_scales)

        fused_vertex, fused_valid, gate_mean, gate_active = self.gate(sampled, valid, uv, coarse["pred_verts"].float())
        view_agg, view_conf, view_entropy = self.view_agg(fused_vertex, fused_valid)
        pose_raw, delta_betas, root_raw = self.residual_head(view_agg)
        delta_pose6d = pose_raw.reshape(view_agg.shape[0], 16, 6)
        delta_root_uv = torch.tanh(root_raw[:, :2]) * self.root_uv_delta_scale
        delta_log_depth = torch.tanh(root_raw[:, 2]) * self.log_depth_delta_scale

        pose6d = coarse["pose6d"].float() + delta_pose6d
        rotmats = rot6d_to_matrix(pose6d.reshape(-1, 6)).reshape(pose6d.shape[0], 16, 3, 3)
        pose_axis = matrix_to_axis_angle(rotmats).reshape(pose6d.shape[0], 48)
        betas = coarse["betas"].float() + delta_betas
        root_uv = (coarse["root_uv"].float() + delta_root_uv).clamp(0.0, float(self.image_size - 1))
        root_depth = (coarse["root_depth"].float() * torch.exp(delta_log_depth)).clamp_min(1e-4)
        return MeshRefinementOutput(
            pose6d=pose6d,
            pose_axis=pose_axis,
            pose_rotmat=rotmats,
            betas=betas,
            root_uv=root_uv,
            root_depth=root_depth,
            delta_pose6d=delta_pose6d,
            delta_betas=delta_betas,
            delta_root_uv=delta_root_uv,
            delta_log_depth=delta_log_depth,
            sampled_valid_ratio=fused_valid.float().mean(),
            gate_mean=gate_mean,
            gate_active_ratio=gate_active,
            view_confidence=view_conf,
            view_confidence_entropy=view_entropy,
        )
