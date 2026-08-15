from __future__ import annotations

import torch
import torch.nn.functional as F


def rot6d_to_matrix(x: torch.Tensor) -> torch.Tensor:
    """Convert 6D rotation representation to rotation matrices.

    Input shape (..., 6), output shape (..., 3, 3). Based on Zhou et al.
    """
    a1 = x[..., 0:3]
    a2 = x[..., 3:6]
    b1 = F.normalize(a1, dim=-1, eps=1e-6)
    b2 = a2 - (b1 * a2).sum(dim=-1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=-1, eps=1e-6)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack((b1, b2, b3), dim=-2)


def matrix_to_axis_angle(matrix: torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices to axis-angle.

    This is a small dependency-free implementation compatible with OpenCV/MANO
    conventions. Input (..., 3, 3), output (..., 3).
    """
    eps = 1e-6
    m = matrix
    cos_angle = ((m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2]) - 1.0) * 0.5
    cos_angle = cos_angle.clamp(-1.0 + eps, 1.0 - eps)
    angle = torch.acos(cos_angle)
    axis = torch.stack(
        [m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]],
        dim=-1,
    )
    axis = axis / (2.0 * torch.sin(angle).unsqueeze(-1)).clamp_min(eps)
    aa = axis * angle.unsqueeze(-1)
    small = angle < 1e-4
    if small.any():
        # First-order approximation around identity.
        aa_small = 0.5 * torch.stack(
            [m[..., 2, 1] - m[..., 1, 2], m[..., 0, 2] - m[..., 2, 0], m[..., 1, 0] - m[..., 0, 1]],
            dim=-1,
        )
        aa = torch.where(small.unsqueeze(-1), aa_small, aa)
    return aa


def axis_angle_to_matrix(axis_angle: torch.Tensor) -> torch.Tensor:
    """Convert axis-angle rotations to matrices."""
    eps = 1e-8
    angle = axis_angle.norm(dim=-1, keepdim=True).clamp_min(eps)
    axis = axis_angle / angle
    x, y, z = axis.unbind(-1)
    ca = torch.cos(angle[..., 0])
    sa = torch.sin(angle[..., 0])
    one = torch.ones_like(ca)
    C = one - ca
    row0 = torch.stack([ca + x * x * C, x * y * C - z * sa, x * z * C + y * sa], dim=-1)
    row1 = torch.stack([y * x * C + z * sa, ca + y * y * C, y * z * C - x * sa], dim=-1)
    row2 = torch.stack([z * x * C - y * sa, z * y * C + x * sa, ca + z * z * C], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def geodesic_loss(pred_rot: torch.Tensor, target_rot: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    rel = pred_rot.transpose(-1, -2) @ target_rot
    trace = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    loss = torch.acos(cos)
    if reduction == "mean":
        return loss.mean()
    if reduction == "sum":
        return loss.sum()
    return loss
