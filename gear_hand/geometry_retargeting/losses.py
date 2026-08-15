from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from vggt.utils.pose_enc import extri_intri_to_pose_encoding
from vggt.utils.rotation import quat_to_mat


def compute_handcrop_loss(predictions: dict[str, torch.Tensor], batch: dict[str, Any], cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    weights = cfg["loss"]
    total = torch.zeros((), device=batch["images"].device, dtype=torch.float32)
    logs: dict[str, torch.Tensor] = {}
    if "pose_enc_list" in predictions:
        cam_logs = camera_loss(predictions["pose_enc_list"], batch, cfg)
        cam_total = cam_logs["loss_camera"] * float(weights.get("camera", 1.0))
        total = total + cam_total
        logs.update(cam_logs)
    if "depth" in predictions:
        depth = predictions["depth"].squeeze(-1)
        depth_logs = depth_loss(depth, batch, cfg)
        depth_total = depth_logs["loss_depth"] * float(weights.get("depth", 1.0))
        total = total + depth_total
        logs.update(depth_logs)
    if "world_points" in predictions:
        point_logs = point_loss(predictions["world_points"], batch, cfg)
        point_total = point_logs["loss_point"] * float(weights.get("point", 0.5))
        total = total + point_total
        logs.update(point_logs)
    logs["loss_total"] = total
    return logs


def camera_loss(pose_enc_list: list[torch.Tensor], batch: dict[str, Any], cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    view_mask = batch["view_mask"].bool()
    sample_mask = batch["loss_masks"]["camera"].bool()
    valid = view_mask & sample_mask[:, None]
    if valid.sum() == 0:
        dummy = pose_enc_list[-1].sum() * 0.0
        return {"loss_camera": dummy, "loss_camera_rot": dummy, "loss_camera_trans": dummy, "loss_camera_fov": dummy, "loss_camera_first_identity": dummy}
    target_extri = batch["extrinsics_w2c"][:, :, :3, :4]
    target_pose = extri_intri_to_pose_encoding(target_extri, batch["intrinsics"], batch["images"].shape[-2:])
    dataset_weight = batch["dataset_weight"].to(target_pose.device)
    slot = torch.arange(valid.shape[1], device=valid.device)[None, :]
    non_anchor = valid & (slot > 0)
    anchor = valid & (slot == 0)
    rot_acc = trans_acc = fov_acc = ident_acc = 0.0
    for pose in pose_enc_list:
        fov_acc = fov_acc + _masked_l1(pose[..., 7:], target_pose[..., 7:], valid, dataset_weight)
        trans_acc = trans_acc + _masked_l1(pose[..., :3], target_pose[..., :3], non_anchor, dataset_weight)
        pred_r = _quat_to_mat_safe(pose[..., 3:7])
        target_r = _quat_to_mat_safe(target_pose[..., 3:7])
        rot_acc = rot_acc + _masked_geodesic(pred_r, target_r, non_anchor, dataset_weight)
        ident_t = torch.zeros_like(pose[..., :3])
        ident_r = torch.eye(3, device=pose.device, dtype=pose.dtype).view(1, 1, 3, 3).expand_as(pred_r)
        ident_acc = ident_acc + _masked_l1(pose[..., :3], ident_t, anchor, dataset_weight)
        ident_acc = ident_acc + _masked_geodesic(pred_r, ident_r, anchor, dataset_weight)
    denom = float(len(pose_enc_list))
    rot = rot_acc / denom
    trans = trans_acc / denom
    fov = fov_acc / denom
    first_identity = ident_acc / denom
    weights = cfg["loss"]
    total = (
        rot * float(weights.get("camera_rot", 1.0))
        + trans * float(weights.get("camera_trans", 1.0))
        + fov * float(weights.get("camera_fov", 0.1))
        + first_identity * float(weights.get("camera_first_identity", 1.0))
    )
    return {
        "loss_camera": total,
        "loss_camera_rot": rot.detach(),
        "loss_camera_trans": trans.detach(),
        "loss_camera_fov": fov.detach(),
        "loss_camera_first_identity": first_identity.detach(),
    }


def depth_loss(pred_depth: torch.Tensor, batch: dict[str, Any], cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    mask = batch["depth_mask"].bool() & batch["view_mask"][:, :, None, None].bool()
    mask = mask & batch["loss_masks"]["depth"][:, None, None, None].bool()
    target = batch["depth"].to(pred_depth.device).clamp_min(1e-6)
    pred = pred_depth.clamp_min(1e-6)
    loss = F.smooth_l1_loss(torch.log(pred), torch.log(target), reduction="none")
    sample_weight = batch["dataset_weight"].to(pred.device)[:, None, None, None]
    return {"loss_depth": _weighted_masked_mean(loss, mask, sample_weight)}


def point_loss(pred_points: torch.Tensor, batch: dict[str, Any], cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    mask = batch["point_mask"].bool() & batch["view_mask"][:, :, None, None].bool()
    mask = mask & batch["loss_masks"]["point"][:, None, None, None].bool()
    target = batch["point_map_first"].to(pred_points.device)
    loss = F.smooth_l1_loss(pred_points, target, reduction="none").mean(dim=-1)
    sample_weight = batch["dataset_weight"].to(pred_points.device)[:, None, None, None]
    return {"loss_point": _weighted_masked_mean(loss, mask, sample_weight)}


def _masked_l1(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, sample_weight: torch.Tensor) -> torch.Tensor:
    loss = (pred - target).abs().mean(dim=-1)
    return _weighted_masked_mean(loss, mask, sample_weight[:, None])


def _masked_geodesic(pred_r: torch.Tensor, target_r: torch.Tensor, mask: torch.Tensor, sample_weight: torch.Tensor) -> torch.Tensor:
    rel = pred_r.transpose(-1, -2) @ target_r
    trace = rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
    cos = ((trace - 1.0) * 0.5).clamp(-1.0 + 1e-6, 1.0 - 1e-6)
    return _weighted_masked_mean(torch.acos(cos), mask, sample_weight[:, None])


def _weighted_masked_mean(loss: torch.Tensor, mask: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    while weight.ndim < loss.ndim:
        weight = weight.unsqueeze(-1)
    w = mask.to(loss.dtype) * weight.to(loss.dtype)
    denom = w.sum().clamp_min(1.0)
    return (loss * w).sum() / denom


def _quat_to_mat_safe(quat: torch.Tensor) -> torch.Tensor:
    quat = quat / quat.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return quat_to_mat(quat)
