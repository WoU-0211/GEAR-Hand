from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from gear_hand.reconstruction.rotation_utils import axis_angle_to_matrix, geodesic_loss


def masked_mean(x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Mean with a broadcastable boolean/float mask.

    The old helper divided by ``mask.sum()`` before expanding to ``x``'s shape,
    which under-counted elements when the mask had fewer dimensions than the
    tensor.  Here we explicitly expand the mask to the tensor shape so the
    denominator always matches the number of valid scalar values.
    """
    if mask is None:
        return x.mean()
    while mask.ndim < x.ndim:
        mask = mask.unsqueeze(-1)
    w = mask.to(device=x.device, dtype=x.dtype)
    if w.shape != x.shape:
        w = w.expand_as(x)
    return (x * w).sum() / w.sum().clamp_min(1.0)


def _weighted_add(total: torch.Tensor, logs: dict[str, torch.Tensor], name: str, raw: torch.Tensor, weight: float) -> torch.Tensor:
    weighted = raw * float(weight)
    logs[name] = raw
    logs[f"weighted_{name}"] = weighted.detach()
    raw_name = name.removeprefix("loss_")
    logs[f"loss_raw_{raw_name}"] = raw
    logs[f"loss_weighted_{raw_name}"] = weighted.detach()
    return total + weighted


def _global_step(batch: dict[str, Any]) -> int:
    step = batch.get("_global_step", 0)
    if isinstance(step, torch.Tensor):
        return int(step.detach().max().item())
    try:
        return int(step)
    except Exception:
        return 0


def _scheduled_weight(loss_cfg: dict[str, Any], name: str, default_weight: float, step: int) -> tuple[float, dict[str, float]]:
    sched = loss_cfg.get(f"{name}_schedule", {})
    if not isinstance(sched, dict) or not bool(sched.get("enabled", False)):
        return float(default_weight), {}
    start_weight = float(sched.get("start_weight", default_weight))
    final_weight = float(sched.get("final_weight", default_weight))
    start_step = int(sched.get("start_step", 0))
    ramp_steps = max(1, int(sched.get("ramp_steps", 1)))
    progress = min(max((int(step) - start_step) / float(ramp_steps), 0.0), 1.0)
    weight = start_weight + (final_weight - start_weight) * progress
    return float(weight), {
        f"{name}_schedule_progress": float(progress),
        f"{name}_effective_weight": float(weight),
    }


def _stage_weights(num_stages: int, gamma: float, normalize: bool, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    weights = torch.tensor(
        [float(gamma) ** (num_stages - stage_idx - 1) for stage_idx in range(num_stages)],
        device=device,
        dtype=dtype,
    )
    if normalize:
        weights = weights / weights.sum().clamp_min(1e-8)
    return weights


def _root_relative_euclidean_loss(pred: torch.Tensor, target: torch.Tensor, root_pred: torch.Tensor, root_target: torch.Tensor) -> torch.Tensor:
    """Root-relative mean Euclidean distance in the native 3D unit, usually meters.

    This is closer to MPJPE/MPVPE-style supervision than SmoothL1(beta=1).  With
    meter-scale hand targets, the previous SmoothL1 was effectively 0.5*x^2 and
    produced very small raw losses (~1e-4--1e-3), which made 3D geometry almost
    disappear unless huge weights were used.
    """
    pred_rr = pred - root_pred
    target_rr = target - root_target
    return torch.linalg.norm(pred_rr - target_rr, dim=-1).mean()


_JOINT_GROUPS = {
    "wrist": [0],
    "mcp": [1, 5, 9, 13, 17],
    "pip": [2, 6, 10, 14, 18],
    "dip": [3, 7, 11, 15, 19],
    "tip": [4, 8, 12, 16, 20],
}
_EDGE_GROUPS = {
    "root_mcp": [(0, 1), (0, 5), (0, 9), (0, 13), (0, 17)],
    "mcp_pip": [(1, 2), (5, 6), (9, 10), (13, 14), (17, 18)],
    "pip_dip": [(2, 3), (6, 7), (10, 11), (14, 15), (18, 19)],
    "dip_tip": [(3, 4), (7, 8), (11, 12), (15, 16), (19, 20)],
}
_FINGER_CHAINS = {
    "thumb": (1, 2, 3, 4),
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}
# MANO local hand-pose order used by manotorch with use_pca=False, excluding global orient.
# Keep this separate from the 21-joint OpenPose order; it is only for MANO rotation losses.
_MANO_LOCAL_POSE_NAMES = [
    "index_mcp",
    "index_pip",
    "index_dip",
    "middle_mcp",
    "middle_pip",
    "middle_dip",
    "pinky_mcp",
    "pinky_pip",
    "pinky_dip",
    "ring_mcp",
    "ring_pip",
    "ring_dip",
    "thumb_cmc",
    "thumb_mcp",
    "thumb_ip",
]


def _pose_weight_vector(cfg: dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    weights = torch.ones(len(_MANO_LOCAL_POSE_NAMES), device=device, dtype=dtype)
    if not isinstance(cfg, dict) or not bool(cfg.get("enabled", False)):
        return weights
    default_weight = float(cfg.get("default_weight", 1.0))
    weights.fill_(default_weight)
    for idx, name in enumerate(_MANO_LOCAL_POSE_NAMES):
        weights[idx] = float(cfg.get(name, weights[idx].item()))
    return weights


def _hand_pose_parameter_loss(
    pred_rot: torch.Tensor,
    target_rot: torch.Tensor,
    cfg: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    cfg = cfg or {}
    loss_type = str(cfg.get("loss_type", cfg.get("type", "geodesic"))).lower()
    if loss_type in {"rotmat", "rotmat_mse", "matrix_mse", "mse"}:
        root_per = ((pred_rot[:, :1] - target_rot[:, :1]) ** 2).mean(dim=(-1, -2, -3))
        pose_per = ((pred_rot[:, 1:] - target_rot[:, 1:]) ** 2).mean(dim=(-1, -2))
    elif loss_type in {"geodesic", "geo"}:
        root_per = geodesic_loss(pred_rot[:, :1], target_rot[:, :1], reduction="none").mean(dim=-1)
        pose_per = geodesic_loss(pred_rot[:, 1:], target_rot[:, 1:], reduction="none")
    else:
        raise ValueError(f"Unsupported hand pose loss type: {loss_type}")

    weighted_cfg = cfg.get("weighted", cfg.get("hand_pose_weighted", {}))
    weights = _pose_weight_vector(weighted_cfg, pred_rot.device, pred_rot.dtype)
    if isinstance(weighted_cfg, dict) and bool(weighted_cfg.get("enabled", False)):
        if bool(weighted_cfg.get("normalize_by_weight_sum", True)):
            pose_loss = (pose_per * weights[None]).sum(dim=-1).mean() / weights.sum().clamp_min(1e-8)
        else:
            pose_loss = (pose_per * weights[None]).mean()
    else:
        pose_loss = pose_per.mean()
    root_loss = root_per.mean()

    geo_diag = geodesic_loss(pred_rot[:, 1:], target_rot[:, 1:], reduction="none")
    root_geo_diag = geodesic_loss(pred_rot[:, :1], target_rot[:, :1], reduction="none")
    logs = {
        "loss_hand_pose_geodesic_deg_diag": torch.rad2deg(geo_diag).mean().detach(),
        "loss_global_orient_geodesic_deg_diag": torch.rad2deg(root_geo_diag).mean().detach(),
        "loss_hand_pose_weight_mean": weights.mean().detach(),
        "loss_hand_pose_weight_sum": weights.sum().detach(),
    }
    for idx, name in enumerate(_MANO_LOCAL_POSE_NAMES):
        logs[f"loss_hand_pose_{name}_deg_diag"] = torch.rad2deg(geo_diag[:, idx]).mean().detach()
    return root_loss, pose_loss, logs


def _joint_weight_vector(cfg: dict[str, Any], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    weights = torch.ones(21, device=device, dtype=dtype)
    for group, indices in _JOINT_GROUPS.items():
        value = float(cfg.get(f"{group}_weight", 1.0))
        weights[torch.as_tensor(indices, device=device)] = value
    return weights


def _root_relative_weighted_joint_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    root_pred: torch.Tensor,
    root_target: torch.Tensor,
    weights: torch.Tensor,
    normalize_by_weight_sum: bool = True,
) -> torch.Tensor:
    pred_rr = pred - root_pred
    target_rr = target - root_target
    err = torch.linalg.norm(pred_rr - target_rr, dim=-1)
    if normalize_by_weight_sum:
        return (err * weights[None]).sum(dim=-1).mean() / weights.sum().clamp_min(1e-8)
    return (err * weights[None]).mean()


def _bone_direction_loss(
    pred_joints: torch.Tensor,
    target_joints: torch.Tensor,
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    eps = float(cfg.get("eps", 1e-6))
    weighted_sum = pred_joints.new_zeros(())
    weight_sum = pred_joints.new_zeros(())
    logs: dict[str, torch.Tensor] = {}
    for group, edges in _EDGE_GROUPS.items():
        edge_weight = float(cfg.get(f"{group}_weight", 1.0))
        pred_vec = torch.stack([pred_joints[:, k] - pred_joints[:, j] for j, k in edges], dim=1)
        target_vec = torch.stack([target_joints[:, k] - target_joints[:, j] for j, k in edges], dim=1)
        pred_dir = F.normalize(pred_vec, dim=-1, eps=eps)
        target_dir = F.normalize(target_vec, dim=-1, eps=eps)
        cos = (pred_dir * target_dir).sum(dim=-1).clamp(-1.0 + 1e-7, 1.0 - 1e-7)
        group_loss = (1.0 - cos).mean()
        weighted_sum = weighted_sum + edge_weight * group_loss
        weight_sum = weight_sum + pred_joints.new_tensor(edge_weight)
        logs[f"{group}_dir_deg"] = torch.rad2deg(torch.acos(cos)).mean().detach()
    if bool(cfg.get("normalize_by_weight_sum", True)):
        loss = weighted_sum / weight_sum.clamp_min(1e-8)
    else:
        loss = weighted_sum / max(sum(len(edges) for edges in _EDGE_GROUPS.values()), 1)
    return loss, logs


def _bone_length_loss(
    pred_joints: torch.Tensor,
    target_joints: torch.Tensor,
    cfg: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    weighted_sum = pred_joints.new_zeros(())
    weight_sum = pred_joints.new_zeros(())
    logs: dict[str, torch.Tensor] = {}
    for group, edges in _EDGE_GROUPS.items():
        edge_weight = float(cfg.get(f"{group}_weight", 1.0))
        pred_len = torch.stack([torch.linalg.norm(pred_joints[:, k] - pred_joints[:, j], dim=-1) for j, k in edges], dim=1)
        target_len = torch.stack([torch.linalg.norm(target_joints[:, k] - target_joints[:, j], dim=-1) for j, k in edges], dim=1)
        group_loss = (pred_len - target_len).abs().mean()
        weighted_sum = weighted_sum + edge_weight * group_loss
        weight_sum = weight_sum + pred_joints.new_tensor(edge_weight)
        logs[f"{group}_bone_len_mm"] = (group_loss.detach() * 1000.0)
    if bool(cfg.get("normalize_by_weight_sum", True)):
        loss = weighted_sum / weight_sum.clamp_min(1e-8)
    else:
        loss = weighted_sum / max(sum(len(edges) for edges in _EDGE_GROUPS.values()), 1)
    return loss, logs


def _finger_chain_loss(
    pred_joints: torch.Tensor,
    target_joints: torch.Tensor,
    cfg: dict[str, Any],
) -> torch.Tensor:
    pip_tip_weight = float(cfg.get("pip_tip_weight", 0.5))
    losses = []
    for mcp, pip, _dip, tip in _FINGER_CHAINS.values():
        pred_mcp_tip = pred_joints[:, tip] - pred_joints[:, mcp]
        target_mcp_tip = target_joints[:, tip] - target_joints[:, mcp]
        pred_pip_tip = pred_joints[:, tip] - pred_joints[:, pip]
        target_pip_tip = target_joints[:, tip] - target_joints[:, pip]
        mcp_tip = torch.linalg.norm(pred_mcp_tip - target_mcp_tip, dim=-1)
        pip_tip = torch.linalg.norm(pred_pip_tip - target_pip_tip, dim=-1)
        losses.append((mcp_tip + pip_tip_weight * pip_tip) / (1.0 + pip_tip_weight))
    return torch.stack(losses, dim=1).mean()


def _tip_error_logs(pred_joints: torch.Tensor, target_joints: torch.Tensor) -> dict[str, torch.Tensor]:
    pred_rr = pred_joints - pred_joints[:, :1]
    target_rr = target_joints - target_joints[:, :1]
    logs = {}
    for finger, (_mcp, _pip, _dip, tip) in _FINGER_CHAINS.items():
        err = torch.linalg.norm(pred_rr[:, tip] - target_rr[:, tip], dim=-1).mean()
        logs[f"{finger}_tip_err_mm"] = err.detach() * 1000.0
    return logs


def _fov_from_intrinsics(intrinsics: torch.Tensor, image_size: int) -> torch.Tensor:
    h = float(image_size)
    w = float(image_size)
    fy = intrinsics[..., 1, 1].clamp_min(1e-6)
    fx = intrinsics[..., 0, 0].clamp_min(1e-6)
    fov_h = 2.0 * torch.atan((h / 2.0) / fy)
    fov_w = 2.0 * torch.atan((w / 2.0) / fx)
    return torch.stack([fov_h, fov_w], dim=-1)


def _camera_stage_losses(
    pred_extr: torch.Tensor,
    pred_pose_enc: torch.Tensor,
    target_extr: torch.Tensor,
    target_fov: torch.Tensor,
    cam_mask: torch.Tensor,
    multi_mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    pred_r = pred_extr[..., :3, :3]
    target_r = target_extr[..., :3, :3]
    pred_t = pred_extr[..., :3, 3]
    target_t = target_extr[..., :3, 3]
    pred_fov = pred_pose_enc[..., 7:9]

    trans = masked_mean(torch.linalg.norm(pred_t - target_t, dim=-1), cam_mask)
    rot = masked_mean(geodesic_loss(pred_r, target_r, reduction="none"), cam_mask)
    fov = masked_mean((pred_fov - target_fov).abs().sum(dim=-1), cam_mask)

    eye = torch.eye(3, device=pred_extr.device, dtype=pred_extr.dtype).expand(pred_extr.shape[0], 3, 3)
    first_trans = torch.linalg.norm(pred_t[:, 0], dim=-1)
    first_rot = geodesic_loss(pred_r[:, 0], eye, reduction="none")
    first_identity = masked_mean(first_trans + first_rot, multi_mask)
    return {
        "trans": trans,
        "rot": rot,
        "fov": fov,
        "first_identity": first_identity,
    }


def compute_losses(out: dict[str, torch.Tensor], batch: dict[str, Any], cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    w = cfg.get("loss", {})
    step = _global_step(batch)
    pred_j = out["pred_joints"]
    pred_v = out["pred_verts"]
    raw_tgt_j = batch["target_joints_3d"].to(pred_j.device)
    tgt_v = batch["target_verts_3d"].to(pred_v.device)
    joint_target = str(w.get("joint_target", "raw")).lower()
    use_mesh_joint_target = joint_target in {"mesh", "mesh_from_verts", "mano_mesh", "mesh_derived"}
    if use_mesh_joint_target:
        tgt_j = out.get("target_joints_3d_mesh")
        if tgt_j is None:
            raise KeyError("loss.joint_target=mesh_from_verts requires model output target_joints_3d_mesh")
        tgt_j = tgt_j.to(pred_j.device)
    else:
        tgt_j = raw_tgt_j

    pred_root = pred_j[:, :1]
    tgt_root = tgt_j[:, :1]

    # Geometry losses are MPJPE/MPVPE-like root-relative Euclidean losses in meters.
    # Log mm versions for readability, but optimize the meter-valued losses.
    loss_j3d_unweighted = _root_relative_euclidean_loss(pred_j, tgt_j, pred_root, tgt_root)
    joint3d_weighted_cfg = w.get("joint3d_weighted", {})
    use_weighted_joint3d = isinstance(joint3d_weighted_cfg, dict) and bool(joint3d_weighted_cfg.get("enabled", False))
    joint_weights = None
    if use_weighted_joint3d:
        joint_weights = _joint_weight_vector(joint3d_weighted_cfg, pred_j.device, pred_j.dtype)
        loss_j3d = _root_relative_weighted_joint_loss(
            pred_j,
            tgt_j,
            pred_root,
            tgt_root,
            joint_weights,
            bool(joint3d_weighted_cfg.get("normalize_by_weight_sum", True)),
        )
    else:
        loss_j3d = loss_j3d_unweighted
    loss_v3d = _root_relative_euclidean_loss(pred_v, tgt_v, pred_root, tgt_root)

    total = pred_j.new_zeros(())
    logs: dict[str, torch.Tensor] = {}
    total = _weighted_add(total, logs, "loss_joint3d", loss_j3d, float(w.get("joint3d", 20.0)))
    total = _weighted_add(total, logs, "loss_verts", loss_v3d, float(w.get("verts", 10.0)))
    logs["loss_joint3d_mm"] = (loss_j3d.detach() * 1000.0)
    logs["loss_joint3d_unweighted_mm"] = (loss_j3d_unweighted.detach() * 1000.0)
    if use_weighted_joint3d and joint_weights is not None:
        logs["loss_joint3d_weighted_mm"] = (loss_j3d.detach() * 1000.0)
        logs["loss_joint_weight_sum"] = joint_weights.sum().detach()
        logs["loss_joint_weight_mean"] = joint_weights.mean().detach()
    logs["loss_verts_mm"] = (loss_v3d.detach() * 1000.0)
    logs.update(_tip_error_logs(pred_j, tgt_j))
    if "coarse_pred_joints" in out and "coarse_pred_verts" in out:
        coarse_j = out["coarse_pred_joints"].to(pred_j.device)
        coarse_v = out["coarse_pred_verts"].to(pred_v.device)
        coarse_root = coarse_j[:, :1]
        coarse_j3d = _root_relative_euclidean_loss(coarse_j, tgt_j.detach(), coarse_root, tgt_root.detach())
        coarse_v3d = _root_relative_euclidean_loss(coarse_v, tgt_v.detach(), coarse_root, tgt_root.detach())
        logs["coarse_loss_joint3d_mm"] = coarse_j3d.detach() * 1000.0
        logs["coarse_loss_verts_mm"] = coarse_v3d.detach() * 1000.0
        logs["refined_minus_coarse_joint3d_mm"] = logs["loss_joint3d_unweighted_mm"] - logs["coarse_loss_joint3d_mm"]
        logs["refined_minus_coarse_verts_mm"] = logs["loss_verts_mm"] - logs["coarse_loss_verts_mm"]
    bone_dir_cfg = w.get("bone_dir", {})
    if isinstance(bone_dir_cfg, dict) and bool(bone_dir_cfg.get("enabled", False)):
        loss_bone_dir, bone_logs = _bone_direction_loss(pred_j, tgt_j, bone_dir_cfg)
        total = _weighted_add(total, logs, "loss_bone_dir", loss_bone_dir, float(bone_dir_cfg.get("weight", 0.0)))
        logs.update(bone_logs)
        logs.update({f"loss_{name}": value for name, value in bone_logs.items()})
    bone_len_cfg = w.get("bone_len", {})
    if isinstance(bone_len_cfg, dict) and bool(bone_len_cfg.get("enabled", False)):
        loss_bone_len, bone_len_logs = _bone_length_loss(pred_j, tgt_j, bone_len_cfg)
        total = _weighted_add(total, logs, "loss_bone_len", loss_bone_len, float(bone_len_cfg.get("weight", 0.0)))
        logs["loss_bone_len_mm"] = loss_bone_len.detach() * 1000.0
        logs.update(bone_len_logs)
        logs.update({f"loss_{name}": value for name, value in bone_len_logs.items()})
    finger_chain_cfg = w.get("finger_chain", {})
    if isinstance(finger_chain_cfg, dict) and bool(finger_chain_cfg.get("enabled", False)):
        loss_finger_chain = _finger_chain_loss(pred_j, tgt_j, finger_chain_cfg)
        total = _weighted_add(total, logs, "loss_finger_chain", loss_finger_chain, float(finger_chain_cfg.get("weight", 0.0)))
        logs["loss_finger_chain_mm"] = loss_finger_chain.detach() * 1000.0
    if use_mesh_joint_target:
        raw_root = raw_tgt_j[:, :1]
        raw_mesh_gap = _root_relative_euclidean_loss(raw_tgt_j, tgt_j.detach(), raw_root, tgt_root.detach())
        logs["loss_raw_vs_mesh_joint3d_mm"] = raw_mesh_gap.detach() * 1000.0

    view_mask = batch["view_mask"].to(pred_j.device).bool()
    view_counts = view_mask.sum(dim=1)
    multi_mask = view_counts > 1

    if "pred_cam_extr_stages" in out and "pred_pose_enc_stages" in out and multi_mask.any():
        target_extr = batch["extrinsics_w2c"].to(pred_j.device)[:, :, :3, :4]
        target_fov = _fov_from_intrinsics(batch["intrinsics"].to(pred_j.device), int(cfg.get("image", {}).get("crop_size", 518)))
        cam_mask = view_mask & multi_mask[:, None]
        stage_gamma = float(w.get("camera_stage_gamma", 0.6))
        pred_extr_stages = out["pred_cam_extr_stages"]
        pred_pose_stages = out["pred_pose_enc_stages"]
        num_stages = len(pred_extr_stages)
        cam_total = pred_j.new_zeros(())
        cam_unweighted_stage_sum = pred_j.new_zeros(())
        final_parts: dict[str, torch.Tensor] | None = None
        cam_stage_weights = _stage_weights(
            num_stages,
            stage_gamma,
            bool(w.get("camera_stage_normalize", True)),
            pred_j.device,
            pred_j.dtype,
        )
        for stage_idx, (pred_extr, pred_pose_enc) in enumerate(zip(pred_extr_stages, pred_pose_stages)):
            parts = _camera_stage_losses(pred_extr, pred_pose_enc, target_extr, target_fov, cam_mask, multi_mask)
            stage_raw = (
                float(w.get("camera_trans", 1.0)) * parts["trans"]
                + float(w.get("camera_rot", 1.0)) * parts["rot"]
                + float(w.get("camera_fov", 0.1)) * parts["fov"]
                + float(w.get("camera_first_identity", 1.0)) * parts["first_identity"]
            )
            cam_unweighted_stage_sum = cam_unweighted_stage_sum + stage_raw
            cam_total = cam_total + cam_stage_weights[stage_idx] * stage_raw
            logs[f"loss_camera_stage{stage_idx}_raw"] = stage_raw.detach()
            logs[f"loss_camera_stage{stage_idx}_weight"] = cam_stage_weights[stage_idx].detach()
            final_parts = parts
        camera_weight, schedule_logs = _scheduled_weight(w, "camera", float(w.get("camera", 5.0)), step)
        total = _weighted_add(total, logs, "loss_camera", cam_total, camera_weight)
        logs["loss_camera_unweighted_stage_sum"] = cam_unweighted_stage_sum.detach()
        logs["loss_camera_stage_weight_sum"] = cam_stage_weights.sum().detach()
        logs["loss_camera_effective_weight"] = pred_j.new_tensor(camera_weight)
        for name, value in schedule_logs.items():
            logs[f"loss_{name}"] = pred_j.new_tensor(value)
        if final_parts is not None:
            for name, value in final_parts.items():
                logs[f"loss_camera_{name}"] = value
                logs[f"loss_raw_camera_{name}"] = value
                logs[f"loss_weighted_camera_{name}"] = (
                    value.detach() * camera_weight * float(w.get(f"camera_{name}", 1.0))
                )
            logs["loss_camera_trans_mm"] = final_parts["trans"].detach() * 1000.0

    if "pred_joints_2d" in out:
        pred2d = out["pred_joints_2d"]
        raw_tgt2d = batch["target_joints_2d"].to(pred2d.device)
        joint2d_target = str(w.get("joint2d_target", "raw")).lower()
        use_mesh_joint2d_target = joint2d_target in {"mesh", "mesh_projected", "mesh_from_verts", "mano_mesh"}
        if use_mesh_joint2d_target:
            tgt2d = out.get("target_joints_2d_mesh")
            if tgt2d is None:
                raise KeyError("loss.joint2d_target=mesh_projected requires model output target_joints_2d_mesh")
            tgt2d = tgt2d.to(pred2d.device)
        else:
            tgt2d = raw_tgt2d
        vis = batch["target_joints_2d_vis"].to(pred2d.device) & view_mask[:, :, None]
        crop_size = float(cfg.get("image", {}).get("crop_size", 518))
        # L1 pixel reprojection, normalized by crop size.  Keep it final-only so
        # intermediate stages are steered by 3D/MANO geometry instead of overfitting
        # camera errors by distorting t/global orientation.
        loss_2d_px = (pred2d - tgt2d).abs().sum(dim=-1)
        loss_2d = masked_mean(loss_2d_px / crop_size, vis)
        total = _weighted_add(total, logs, "loss_joint2d", loss_2d, float(w.get("joint2d", 2.0)))
        logs["loss_joint2d_px"] = masked_mean(loss_2d_px.detach(), vis)
        if "coarse_pred_joints_2d" in out:
            coarse2d = out["coarse_pred_joints_2d"].to(pred2d.device)
            coarse_2d_px = (coarse2d - tgt2d).abs().sum(dim=-1)
            logs["coarse_loss_joint2d_px"] = masked_mean(coarse_2d_px.detach(), vis)
            logs["refined_minus_coarse_joint2d_px"] = logs["loss_joint2d_px"] - logs["coarse_loss_joint2d_px"]
        if use_mesh_joint2d_target:
            raw_mesh_2d_gap = torch.linalg.norm((raw_tgt2d - tgt2d).detach(), dim=-1)
            logs["loss_raw_vs_mesh_joint2d_px"] = masked_mean(raw_mesh_2d_gap, vis)
            raw_aux_weight = float(w.get("raw_joint2d_aux_weight", 0.0))
            if raw_aux_weight > 0:
                raw_loss_2d_px = (pred2d - raw_tgt2d).abs().sum(dim=-1)
                raw_loss_2d = masked_mean(raw_loss_2d_px / crop_size, vis)
                total = _weighted_add(total, logs, "loss_joint2d_raw_aux", raw_loss_2d, raw_aux_weight)

        z = out["pred_joints_z"]
        front = F.relu(float(w.get("front_epsilon", 1e-4)) - z)
        loss_front = masked_mean(front, batch["view_mask"].to(z.device)[:, :, None].bool())
        total = _weighted_add(total, logs, "loss_front", loss_front, float(w.get("front", 0.01)))

    has_mano = batch.get("has_mano")
    if has_mano is not None and has_mano.to(pred_j.device).any():
        mask = has_mano.to(pred_j.device).bool()
        if "mano_param_loss_mask" in batch:
            mask = mask & batch["mano_param_loss_mask"].to(pred_j.device).bool()
        if mask.any():
            gt_pose = batch["mano_pose"].to(pred_j.device).reshape(-1, 16, 3)
            gt_rot = axis_angle_to_matrix(gt_pose.reshape(-1, 3)).reshape(-1, 16, 3, 3)
            pred_rot = out["pred_pose_rotmat"]
            pose_loss_cfg = {
                "loss_type": w.get("hand_pose_loss_type", "geodesic"),
                "weighted": w.get("hand_pose_weighted", {}),
            }
            loss_root, loss_pose, pose_logs = _hand_pose_parameter_loss(pred_rot[mask], gt_rot[mask], pose_loss_cfg)
            logs.update(pose_logs)
            loss_beta = F.mse_loss(out["pred_betas"][mask], batch["mano_shape"].to(pred_j.device)[mask])
            total = _weighted_add(total, logs, "loss_global_orient", loss_root, float(w.get("global_orient", 0.2)))
            total = _weighted_add(total, logs, "loss_hand_pose", loss_pose, float(w.get("hand_pose", 0.1)))
            total = _weighted_add(total, logs, "loss_betas", loss_beta, float(w.get("betas", 0.02)))
        else:
            z = total * 0.0
            for name in ["loss_global_orient", "loss_hand_pose", "loss_betas"]:
                logs[name] = z
    else:
        z = total * 0.0
        for name in ["loss_global_orient", "loss_hand_pose", "loss_betas"]:
            logs[name] = z
            logs[f"weighted_{name}"] = z.detach()

    inter_cfg = w.get("intermediate_hand", {})
    if isinstance(inter_cfg, dict) and bool(inter_cfg.get("enabled", False)) and "pred_joints_stages" in out:
        stage_joints = out["pred_joints_stages"][:-1]
        stage_verts = out["pred_verts_stages"][:-1]
        if stage_joints and stage_verts:
            inter_gamma = float(inter_cfg.get("gamma", 0.6))
            inter_stage_weights = _stage_weights(
                len(stage_joints),
                inter_gamma,
                bool(inter_cfg.get("normalize_stage_weights", True)),
                pred_j.device,
                pred_j.dtype,
            )
            inter_total = pred_j.new_zeros(())
            inter_j3d_diag = pred_j.new_zeros(())
            inter_verts_diag = pred_j.new_zeros(())
            for stage_idx, (stage_pred_j, stage_pred_v) in enumerate(zip(stage_joints, stage_verts)):
                stage_root = stage_pred_j[:, :1]
                if use_weighted_joint3d and joint_weights is not None:
                    stage_j3d = _root_relative_weighted_joint_loss(
                        stage_pred_j,
                        tgt_j,
                        stage_root,
                        tgt_root,
                        joint_weights,
                        bool(joint3d_weighted_cfg.get("normalize_by_weight_sum", True)),
                    )
                else:
                    stage_j3d = _root_relative_euclidean_loss(stage_pred_j, tgt_j, stage_root, tgt_root)
                stage_verts_loss = _root_relative_euclidean_loss(stage_pred_v, tgt_v, stage_root, tgt_root)
                stage_loss = (
                    float(inter_cfg.get("joint3d_weight", w.get("joint3d", 20.0))) * stage_j3d
                    + float(inter_cfg.get("verts_weight", w.get("verts", 10.0))) * stage_verts_loss
                )
                if bool(inter_cfg.get("include_mano", True)) and has_mano is not None and has_mano.to(pred_j.device).any():
                    mask = has_mano.to(pred_j.device).bool()
                    if "mano_param_loss_mask" in batch:
                        mask = mask & batch["mano_param_loss_mask"].to(pred_j.device).bool()
                    if mask.any():
                        stage_rot = out["pred_pose_rotmat_stages"][stage_idx]
                        stage_betas = out["pred_betas_stages"][stage_idx]
                        gt_pose = batch["mano_pose"].to(pred_j.device).reshape(-1, 16, 3)
                        gt_rot = axis_angle_to_matrix(gt_pose.reshape(-1, 3)).reshape(-1, 16, 3, 3)
                        pose_loss_cfg = {
                            "loss_type": w.get("hand_pose_loss_type", "geodesic"),
                            "weighted": w.get("hand_pose_weighted", {}),
                        }
                        stage_root_loss, stage_pose_loss, _stage_pose_logs = _hand_pose_parameter_loss(stage_rot[mask], gt_rot[mask], pose_loss_cfg)
                        stage_loss = stage_loss + float(inter_cfg.get("global_orient_weight", w.get("global_orient", 0.2))) * stage_root_loss
                        stage_loss = stage_loss + float(inter_cfg.get("hand_pose_weight", w.get("hand_pose", 0.2))) * stage_pose_loss
                        stage_loss = stage_loss + float(inter_cfg.get("betas_weight", w.get("betas", 0.05))) * F.mse_loss(
                            stage_betas[mask], batch["mano_shape"].to(pred_j.device)[mask]
                        )
                inter_total = inter_total + inter_stage_weights[stage_idx] * stage_loss
                inter_j3d_diag = inter_j3d_diag + inter_stage_weights[stage_idx] * stage_j3d.detach()
                inter_verts_diag = inter_verts_diag + inter_stage_weights[stage_idx] * stage_verts_loss.detach()
                logs[f"loss_intermediate_hand_stage{stage_idx}_raw"] = stage_loss.detach()
                logs[f"loss_intermediate_hand_stage{stage_idx}_weight"] = inter_stage_weights[stage_idx].detach()
            inter_weight = float(inter_cfg.get("weight", 0.5))
            total = _weighted_add(total, logs, "loss_intermediate_hand", inter_total, inter_weight)
            logs["loss_intermediate_joint3d_mm"] = inter_j3d_diag * 1000.0
            logs["loss_intermediate_verts_mm"] = inter_verts_diag * 1000.0
            logs["loss_intermediate_hand_stage_weight_sum"] = inter_stage_weights.sum().detach()

    if bool(w.get("weak_root", False)):
        root_loss = torch.linalg.norm(out["pred_joints"][:, 0] - tgt_j[:, 0], dim=-1).mean()
        total = _weighted_add(total, logs, "loss_weak_root", root_loss, float(w.get("weak_root_weight", 0.05)))
        logs["loss_weak_root_mm"] = root_loss.detach() * 1000.0

    if "refiner_delta_pose6d" in out:
        delta_pose = out["refiner_delta_pose6d"].float()
        delta_betas = out["refiner_delta_betas"].float()
        delta_root_uv = out["refiner_delta_root_uv"].float()
        delta_log_depth = out["refiner_delta_log_depth"].float()
        crop_size = float(cfg.get("image", {}).get("crop_size", 518))
        loss_delta_pose = delta_pose.square().mean()
        loss_delta_betas = delta_betas.square().mean()
        loss_delta_root_uvd = (delta_root_uv / crop_size).square().mean() + delta_log_depth.square().mean()
        total = _weighted_add(total, logs, "loss_refiner_delta_pose_reg", loss_delta_pose, float(w.get("refiner_delta_pose_reg", 0.001)))
        total = _weighted_add(total, logs, "loss_refiner_delta_betas_reg", loss_delta_betas, float(w.get("refiner_delta_betas_reg", 0.001)))
        total = _weighted_add(total, logs, "loss_refiner_delta_root_uvd_reg", loss_delta_root_uvd, float(w.get("refiner_delta_root_uvd_reg", 0.001)))
        logs["refiner_delta_pose6d_norm"] = delta_pose.detach().norm(dim=-1).mean()
        logs["refiner_delta_betas_norm"] = delta_betas.detach().norm(dim=-1).mean()
        logs["refiner_delta_root_uv_px_norm"] = delta_root_uv.detach().norm(dim=-1).mean()
        logs["refiner_delta_log_depth_abs"] = delta_log_depth.detach().abs().mean()
        if "refiner_sampled_valid_ratio" in out:
            logs["refiner_sampled_valid_ratio"] = out["refiner_sampled_valid_ratio"].detach()
        for key, value in out.items():
            if (
                key.startswith("refiner_gate_mean_l")
                or key.startswith("refiner_gate_active_l")
                or key == "refiner_gate_mean"
                or key == "refiner_gate_active_ratio"
                or key == "refiner_view_confidence_entropy"
                or key == "refiner_view_confidence_max"
            ) and isinstance(value, torch.Tensor):
                logs[key] = value.detach()
        if (
            ("target_joints_3d_mesh" in out)
            and ("pred_root_uv" in out)
            and ("pred_root_depth" in out)
            and (float(w.get("refiner_root_uv", 0.0)) > 0.0 or float(w.get("refiner_root_log_depth", 0.0)) > 0.0)
        ):
            target_root = out["target_joints_3d_mesh"][:, 0].to(device=pred_j.device, dtype=torch.float32)
            target_depth = target_root[:, 2]
            intr_first = batch["intrinsics"].to(device=pred_j.device, dtype=torch.float32)[:, 0]
            depth_valid = torch.isfinite(target_depth) & (target_depth > 1e-5)
            if has_mano is not None:
                depth_valid = depth_valid & has_mano.to(pred_j.device).bool()
            z_safe = target_depth.clamp_min(1e-5)
            target_uv = torch.stack(
                [
                    target_root[:, 0] / z_safe * intr_first[:, 0, 0] + intr_first[:, 0, 2],
                    target_root[:, 1] / z_safe * intr_first[:, 1, 1] + intr_first[:, 1, 2],
                ],
                dim=-1,
            )
            target_uv = target_uv.detach()
            pred_root_uv = out["pred_root_uv"].to(device=pred_j.device, dtype=torch.float32)
            pred_root_depth = out["pred_root_depth"].to(device=pred_j.device, dtype=torch.float32).clamp_min(1e-5)
            uv_beta = float(w.get("refiner_root_uv_beta_px", 5.0))
            uv_px = F.smooth_l1_loss(pred_root_uv, target_uv, reduction="none", beta=uv_beta).sum(dim=-1)
            loss_root_uv = masked_mean(uv_px / crop_size, depth_valid)
            total = _weighted_add(total, logs, "loss_refiner_root_uv", loss_root_uv, float(w.get("refiner_root_uv", 0.0)))
            logs["loss_refiner_root_uv_l1_px"] = masked_mean((pred_root_uv - target_uv).abs().sum(dim=-1).detach(), depth_valid)
            depth_beta = float(w.get("refiner_root_log_depth_beta", 0.05))
            log_depth_abs = F.smooth_l1_loss(
                pred_root_depth.log(),
                target_depth.clamp_min(1e-5).log(),
                reduction="none",
                beta=depth_beta,
            )
            loss_log_depth = masked_mean(log_depth_abs, depth_valid)
            total = _weighted_add(
                total,
                logs,
                "loss_refiner_root_log_depth",
                loss_log_depth,
                float(w.get("refiner_root_log_depth", 0.0)),
            )
            logs["loss_refiner_root_depth_abs_mm"] = masked_mean((pred_root_depth - target_depth).abs().detach(), depth_valid) * 1000.0

    logs["loss_total"] = total
    return logs
