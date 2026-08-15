from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch


ROOT_INDEX = 0


def _to_numpy(x: torch.Tensor | np.ndarray) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().float().cpu().numpy()
    return np.asarray(x)


def euclidean_errors_mm(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> np.ndarray:
    """Return per-point Euclidean errors in millimeters.

    Adapted to this project from POEM-v2's MeanEPE distance reduction.
    POEM stores meter-scale tensors and computes torch.norm over the xyz dim;
    this helper keeps the per-point errors and converts to millimeters.
    """

    pred_np = _to_numpy(pred).astype(np.float64)
    target_np = _to_numpy(target).astype(np.float64)
    return np.linalg.norm(pred_np - target_np, axis=-1) * 1000.0


def root_relative(
    points: torch.Tensor | np.ndarray,
    root: torch.Tensor | np.ndarray,
) -> np.ndarray:
    pts = _to_numpy(points).astype(np.float64)
    rt = _to_numpy(root).astype(np.float64)
    if rt.ndim == 2:
        rt = rt[:, None, :]
    return pts - rt


def compute_similarity_transform(
    source: torch.Tensor,
    target: torch.Tensor,
) -> torch.Tensor:
    """Batched similarity Procrustes alignment.

    Adapted from the WiLoR batched SVD implementation. The metric definition
    was cross-checked against POEM-v2's PA evaluator.
    This batched form avoids POEM-v2's scipy per-sample loop during full eval.
    """

    if source.ndim == 2:
        source = source.unsqueeze(0)
    if target.ndim == 2:
        target = target.unsqueeze(0)
    source = source.float()
    target = target.float()
    batch_size = source.shape[0]
    s1 = source.permute(0, 2, 1)
    s2 = target.permute(0, 2, 1)
    mu1 = s1.mean(dim=2, keepdim=True)
    mu2 = s2.mean(dim=2, keepdim=True)
    x1 = s1 - mu1
    x2 = s2 - mu2
    var1 = (x1 ** 2).sum(dim=(1, 2)).clamp_min(1e-12)
    k = torch.matmul(x1, x2.permute(0, 2, 1))
    u, _, v = torch.svd(k)
    vh = v.permute(0, 2, 1)
    z = torch.eye(u.shape[1], device=source.device, dtype=source.dtype).unsqueeze(0).repeat(batch_size, 1, 1)
    z[:, -1, -1] *= torch.sign(torch.linalg.det(torch.matmul(u, vh))).to(source.dtype)
    r = torch.matmul(torch.matmul(v, z), u.permute(0, 2, 1))
    trace = torch.matmul(r, k).diagonal(offset=0, dim1=-1, dim2=-2).sum(dim=-1)
    scale = (trace / var1).view(batch_size, 1, 1)
    t = mu2 - scale * torch.matmul(r, mu1)
    aligned = scale * torch.matmul(r, s1) + t
    return aligned.permute(0, 2, 1)


def _to_float_tensor_like(x: torch.Tensor | np.ndarray, like: torch.Tensor | None = None) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.detach().float()
    device = like.device if like is not None else torch.device("cpu")
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


def pa_error_mm(
    pred: torch.Tensor,
    target: torch.Tensor,
) -> np.ndarray:
    """Per-sample PA mean error in millimeters.

    Metric follows POEM-v2's PAEval shape convention, while the alignment is
    the WiLoR-style batched SVD implementation above for full-eval speed.
    """

    target_np = _to_numpy(target).astype(np.float64)
    aligned = pa_aligned_points(pred, target)
    return np.linalg.norm(aligned - target_np, axis=-1).mean(axis=-1) * 1000.0


def pa_aligned_points(pred: torch.Tensor | np.ndarray, target: torch.Tensor | np.ndarray) -> np.ndarray:
    pred_t = _to_float_tensor_like(pred)
    target_t = _to_float_tensor_like(target, pred_t)
    squeeze = pred_t.ndim == 2
    aligned = compute_similarity_transform(pred_t, target_t)
    if squeeze:
        aligned = aligned.squeeze(0)
    return aligned.detach().cpu().numpy().astype(np.float64)


def pck_auc_from_errors(
    errors_mm: np.ndarray,
    threshold_max_mm: float,
    steps: int = 100,
    valid_mask: np.ndarray | None = None,
) -> float:
    """PCK AUC with POEM-v2-style per-keypoint averaging.

    Adapted from POEM-v2's PCK implementation.
    POEM accumulates distances per keypoint, computes a PCK curve for each
    keypoint over linspace thresholds, integrates with trapz, normalizes by
    the area under an all-ones curve, then averages keypoint AUCs. This helper
    accepts already computed root-relative errors in millimeters.
    """

    errors = np.asarray(errors_mm, dtype=np.float64)
    if errors.ndim != 2:
        raise ValueError(f"errors_mm must have shape [N, K], got {errors.shape}")
    if valid_mask is None:
        valid = np.isfinite(errors)
    else:
        valid = np.asarray(valid_mask).astype(bool) & np.isfinite(errors)
    thresholds = np.linspace(0.0, float(threshold_max_mm), int(steps))
    area_under_one = np.trapz(np.ones_like(thresholds), thresholds)
    aucs: list[float] = []
    for k in range(errors.shape[1]):
        data = errors[valid[:, k], k]
        if data.size == 0:
            continue
        pck_curve = np.array([(data <= t).astype(float).mean() for t in thresholds], dtype=np.float64)
        aucs.append(float(np.trapz(pck_curve, thresholds) / area_under_one))
    if not aucs:
        return float("nan")
    return float(np.mean(aucs))


def _mean_or_nan(values: list[float] | np.ndarray) -> float:
    arr = np.asarray(values, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    return float(arr.mean())


@dataclass
class EvalAccumulator:
    protocol: str
    auc_threshold_max_mm: float
    auc_steps: int = 100
    pa_mpvpe_alignment_source: str = "vertices"
    per_sample: list[dict[str, Any]] = field(default_factory=list)
    _rr_joint_errors: list[np.ndarray] = field(default_factory=list)
    _rr_vert_errors: list[np.ndarray] = field(default_factory=list)
    _pa_joint_errors: list[np.ndarray] = field(default_factory=list)
    _pa_vert_errors: list[np.ndarray] = field(default_factory=list)

    def update(
        self,
        pred_joints: torch.Tensor,
        pred_verts: torch.Tensor,
        gt_joints: torch.Tensor,
        gt_verts: torch.Tensor,
        batch: dict[str, Any],
        pred_joints_2d: torch.Tensor | None = None,
    ) -> None:
        bsz = pred_joints.shape[0]
        pred_root = pred_joints[:, ROOT_INDEX : ROOT_INDEX + 1]
        gt_root = gt_joints[:, ROOT_INDEX : ROOT_INDEX + 1]
        pred_j_rr = root_relative(pred_joints, pred_root)
        gt_j_rr = root_relative(gt_joints, gt_root)
        pred_v_rr = root_relative(pred_verts, pred_root)
        gt_v_rr = root_relative(gt_verts, gt_root)

        rr_j = euclidean_errors_mm(pred_j_rr, gt_j_rr)
        rr_v = euclidean_errors_mm(pred_v_rr, gt_v_rr)
        abs_j = euclidean_errors_mm(pred_joints, gt_joints)
        abs_v = euclidean_errors_mm(pred_verts, gt_verts)
        root_err = euclidean_errors_mm(pred_joints[:, ROOT_INDEX], gt_joints[:, ROOT_INDEX])
        raw_rr_j_mean = np.full((bsz,), np.nan, dtype=np.float64)
        raw_pa_j = np.full((bsz,), np.nan, dtype=np.float64)
        if "target_joints_3d" in batch:
            raw_gt_joints = batch["target_joints_3d"]
            raw_gt_root = raw_gt_joints[:, ROOT_INDEX : ROOT_INDEX + 1]
            raw_gt_j_rr = root_relative(raw_gt_joints, raw_gt_root)
            raw_rr_j = euclidean_errors_mm(pred_j_rr, raw_gt_j_rr)
            raw_pa_aligned = pa_aligned_points(pred_joints, raw_gt_joints)
            raw_pa_errors = euclidean_errors_mm(raw_pa_aligned, raw_gt_joints)
            raw_rr_j_mean = raw_rr_j.mean(axis=1)
            raw_pa_j = raw_pa_errors.mean(axis=1)

        pa_joints_aligned = pa_aligned_points(pred_joints, gt_joints)
        pa_j_errors = euclidean_errors_mm(pa_joints_aligned, gt_joints)
        pa_j = pa_j_errors.mean(axis=1)
        if self.pa_mpvpe_alignment_source == "vertices":
            pa_verts_aligned = pa_aligned_points(pred_verts, gt_verts)
            pa_v_errors = euclidean_errors_mm(pa_verts_aligned, gt_verts)
            pa_v = pa_v_errors.mean(axis=1)
        else:
            # This branch is intentionally unused by default; if enabled later,
            # the JSON records that the vertex PA transform came from joints.
            raise NotImplementedError("joints-sourced PA-MPVPE transform is not enabled")

        self._rr_joint_errors.append(rr_j)
        self._rr_vert_errors.append(rr_v)
        self._pa_joint_errors.append(pa_j_errors)
        self._pa_vert_errors.append(pa_v_errors)

        joint2d_l1 = np.full((bsz,), np.nan, dtype=np.float64)
        joint2d_l2 = np.full((bsz,), np.nan, dtype=np.float64)
        joint2d_raw_l2 = np.full((bsz,), np.nan, dtype=np.float64)
        if pred_joints_2d is not None and "target_joints_2d" in batch and "target_joints_2d_vis" in batch:
            pred2d = _to_numpy(pred_joints_2d).astype(np.float64)
            gt2d = _to_numpy(batch["target_joints_2d"]).astype(np.float64)
            vis = _to_numpy(batch["target_joints_2d_vis"]).astype(bool)
            view_mask = _to_numpy(batch["view_mask"]).astype(bool)
            vis = vis & view_mask[:, :, None]
            l1 = np.abs(pred2d - gt2d).mean(axis=-1)
            l2 = np.linalg.norm(pred2d - gt2d, axis=-1)
            raw_l2 = None
            if "target_joints_2d_raw" in batch:
                raw_gt2d = _to_numpy(batch["target_joints_2d_raw"]).astype(np.float64)
                raw_l2 = np.linalg.norm(pred2d - raw_gt2d, axis=-1)
            for i in range(bsz):
                valid = vis[i]
                if valid.any():
                    joint2d_l1[i] = float(l1[i][valid].mean())
                    joint2d_l2[i] = float(l2[i][valid].mean())
                    if raw_l2 is not None:
                        joint2d_raw_l2[i] = float(raw_l2[i][valid].mean())

        for i in range(bsz):
            row = {
                "protocol": self.protocol,
                "dataset_name": batch.get("dataset_name", [""] * bsz)[i],
                "scene_id": batch.get("scene_id", [""] * bsz)[i],
                "frame_id": batch.get("frame_id", [""] * bsz)[i],
                "view_ids": batch.get("view_ids", [[] for _ in range(bsz)])[i],
                "num_views": int(_to_numpy(batch["view_mask"][i]).astype(bool).sum()),
                "rr_mpjpe_mm": float(rr_j[i].mean()),
                "rr_mpvpe_mm": float(rr_v[i].mean()),
                "pa_mpjpe_mm": float(pa_j[i]),
                "pa_mpvpe_mm": float(pa_v[i]),
                "absolute_mpjpe_mm_diagnostic": float(abs_j[i].mean()),
                "absolute_mpvpe_mm_diagnostic": float(abs_v[i].mean()),
                "root_mpjpe_mm_diagnostic": float(np.asarray(root_err).reshape(-1)[i]),
                "joint2d_l1_px": float(joint2d_l1[i]) if np.isfinite(joint2d_l1[i]) else None,
                "joint2d_l2_px": float(joint2d_l2[i]) if np.isfinite(joint2d_l2[i]) else None,
                "rr_mpjpe_raw_joints_mm_diagnostic": float(raw_rr_j_mean[i]) if np.isfinite(raw_rr_j_mean[i]) else None,
                "pa_mpjpe_raw_joints_mm_diagnostic": float(raw_pa_j[i]) if np.isfinite(raw_pa_j[i]) else None,
                "joint2d_raw_l2_px_diagnostic": float(joint2d_raw_l2[i]) if np.isfinite(joint2d_raw_l2[i]) else None,
            }
            self.per_sample.append(row)

    def summarize(self) -> dict[str, Any]:
        rr_j = np.concatenate(self._rr_joint_errors, axis=0) if self._rr_joint_errors else np.empty((0, 21))
        rr_v = np.concatenate(self._rr_vert_errors, axis=0) if self._rr_vert_errors else np.empty((0, 778))
        pa_j = np.concatenate(self._pa_joint_errors, axis=0) if self._pa_joint_errors else np.empty((0, 21))
        pa_v = np.concatenate(self._pa_vert_errors, axis=0) if self._pa_vert_errors else np.empty((0, 778))
        out = {
            "protocol": self.protocol,
            "num_samples": len(self.per_sample),
            "rr_mpjpe_mm": _mean_or_nan([x["rr_mpjpe_mm"] for x in self.per_sample]),
            "rr_mpvpe_mm": _mean_or_nan([x["rr_mpvpe_mm"] for x in self.per_sample]),
            "pa_mpjpe_mm": _mean_or_nan([x["pa_mpjpe_mm"] for x in self.per_sample]),
            "pa_mpvpe_mm": _mean_or_nan([x["pa_mpvpe_mm"] for x in self.per_sample]),
            "pa_mpvpe_alignment_source": self.pa_mpvpe_alignment_source,
            "auc_j": pck_auc_from_errors(rr_j, self.auc_threshold_max_mm, self.auc_steps) if len(rr_j) else float("nan"),
            "auc_v": pck_auc_from_errors(rr_v, self.auc_threshold_max_mm, self.auc_steps) if len(rr_v) else float("nan"),
            "rr_auc_j": pck_auc_from_errors(rr_j, self.auc_threshold_max_mm, self.auc_steps) if len(rr_j) else float("nan"),
            "rr_auc_v": pck_auc_from_errors(rr_v, self.auc_threshold_max_mm, self.auc_steps) if len(rr_v) else float("nan"),
            "pa_auc_j": pck_auc_from_errors(pa_j, self.auc_threshold_max_mm, self.auc_steps) if len(pa_j) else float("nan"),
            "pa_auc_v": pck_auc_from_errors(pa_v, self.auc_threshold_max_mm, self.auc_steps) if len(pa_v) else float("nan"),
            "auc_threshold_max_mm": self.auc_threshold_max_mm,
            "auc_steps": self.auc_steps,
            "joint2d_l1_px": _mean_or_nan([x["joint2d_l1_px"] for x in self.per_sample if x["joint2d_l1_px"] is not None]),
            "joint2d_l2_px": _mean_or_nan([x["joint2d_l2_px"] for x in self.per_sample if x["joint2d_l2_px"] is not None]),
            "joint2d_raw_l2_px_diagnostic": _mean_or_nan(
                [x["joint2d_raw_l2_px_diagnostic"] for x in self.per_sample if x["joint2d_raw_l2_px_diagnostic"] is not None]
            ),
            "absolute_mpjpe_mm_diagnostic": _mean_or_nan([x["absolute_mpjpe_mm_diagnostic"] for x in self.per_sample]),
            "absolute_mpvpe_mm_diagnostic": _mean_or_nan([x["absolute_mpvpe_mm_diagnostic"] for x in self.per_sample]),
            "root_mpjpe_mm_diagnostic": _mean_or_nan([x["root_mpjpe_mm_diagnostic"] for x in self.per_sample]),
            "rr_mpjpe_raw_joints_mm_diagnostic": _mean_or_nan(
                [x["rr_mpjpe_raw_joints_mm_diagnostic"] for x in self.per_sample if x["rr_mpjpe_raw_joints_mm_diagnostic"] is not None]
            ),
            "pa_mpjpe_raw_joints_mm_diagnostic": _mean_or_nan(
                [x["pa_mpjpe_raw_joints_mm_diagnostic"] for x in self.per_sample if x["pa_mpjpe_raw_joints_mm_diagnostic"] is not None]
            ),
        }
        return out
