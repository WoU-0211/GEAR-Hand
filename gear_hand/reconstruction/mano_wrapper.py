from __future__ import annotations

from pathlib import Path
from typing import Optional
import warnings

import numpy as np
import torch
import torch.nn as nn


FINGERTIP_VERTS = {4: [744], 8: [320], 12: [443], 16: [555], 20: [672]}
MAPPING_16_TO_21 = {
    0: 0,
    1: 5,
    2: 6,
    3: 7,
    4: 9,
    5: 10,
    6: 11,
    7: 17,
    8: 18,
    9: 19,
    10: 13,
    11: 14,
    12: 15,
    13: 1,
    14: 2,
    15: 3,
}


def build_openpose_joints_from_mano_verts(verts: torch.Tensor, joint_regressor: torch.Tensor) -> torch.Tensor:
    if verts.shape[-2:] != (778, 3):
        raise ValueError(f"Expected verts[..., 778, 3], got {tuple(verts.shape)}")
    leading = verts.shape[:-2]
    verts_flat = verts.reshape(-1, 778, 3)
    reg = joint_regressor.to(device=verts.device, dtype=verts.dtype)
    regressed = torch.einsum("jv,bvc->bjc", reg, verts_flat)
    joints = [None for _ in range(21)]
    for mano_id, joint_id in MAPPING_16_TO_21.items():
        joints[joint_id] = regressed[:, mano_id]
    for joint_id, vert_ids in FINGERTIP_VERTS.items():
        joints[joint_id] = verts_flat[:, vert_ids].mean(dim=1)
    return torch.stack(joints, dim=1).reshape(*leading, 21, 3)


class MockMANO(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("template_verts", torch.randn(778, 3) * 0.01)
        self.register_buffer("template_joints", torch.randn(21, 3) * 0.01)
        self.register_buffer("faces", torch.zeros(1, 3, dtype=torch.long), persistent=False)
        self.pose_fc = nn.Linear(48, 778 * 3)
        self.shape_fc = nn.Linear(10, 778 * 3)

    def forward(self, pose: torch.Tensor, betas: torch.Tensor, transl: Optional[torch.Tensor] = None):
        b = pose.shape[0]
        verts = self.template_verts.unsqueeze(0).expand(b, -1, -1).clone()
        verts = verts + 0.001 * self.pose_fc(pose).view(b, 778, 3)
        verts = verts + 0.001 * self.shape_fc(betas).view(b, 778, 3)
        joints = self.template_joints.unsqueeze(0).expand(b, -1, -1).clone()
        if transl is not None:
            verts = verts + transl[:, None, :]
            joints = joints + transl[:, None, :]
        return {"verts": verts, "joints": joints, "faces": self.faces}


class MANOWrapper(nn.Module):
    def __init__(
        self,
        mano_assets_root: str | Path = "assets/mano_v1_2",
        allow_mock: bool = False,
        flat_hand_mean: bool = True,
    ):
        super().__init__()
        self._use_mock = False
        self.flat_hand_mean = bool(flat_hand_mean)
        mano_assets_root = Path(mano_assets_root)
        try:
            _patch_numpy_aliases_for_chumpy()
            from manotorch.manolayer import ManoLayer
        except Exception as exc:
            if not allow_mock:
                raise ImportError("manotorch is required for real MANO. Install it or set mano.allow_mock=true for smoke tests.") from exc
            warnings.warn("Using MockMANO because manotorch is unavailable.")
            self._use_mock = True
            self.mock = MockMANO()
            self.faces = self.mock.faces
            return
        if not mano_assets_root.exists():
            if not allow_mock:
                raise FileNotFoundError(f"MANO assets root not found: {mano_assets_root}")
            warnings.warn(f"Using MockMANO because MANO assets root is missing: {mano_assets_root}")
            self._use_mock = True
            self.mock = MockMANO()
            self.faces = self.mock.faces
            return
        self.layer = ManoLayer(
            joint_rot_mode="axisang",
            use_pca=False,
            flat_hand_mean=self.flat_hand_mean,
            side="right",
            mano_assets_root=str(mano_assets_root),
            center_idx=None,
        )
        faces = self.layer.get_mano_closed_faces()
        self.register_buffer("faces", torch.as_tensor(faces, dtype=torch.long), persistent=False)
        self.register_buffer("joint_regressor", self.layer.th_J_regressor.detach().clone(), persistent=False)

    def forward(self, pose: torch.Tensor, betas: torch.Tensor, transl: Optional[torch.Tensor] = None):
        if transl is None:
            transl = torch.zeros(pose.shape[0], 3, device=pose.device, dtype=pose.dtype)
        if self._use_mock:
            return self.mock(pose, betas, transl=transl)
        out = self.layer(pose, betas)
        verts = out.verts + transl[:, None, :]
        joints = build_openpose_joints_from_mano_verts(verts - transl[:, None, :], self.joint_regressor) + transl[:, None, :]
        return {"verts": verts, "joints": joints, "faces": self.faces}


def _patch_numpy_aliases_for_chumpy() -> None:
    """Keep legacy chumpy/manotorch imports working on modern NumPy.

    chumpy 0.70 imports removed aliases such as np.bool and np.int at import
    time. Patching the aliases here avoids downgrading NumPy for the whole VGGT
    environment.
    """
    aliases = {
        "bool": np.bool_,
        "int": int,
        "float": float,
        "complex": complex,
        "object": object,
        "unicode": str,
        "str": str,
    }
    for name, value in aliases.items():
        if name not in np.__dict__:
            setattr(np, name, value)
