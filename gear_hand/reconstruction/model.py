from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from vggt.heads.camera_head import CameraHead
from vggt.models.vggt import VGGT
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from gear_hand.geometry_retargeting.lora import inject_aggregator_attention_lora, load_lora_state_dict
from gear_hand.reconstruction.dpt_memory import DPTFeatureMemory
from gear_hand.reconstruction.mano_wrapper import MANOWrapper, build_openpose_joints_from_mano_verts
from gear_hand.reconstruction.refiner import MeshAlignedVertexRefiner
from gear_hand.reconstruction.rotation_utils import matrix_to_axis_angle, rot6d_to_matrix


class CrossAttnBlock(nn.Module):
    """MSA + image cross-attention + FFN for structured task tokens."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        self.norm3 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.ffn = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, dim))

    def forward(
        self,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        memory_key_padding_mask: torch.Tensor | None = None,
        token_key_padding_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = tokens
        q = self.norm1(x)
        x = x + self.self_attn(q, q, q, key_padding_mask=token_key_padding_mask, need_weights=False)[0]
        x = x + self.cross_attn(
            self.norm2(x), memory, memory, key_padding_mask=memory_key_padding_mask, need_weights=False
        )[0]
        x = x + self.ffn(self.norm3(x))
        return x


def _softplus_inverse(x: float) -> float:
    t = torch.tensor(float(x), dtype=torch.float32)
    return float(torch.log(torch.expm1(t)).item())


class StructuredMANOHead(nn.Module):
    def __init__(
        self,
        dim: int,
        hidden_dim: int = 512,
        root_head_depth: int = 2,
        pose_head_depth: int = 2,
        shape_head_depth: int = 2,
        root_uvd_head_depth: int = 2,
        head_dropout: float = 0.0,
        root_depth_init: float = 0.6,
        root_depth_min: float = 0.05,
        image_size: int = 518,
    ):
        super().__init__()
        self.root_head = self._mlp(dim, hidden_dim, 6, depth=int(root_head_depth), dropout=float(head_dropout))
        self.pose_head = self._mlp(dim, hidden_dim, 6, depth=int(pose_head_depth), dropout=float(head_dropout))
        self._zero_last(self.root_head)
        self._zero_last(self.pose_head)
        self.shape_head = self._mlp(dim, hidden_dim, 10, depth=int(shape_head_depth), dropout=float(head_dropout))
        self.root_uvd_head = self._mlp(dim * 3, hidden_dim, 3, depth=int(root_uvd_head_depth), dropout=float(head_dropout))
        self.root_depth_min = float(root_depth_min)
        self.image_size = int(image_size)
        self.register_buffer("identity_6d", torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float32), persistent=False)
        self._zero_last(self.shape_head)
        self._zero_last(self.root_uvd_head)
        with torch.no_grad():
            init_depth_raw = _softplus_inverse(max(float(root_depth_init) - self.root_depth_min, 1e-4))
            self.root_uvd_head[-1].bias.copy_(torch.tensor([0.0, 0.0, init_depth_raw], dtype=torch.float32))

    @staticmethod
    def _mlp(in_dim: int, hidden_dim: int, out_dim: int, depth: int = 2, dropout: float = 0.0) -> nn.Sequential:
        depth = max(2, int(depth))
        dropout = float(dropout)
        layers: list[nn.Module] = [nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden_dim), nn.GELU()]
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        for _ in range(depth - 2):
            layers.extend([nn.Linear(hidden_dim, hidden_dim), nn.GELU()])
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
        layers.append(nn.Linear(hidden_dim, out_dim))
        return nn.Sequential(*layers)

    @staticmethod
    def _zero_last(module: nn.Sequential) -> None:
        last = module[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(
        self,
        hand_tokens: torch.Tensor,
        camera_tokens: torch.Tensor,
        view_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        # hand_tokens: [B, 18, D]: root, 15 joints, beta, t
        pose_tokens = hand_tokens[:, :16]
        beta_tok = hand_tokens[:, 16]
        t_tok = hand_tokens[:, 17]
        id6 = self.identity_6d.to(hand_tokens.dtype).view(1, 1, 6)
        root_6d = self.root_head(pose_tokens[:, 0]).unsqueeze(1) + id6
        pose_6d = self.pose_head(pose_tokens[:, 1:]) + id6
        pose6d = torch.cat([root_6d, pose_6d], dim=1)
        rotmats = rot6d_to_matrix(pose6d.reshape(-1, 6)).reshape(hand_tokens.shape[0], 16, 3, 3)
        pose_axis = matrix_to_axis_angle(rotmats).reshape(hand_tokens.shape[0], 48)
        betas = self.shape_head(beta_tok)
        cam_anchor = camera_tokens[:, 0]
        if view_mask is None:
            cam_summary = camera_tokens.mean(dim=1)
        else:
            weights = view_mask.to(dtype=camera_tokens.dtype, device=camera_tokens.device)
            cam_summary = (camera_tokens * weights[:, :, None]).sum(dim=1) / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
        root_uvd_raw = self.root_uvd_head(torch.cat([t_tok, cam_anchor, cam_summary], dim=-1))
        root_uv = torch.sigmoid(root_uvd_raw[:, :2]) * float(self.image_size - 1)
        root_depth = F.softplus(root_uvd_raw[:, 2]) + self.root_depth_min
        return {
            "pose6d": pose6d,
            "pose_axis": pose_axis,
            "pose_rotmat": rotmats,
            "betas": betas,
            "root_uv": root_uv,
            "root_depth": root_depth,
            "root_uvd_raw": root_uvd_raw,
        }


class GEARHandModel(nn.Module):
    """Geometry-first multi-view hand reconstruction model."""

    @staticmethod
    def _supported_memory_fusions() -> set[str]:
        return {"dpt"}

    def __init__(self, cfg: dict[str, Any]):
        super().__init__()
        model_cfg = cfg["model"]
        image_size = int(cfg["image"].get("crop_size", 518))
        self.vggt = VGGT(img_size=image_size, enable_track=False)
        official_ckpt = model_cfg.get("official_checkpoint_path") or cfg.get("project", {}).get("official_checkpoint_path")
        if official_ckpt:
            self._load_checkpoint(self.vggt, official_ckpt)
        lora_ckpt = model_cfg.get("lora_checkpoint")
        train_lora_cfg = bool(model_cfg.get("train_lora", False))
        init_lora = bool(model_cfg.get("init_lora", bool(lora_ckpt) or train_lora_cfg))
        if init_lora:
            inject_aggregator_attention_lora(
                self.vggt,
                rank=int(model_cfg.get("lora_rank", 64)),
                alpha=float(model_cfg.get("lora_alpha", 128)),
                dropout=float(model_cfg.get("lora_dropout", 0.0)),
                target_modules=tuple(model_cfg.get("lora_modules", ["qkv", "proj"])),
            )
        if lora_ckpt:
            state = torch.load(lora_ckpt, map_location="cpu")
            lora_state = state.get("lora", state.get("state_dict", state)) if isinstance(state, dict) else state
            load_lora_state_dict(self.vggt, lora_state, strict=False)
        for p in self.vggt.parameters():
            p.requires_grad_(False)
        self.train_lora = train_lora_cfg
        if self.train_lora:
            trainable_lora = []
            for name, param in self.vggt.named_parameters():
                if ".lora_A" in name or ".lora_B" in name:
                    param.requires_grad_(True)
                    trainable_lora.append(name)
            if not trainable_lora:
                raise RuntimeError("model.train_lora=true, but no VGGT LoRA parameters were found")
        self.vggt.eval()
        if self.train_lora:
            # Official VGGT Aggregator enables gradient checkpointing in train mode.
            # Only LoRA A/B parameters are trainable; base VGGT weights stay frozen.
            self.vggt.aggregator.train()

        dim_in = int(model_cfg.get("vggt_token_dim", 2048))
        dim = int(model_cfg.get("decoder_dim", 512))
        raw_patch_layers = model_cfg.get("patch_layers")
        if raw_patch_layers is None:
            raw_patch_layers = [int(model_cfg.get("patch_layer", -1))]
        self.patch_layers = [int(layer) for layer in raw_patch_layers]
        if not self.patch_layers:
            raise ValueError("model.patch_layers must contain at least one VGGT aggregator layer")
        self.memory_fusion = str(model_cfg.get("memory_fusion", "dpt"))
        supported_memory = self._supported_memory_fusions()
        if self.memory_fusion not in supported_memory:
            raise ValueError(f"Unsupported memory_fusion={self.memory_fusion!r}; expected one of {sorted(supported_memory)}")
        self.num_hand_tokens = int(model_cfg.get("num_hand_tokens", 18))
        if self.num_hand_tokens != 18:
            raise ValueError("GEARHandModel expects 18 hand tokens: root + 15 joints + shape + wrist")
        self.hand_tokens = nn.Parameter(torch.randn(1, self.num_hand_tokens, dim) * 0.02)
        dpt_cfg = model_cfg.get("dpt_memory", {})
        self.memory_builder = DPTFeatureMemory(
            dim_in,
            dim,
            len(self.patch_layers),
            patch_grid_size=int(dpt_cfg.get("patch_grid_size", 37)),
            internal_features=int(dpt_cfg.get("internal_features", 256)),
            out_channels=dpt_cfg.get("out_channels", [256, 512, 1024, 1024]),
            pos_embed=bool(dpt_cfg.get("pos_embed", True)),
            use_detail_residual=bool(dpt_cfg.get("use_detail_residual", True)),
            detail_gamma_init=float(dpt_cfg.get("detail_gamma_init", 0.05)),
            layer_indices=self.patch_layers,
            detail_layers=dpt_cfg.get("detail_layers", [self.patch_layers[0], self.patch_layers[1]]),
            final_upsample=bool(dpt_cfg.get("final_upsample", False)),
        )
        self.dpt_partial_init_summary = None
        if bool(dpt_cfg.get("partial_init_from_vggt_dpt", False)):
            source_head = str(dpt_cfg.get("partial_init_source_head", "point_head"))
            ckpt_path = dpt_cfg.get("partial_init_checkpoint") or official_ckpt
            if ckpt_path:
                self.dpt_partial_init_summary = self.memory_builder.load_official_dpt_state(
                    ckpt_path, source_head=source_head
                )
                print({"event": "dpt_memory_partial_init", "source_head": source_head, **self.dpt_partial_init_summary})
        self.camera_proj = nn.Linear(dim_in, dim)
        self.blocks = nn.ModuleList(
            [
                CrossAttnBlock(
                    dim=dim,
                    num_heads=int(model_cfg.get("num_heads", 8)),
                    mlp_ratio=float(model_cfg.get("mlp_ratio", 4.0)),
                    dropout=float(model_cfg.get("dropout", 0.0)),
                )
                for _ in range(int(model_cfg.get("num_blocks", 4)))
            ]
        )
        self.camera_iterations = int(model_cfg.get("camera_iterations", 1))
        self.camera_head = CameraHead(
            dim_in=dim,
            trunk_depth=int(model_cfg.get("camera_trunk_depth", 4)),
            num_heads=int(model_cfg.get("camera_num_heads", model_cfg.get("num_heads", 8))),
            mlp_ratio=int(model_cfg.get("camera_mlp_ratio", model_cfg.get("mlp_ratio", 4))),
        )
        self._init_camera_head(float(model_cfg.get("camera_fov_init", 0.7)))
        inter_hand_cfg = cfg.get("loss", {}).get("intermediate_hand", {})
        self.return_intermediate_hand = bool(inter_hand_cfg.get("enabled", False))
        self.hand_head = StructuredMANOHead(
            dim=dim,
            hidden_dim=int(model_cfg.get("head_hidden_dim", dim)),
            root_head_depth=int(model_cfg.get("root_head_depth", 2)),
            pose_head_depth=int(model_cfg.get("pose_head_depth", 2)),
            shape_head_depth=int(model_cfg.get("shape_head_depth", 2)),
            root_uvd_head_depth=int(model_cfg.get("root_uvd_head_depth", 2)),
            head_dropout=float(model_cfg.get("head_dropout", 0.0)),
            root_depth_init=float(model_cfg.get("root_depth_init", 0.6)),
            root_depth_min=float(model_cfg.get("root_depth_min", 0.05)),
            image_size=image_size,
        )
        self.mano = MANOWrapper(
            mano_assets_root=cfg.get("mano", {}).get("assets_root", "assets/mano_v1_2"),
            allow_mock=bool(cfg.get("mano", {}).get("allow_mock", False)),
            flat_hand_mean=bool(cfg.get("mano", {}).get("flat_hand_mean", True)),
        )
        self.image_hw = (image_size, image_size)
        refiner_cfg = model_cfg.get("refiner", {})
        self.refiner_enabled = bool(refiner_cfg.get("enabled", False))
        self.refiner = None
        self.refiner_patch_layers = list(self.patch_layers)
        self.refiner_feature_scales = [37, 74, 148]
        if self.refiner_enabled:
            refiner_type = str(refiner_cfg.get("type", "mesh_aligned_vertex")).lower()
            if refiner_type != "mesh_aligned_vertex":
                raise ValueError("The public GEAR-Hand implementation supports model.refiner.type='mesh_aligned_vertex'")
            self.refiner_patch_layers = [int(layer) for layer in refiner_cfg.get("patch_layers", self.patch_layers)]
            self.refiner_feature_scales = [int(scale) for scale in refiner_cfg.get("feature_scales", [37, 74, 148])]
            if self.refiner_feature_scales != [37, 74, 148]:
                raise ValueError("The released refiner requires feature_scales=[37, 74, 148]")
            self.refiner = MeshAlignedVertexRefiner(
                vggt_dim=dim_in,
                num_layers=len(self.refiner_patch_layers),
                image_size=image_size,
                dim37=int(refiner_cfg.get("dim37", 256)),
                dim74=int(refiner_cfg.get("dim74", 128)),
                dim148=int(refiner_cfg.get("dim148", 64)),
                gate_dim=int(refiner_cfg.get("gate_dim", 128)),
                gate_hidden_dim=int(refiner_cfg.get("gate_hidden_dim", dim)),
                head_hidden_dim=int(refiner_cfg.get("head_hidden_dim", dim)),
                head_depth=int(refiner_cfg.get("head_depth", 3)),
                view_aggregation=str(refiner_cfg.get("view_aggregation", "confidence_only")),
                residual_head_mode=str(refiner_cfg.get("residual_head_mode", "ordered_vertex_mlp")),
                vertex_bottleneck_dim=int(refiner_cfg.get("vertex_bottleneck_dim", 16)),
                num_vertices=int(refiner_cfg.get("num_vertices", 778)),
                dropout=float(refiner_cfg.get("dropout", 0.0)),
                root_uv_delta_scale=float(refiner_cfg.get("root_uv_delta_scale", 32.0)),
                log_depth_delta_scale=float(refiner_cfg.get("log_depth_delta_scale", 0.25)),
            )

    def _init_camera_head(self, fov_init: float) -> None:
        """Start the trainable VGGT-style camera head from identity cameras.

        The original VGGT camera head is normally loaded from a pretrained
        checkpoint.  Here the task camera branch is newly initialized, so a zero
        FoV would make intrinsics infinite before the first update.
        """
        if self.camera_head is None:
            return
        nn.init.zeros_(self.camera_head.pose_branch.fc2.weight)
        with torch.no_grad():
            self.camera_head.pose_branch.fc2.bias.copy_(
                torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, fov_init, fov_init], dtype=torch.float32)
            )

    @staticmethod
    def _load_checkpoint(model: nn.Module, path: str | Path) -> None:
        ckpt = torch.load(path, map_location="cpu")
        if isinstance(ckpt, dict) and "model" in ckpt:
            state = ckpt["model"]
        elif isinstance(ckpt, dict) and "state_dict" in ckpt:
            state = ckpt["state_dict"]
        elif isinstance(ckpt, dict):
            state = ckpt
        else:
            raise TypeError(f"Unsupported checkpoint type {type(ckpt)!r}")
        state = {k[7:] if k.startswith("module.") else k: v for k, v in state.items()}
        model.load_state_dict(state, strict=False)

    def _backbone(self, images: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor] | int]:
        if self.train_lora:
            aggregated, patch_start_idx = self.vggt.aggregator(images)
        else:
            with torch.no_grad():
                aggregated, patch_start_idx = self.vggt.aggregator(images)
        return {"aggregated": aggregated, "patch_start_idx": patch_start_idx}

    def _camera_pose_from_tokens(self, camera_tokens: torch.Tensor) -> torch.Tensor:
        pose_tokens = self.camera_head.token_norm(camera_tokens)
        return self.camera_head.trunk_fn(pose_tokens, num_iterations=self.camera_iterations)[-1]

    @staticmethod
    def _root_from_uv_depth(root_uv: torch.Tensor, root_depth: torch.Tensor, intr_first: torch.Tensor) -> torch.Tensor:
        ones = torch.ones(root_uv.shape[0], 1, device=root_uv.device, dtype=torch.float32)
        pix = torch.cat([root_uv.float(), ones], dim=-1)
        rays = torch.linalg.solve(intr_first.float(), pix[..., None]).squeeze(-1)
        return rays * root_depth.float()[:, None]

    def _run_hand_head_stage(
        self,
        hand_tokens: torch.Tensor,
        camera_tokens: torch.Tensor,
        intr_first: torch.Tensor,
        view_mask: torch.Tensor | None,
    ) -> dict[str, torch.Tensor]:
        mano_params = self.hand_head(hand_tokens, camera_tokens, view_mask=view_mask)
        mano_zero = self.mano(mano_params["pose_axis"].float(), mano_params["betas"].float(), transl=None)
        root_first = self._root_from_uv_depth(mano_params["root_uv"], mano_params["root_depth"], intr_first)
        transl = root_first - mano_zero["joints"][:, 0].float()
        pred_verts = mano_zero["verts"] + transl[:, None, :]
        pred_joints = mano_zero["joints"] + transl[:, None, :]
        return {
            "pose6d": mano_params["pose6d"],
            "pose_axis": mano_params["pose_axis"],
            "pose_rotmat": mano_params["pose_rotmat"],
            "betas": mano_params["betas"],
            "transl": transl,
            "root_uv": mano_params["root_uv"],
            "root_depth": mano_params["root_depth"],
            "root_uvd_raw": mano_params["root_uvd_raw"],
            "pred_verts": pred_verts,
            "pred_joints": pred_joints,
            "faces": mano_zero["faces"],
        }

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        images = batch["images"]
        B, S = images.shape[:2]
        bb = self._backbone(images)
        aggregated: list[torch.Tensor] = bb["aggregated"]  # type: ignore[assignment]
        patch_start_idx: int = int(bb["patch_start_idx"])  # type: ignore[arg-type]
        patch_layers = [layer if layer >= 0 else len(aggregated) + layer for layer in self.patch_layers]
        bad_layers = [layer for layer in patch_layers if layer < 0 or layer >= len(aggregated)]
        if bad_layers:
            raise IndexError(f"Requested patch_layers={self.patch_layers}, but VGGT produced {len(aggregated)} layers")
        patch_layer_tokens = [aggregated[layer][:, :, patch_start_idx:, :] for layer in patch_layers]
        refiner_patch_layer_tokens = patch_layer_tokens
        if self.refiner_enabled and list(self.refiner_patch_layers) != list(self.patch_layers):
            refiner_layers = [layer if layer >= 0 else len(aggregated) + layer for layer in self.refiner_patch_layers]
            bad_refiner_layers = [layer for layer in refiner_layers if layer < 0 or layer >= len(aggregated)]
            if bad_refiner_layers:
                raise IndexError(
                    f"Requested refiner.patch_layers={self.refiner_patch_layers}, "
                    f"but VGGT produced {len(aggregated)} layers"
                )
            refiner_patch_layer_tokens = [aggregated[layer][:, :, patch_start_idx:, :] for layer in refiner_layers]
        cam = aggregated[-1][:, :, 0, :]
        view_mask = batch.get("view_mask")
        memory_logs: dict[str, torch.Tensor] = {}
        patch_mem, mem_key_padding = self.memory_builder(patch_layer_tokens, view_mask)
        if hasattr(self.memory_builder, "last_logs"):
            memory_logs = dict(getattr(self.memory_builder, "last_logs"))
        cam_tok = self.camera_proj(cam)
        hand_tok = self.hand_tokens.expand(B, -1, -1)
        tokens = torch.cat([hand_tok, cam_tok], dim=1)
        if view_mask is not None:
            token_masks = [
                torch.zeros(B, self.num_hand_tokens, dtype=torch.bool, device=images.device),
                ~view_mask.bool().to(images.device),
            ]
            token_key_padding = torch.cat(token_masks, dim=1)
        else:
            token_key_padding = None
        pose_enc_stages = []
        cam_extr_stages = []
        cam_intr_stages = []
        hand_stages = []
        for block in self.blocks:
            tokens = block(
                tokens,
                patch_mem,
                memory_key_padding_mask=mem_key_padding,
                token_key_padding_mask=token_key_padding,
            )
            cam_stage = tokens[:, self.num_hand_tokens : self.num_hand_tokens + S]
            pose_stage = self._camera_pose_from_tokens(cam_stage)
            extr_stage, intr_stage = pose_encoding_to_extri_intri(
                pose_stage, image_size_hw=self.image_hw, build_intrinsics=True
            )
            pose_enc_stages.append(pose_stage)
            cam_extr_stages.append(extr_stage)
            cam_intr_stages.append(intr_stage)
            if self.return_intermediate_hand:
                hand_stage = self._run_hand_head_stage(
                    tokens[:, : self.num_hand_tokens],
                    cam_stage,
                    intr_stage[:, 0],
                    view_mask,
                )
                hand_stages.append(hand_stage)
        hand_out = tokens[:, : self.num_hand_tokens]
        cam_out = tokens[:, self.num_hand_tokens : self.num_hand_tokens + S]
        pose_enc = pose_enc_stages[-1]
        extr = cam_extr_stages[-1]
        intr = cam_intr_stages[-1]
        hand_extr = extr
        hand_intr = intr
        final_hand = hand_stages[-1] if hand_stages else self._run_hand_head_stage(hand_out, cam_out, hand_intr[:, 0], view_mask)
        active_hand = final_hand
        refiner_outputs: dict[str, torch.Tensor] = {}
        if self.refiner_enabled:
            if self.refiner is None:
                raise RuntimeError("model.refiner.enabled=true but refiner module is missing")
            ref = self.refiner(
                refiner_patch_layer_tokens,
                final_hand,
                hand_extr,
                hand_intr,
                view_mask,
            )

            def _hand_from_refiner(ref_obj):
                mano_zero = self.mano(ref_obj.pose_axis.float(), ref_obj.betas.float(), transl=None)
                root_first = self._root_from_uv_depth(ref_obj.root_uv, ref_obj.root_depth, hand_intr[:, 0])
                transl = root_first - mano_zero["joints"][:, 0].float()
                return {
                    "pose6d": ref_obj.pose6d,
                    "pose_axis": ref_obj.pose_axis,
                    "pose_rotmat": ref_obj.pose_rotmat,
                    "betas": ref_obj.betas,
                    "transl": transl,
                    "root_uv": ref_obj.root_uv,
                    "root_depth": ref_obj.root_depth,
                    "root_uvd_raw": final_hand["root_uvd_raw"],
                    "pred_verts": mano_zero["verts"] + transl[:, None, :],
                    "pred_joints": mano_zero["joints"] + transl[:, None, :],
                    "faces": mano_zero["faces"],
                }

            active_hand = _hand_from_refiner(ref)
            refiner_outputs = {
                "refiner_delta_pose6d": ref.delta_pose6d,
                "refiner_delta_betas": ref.delta_betas,
                "refiner_delta_root_uv": ref.delta_root_uv,
                "refiner_delta_log_depth": ref.delta_log_depth,
                "refiner_sampled_valid_ratio": ref.sampled_valid_ratio,
            }
            if getattr(ref, "gate_mean", None) is not None:
                gate_mean = ref.gate_mean
                refiner_outputs["refiner_gate_mean"] = gate_mean.mean()
                for li, layer_value in enumerate(self.refiner_patch_layers):
                    for si, scale_value in enumerate(self.refiner_feature_scales):
                        refiner_outputs[f"refiner_gate_mean_l{layer_value}_s{scale_value}"] = gate_mean[li, si]
            if getattr(ref, "gate_active_ratio", None) is not None:
                gate_active = ref.gate_active_ratio
                refiner_outputs["refiner_gate_active_ratio"] = gate_active.mean()
                for li, layer_value in enumerate(self.refiner_patch_layers):
                    for si, scale_value in enumerate(self.refiner_feature_scales):
                        refiner_outputs[f"refiner_gate_active_l{layer_value}_s{scale_value}"] = gate_active[li, si]
            if hasattr(ref, "view_confidence_entropy"):
                refiner_outputs["refiner_view_confidence_entropy"] = ref.view_confidence_entropy
            if hasattr(ref, "view_confidence"):
                refiner_outputs["refiner_view_confidence_max"] = ref.view_confidence.max(dim=1).values.mean()
        mano_out = {"verts": active_hand["pred_verts"], "joints": active_hand["pred_joints"], "faces": active_hand["faces"]}
        out = {
            "pred_pose6d": active_hand["pose6d"],
            "pred_pose": active_hand["pose_axis"],
            "pred_pose_rotmat": active_hand["pose_rotmat"],
            "pred_betas": active_hand["betas"],
            "pred_transl": active_hand["transl"],
            "pred_root_uv": active_hand["root_uv"],
            "pred_root_depth": active_hand["root_depth"],
            "pred_root_uvd_raw": active_hand["root_uvd_raw"],
            "pred_verts": mano_out["verts"],
            "pred_joints": mano_out["joints"],
            "faces": mano_out["faces"],
            "camera_tokens": cam_out,
            "hand_tokens": hand_out,
            "memory_shape": torch.as_tensor(patch_mem.shape, device=images.device),
            "memory_token_count": torch.tensor(patch_mem.shape[1], device=images.device, dtype=torch.float32),
            "pred_pose_enc_stages": pose_enc_stages,
            "pred_cam_extr_stages": cam_extr_stages,
            "pred_cam_intr_stages": cam_intr_stages,
            "pred_pose_enc": pose_enc,
            "pred_cam_extr": extr,
            "pred_cam_intr": intr,
        }
        out.update(memory_logs)
        if self.refiner_enabled:
            coarse_proj = project_outputs(final_hand["pred_joints"], hand_extr, hand_intr)
            out.update(
                {
                    "coarse_pred_pose6d": final_hand["pose6d"],
                    "coarse_pred_pose": final_hand["pose_axis"],
                    "coarse_pred_pose_rotmat": final_hand["pose_rotmat"],
                    "coarse_pred_betas": final_hand["betas"],
                    "coarse_pred_transl": final_hand["transl"],
                    "coarse_pred_root_uv": final_hand["root_uv"],
                    "coarse_pred_root_depth": final_hand["root_depth"],
                    "coarse_pred_verts": final_hand["pred_verts"],
                    "coarse_pred_joints": final_hand["pred_joints"],
                    "coarse_pred_joints_2d": coarse_proj["pred_joints_2d"],
                    "coarse_pred_joints_z": coarse_proj["pred_joints_z"],
                }
            )
            out.update(refiner_outputs)
        if hand_stages:
            out.update(
                {
                    "pred_pose_stages": [stage["pose_axis"] for stage in hand_stages],
                    "pred_pose_rotmat_stages": [stage["pose_rotmat"] for stage in hand_stages],
                    "pred_betas_stages": [stage["betas"] for stage in hand_stages],
                    "pred_transl_stages": [stage["transl"] for stage in hand_stages],
                    "pred_verts_stages": [stage["pred_verts"] for stage in hand_stages],
                    "pred_joints_stages": [stage["pred_joints"] for stage in hand_stages],
                }
            )
        out.update(project_outputs(mano_out["joints"], hand_extr, hand_intr))
        if "target_verts_3d" in batch and "extrinsics_w2c" in batch and "intrinsics" in batch:
            target_verts = batch["target_verts_3d"].to(device=images.device, dtype=torch.float32)
            target_joints_mesh = build_openpose_joints_from_mano_verts(target_verts, self.mano.joint_regressor)
            target_proj = project_outputs(
                target_joints_mesh,
                batch["extrinsics_w2c"].to(device=images.device, dtype=torch.float32),
                batch["intrinsics"].to(device=images.device, dtype=torch.float32),
            )
            out.update(
                {
                    "target_joints_3d_mesh": target_joints_mesh,
                    "target_joints_2d_mesh": target_proj["pred_joints_2d"],
                    "target_joints_z_mesh": target_proj["pred_joints_z"],
                }
            )
        return out


def project_outputs(joints_first: torch.Tensor, extr: torch.Tensor, intr: torch.Tensor) -> dict[str, torch.Tensor]:
    B, S = extr.shape[:2]
    J = joints_first.shape[1]
    j_h = torch.cat([joints_first, torch.ones(B, J, 1, device=joints_first.device, dtype=joints_first.dtype)], dim=-1)
    cam = torch.einsum("bsij,bkj->bski", extr, j_h)
    z = cam[..., 2].clamp_min(1e-6)
    u = cam[..., 0] / z
    v = cam[..., 1] / z
    fx = intr[..., 0, 0][:, :, None]
    fy = intr[..., 1, 1][:, :, None]
    cx = intr[..., 0, 2][:, :, None]
    cy = intr[..., 1, 2][:, :, None]
    uv = torch.stack([u * fx + cx, v * fy + cy], dim=-1)
    return {"pred_joints_2d": uv, "pred_joints_z": cam[..., 2]}
