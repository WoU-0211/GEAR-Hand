import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from gear_hand.config import load_config, validate_stage_initialization
from gear_hand.reconstruction.train import apply_trainable_scope, build_optimizer, warm_start_model


ROOT = Path(__file__).resolve().parents[1]


def small_model():
    model = nn.Module()
    model.vggt = nn.Linear(2, 2)
    model.hand_head = nn.Linear(2, 2)
    model.refiner = nn.Linear(2, 2)
    model.mano = nn.Module()
    model.mano.flat_hand_mean = True
    model.mano.layer = nn.Module()
    model.mano.layer.register_buffer("th_hands_mean", torch.zeros(1, 45))
    return model


class TrainingPipelineTests(unittest.TestCase):
    def test_clean_stage_configs(self):
        geometry = load_config(ROOT / "configs/geometry_retargeting_virtualcrop.yaml")
        a = load_config(ROOT / "configs/coarse_stage_a.yaml")
        b = load_config(ROOT / "configs/coarse_stage_b.yaml")
        r = load_config(ROOT / "configs/refiner.yaml")
        self.assertEqual(geometry["training"]["max_steps"], 25000)
        self.assertEqual(a["training"]["max_steps"], 50000)
        self.assertFalse(a["model"]["train_lora"])
        self.assertEqual(set(a["optimizer"]["param_groups"].values()), {5e-5})
        self.assertEqual(a["training"]["dataset_mix"], {"dexycb": 0.5, "ho3d": 0.5})
        self.assertEqual(a["data"]["random_view_choices"]["ho3d"], [3, 4, 5, 5])
        self.assertEqual(b["training"]["max_steps"], 30000)
        self.assertTrue(b["model"]["train_lora"])
        self.assertEqual(b["optimizer"]["param_groups"]["vggt_lora"], 1e-6)
        self.assertEqual(b["optimizer"]["param_groups"]["hand_head"], 3e-6)
        self.assertFalse(b["loss"]["camera_schedule"]["enabled"])
        self.assertEqual(b["loss"]["camera"], 2.0)
        self.assertEqual(r["training"]["max_steps"], 12000)
        self.assertEqual(r["training"]["trainable_scope"], "refiner_only")
        self.assertFalse(r["model"]["train_lora"])
        self.assertEqual(r["model"]["refiner"]["residual_head_mode"], "ordered_vertex_mlp")
        self.assertEqual(r["model"]["refiner"]["patch_layers"], [2, 4, 8, 9])
        self.assertIsNone(r["optimizer"]["param_groups"])
        self.assertIsNone(r["optimizer"]["param_group_min_lrs"])
        for config in (a, b, r):
            self.assertTrue(config["mano"]["flat_hand_mean"])
            self.assertEqual(config["training"]["grad_accum_steps"], 4)
        self.assertEqual(len({c["project"]["output_root"] for c in (a, b, r)}), 3)
        # Published-model evaluation is intentionally independent of new training.
        evaluation = load_config(ROOT / "configs/evaluation.yaml")
        self.assertFalse(evaluation["mano"]["flat_hand_mean"])

    def test_stage_a_cannot_warm_start_old_decoder(self):
        config = load_config(ROOT / "configs/coarse_stage_a.yaml")
        with self.assertRaisesRegex(ValueError, "new Coarse"):
            validate_stage_initialization(config, warm_start="old_coarse.pt")

    def test_refiner_optimizer_does_not_inherit_coarse_lr(self):
        config = load_config(ROOT / "configs/refiner.yaml")
        model = small_model()
        apply_trainable_scope(model, config, 1)
        optimizer, _ = build_optimizer(model, config["optimizer"], 1)
        self.assertEqual(len(optimizer.param_groups), 1)
        group = optimizer.param_groups[0]
        self.assertEqual(group["name"], "refiner")
        self.assertEqual(group["lr"], 5e-5)
        self.assertEqual(group["min_lr"], 1e-7)
        self.assertTrue(all(p.requires_grad == name.startswith("refiner.")
                            for name, p in model.named_parameters()))

    def test_later_stages_require_previous_checkpoint(self):
        for name in ("coarse_stage_b", "refiner"):
            config = load_config(ROOT / f"configs/{name}.yaml")
            with self.assertRaisesRegex(ValueError, "previous-stage"):
                validate_stage_initialization(config)
            validate_stage_initialization(config, warm_start="previous.pt")
            validate_stage_initialization(config, resume="current.pt")
            with self.assertRaises(ValueError):
                validate_stage_initialization(config, resume="current.pt", warm_start="previous.pt")

    def test_stage_a_requires_initializers(self):
        with tempfile.TemporaryDirectory() as directory:
            config = load_config(ROOT / "configs/coarse_stage_a.yaml")
            for key in ("official_checkpoint_path", "lora_checkpoint"):
                config["model"][key] = str(Path(directory) / key)
            with self.assertRaises(FileNotFoundError):
                validate_stage_initialization(config)
            for key in ("official_checkpoint_path", "lora_checkpoint"):
                Path(config["model"][key]).touch()
            validate_stage_initialization(config)

    def test_missing_frozen_vggt_weights_rejected(self):
        model = small_model()
        state = {k: v for k, v in model.state_dict().items() if not k.startswith("vggt.")}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "incomplete.pt"
            torch.save({"model": state}, path)
            with self.assertRaisesRegex(ValueError, "required model tensors"):
                warm_start_model(model, path, torch.device("cpu"), 1, require_full_model=True)

    def test_new_refiner_is_not_loaded_from_input(self):
        model = small_model()
        initial_refiner = model.refiner.weight.detach().clone()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        state["refiner.weight"].fill_(20)
        state["hand_head.weight"].fill_(3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "complete.pt"
            torch.save({"model": state}, path)
            warm_start_model(model, path, torch.device("cpu"), 1,
                             exclude_prefixes=["refiner."], require_full_model=True)
        torch.testing.assert_close(model.refiner.weight, initial_refiner)
        torch.testing.assert_close(model.hand_head.weight, torch.full_like(model.hand_head.weight, 3))

    def test_mean_pose_mismatch_rejected(self):
        model = small_model()
        state = {k: v.clone() for k, v in model.state_dict().items()}
        state["mano.layer.th_hands_mean"].fill_(1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong_mean.pt"
            torch.save({"model": state}, path)
            with self.assertRaisesRegex(ValueError, "MANO mean buffer differs"):
                warm_start_model(model, path, torch.device("cpu"), 1, require_full_model=True)


if __name__ == "__main__":
    unittest.main()
