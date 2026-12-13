import json
import tempfile
import unittest
from pathlib import Path
from argparse import Namespace

import torch
from torch import nn

from gear_hand.checkpoint import load_checkpoint_state, load_vggt_base, migrate_legacy_state_dict, validate_mano_release_contract
from gear_hand.config import load_config
from gear_hand.export import export_checkpoint
from gear_hand.geometry_retargeting.data import build_adapters, build_sample_index
from gear_hand.geometry_retargeting.lora import LoRALinear, load_lora_state_dict
from gear_hand.reconstruction.eval import _protocol_batch_size, _batch_size_retry_schedule


class ReleaseTests(unittest.TestCase):
    def test_inference_export_round_trip(self):
        weights = {
            "vggt.aggregator.block.lora_A": torch.ones(2, 3),
            "vggt.aggregator.block.base.weight": torch.zeros(3, 3),
            "hand_head.weight": torch.eye(3),
            "refiner.residual_head.weight": torch.eye(3),
        }
        with tempfile.TemporaryDirectory() as tmp:
            checkpoint = Path(tmp) / "train.pt"
            out = Path(tmp) / "release"
            torch.save({
                "step": 42,
                "model": {**weights, "mano.layer.th_hands_mean": torch.ones(45)},
            }, checkpoint)
            export_checkpoint(checkpoint, out)
            self.assertEqual({p.name for p in out.iterdir()}, {"model.safetensors", "weights_manifest.json"})
            self.assertEqual(json.loads((out / "weights_manifest.json").read_text()), {
                "release_format": "single_complete_model",
                "mano_flat_hand_mean": False,
            })
            restored, metadata = load_checkpoint_state(out)
            self.assertFalse(metadata["mano_flat_hand_mean"])
            self.assertEqual(set(restored), set(weights))
            for key, value in weights.items():
                torch.testing.assert_close(restored[key], value)

    def test_geometry_inputs(self):
        configs = Path(__file__).resolve().parents[1] / "configs"
        for name in ("geometry_retargeting_virtualcrop", "preprocessing_virtualcrop"):
            with self.subTest(config=name), tempfile.TemporaryDirectory() as tmp:
                cfg = load_config(configs / f"{name}.yaml")
                cfg["project"]["output_root"] = tmp
                cfg["paths"]["poem_v2_tars"] = tmp
                self.assertEqual(set(build_adapters(cfg)), {"dexycb", "ho3d"})
                self.assertEqual(set(build_sample_index(cfg)), {"dexycb", "ho3d"})

    def test_archived_base_names_are_loaded(self):
        model = nn.Module()
        model.attn = nn.Module()
        model.attn.qkv = nn.Linear(3, 4)
        saved = {k.replace(".qkv.", ".qkv.base."): torch.ones_like(v) for k, v in model.state_dict().items()}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            torch.save({"model": saved}, path)
            load_vggt_base(model, path)
        for tensor in model.state_dict().values():
            torch.testing.assert_close(tensor, torch.ones_like(tensor))

    def test_incomplete_base_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "base.pt"
            torch.save({}, path)
            with self.assertRaises(ValueError):
                load_vggt_base(nn.Linear(3, 4), path)

    def test_key_migration_is_value_preserving(self):
        tensor = torch.randn(2, 3)
        state = migrate_legacy_state_dict({"module.refiner.vertex_token_head.weight": tensor})
        self.assertIs(state["refiner.residual_head.weight"], tensor)

    def test_key_collision_rejected(self):
        with self.assertRaises(ValueError):
            migrate_legacy_state_dict({"module.x": torch.ones(1), "x": torch.zeros(1)})

    def test_empty_lora_rejected(self):
        model = nn.Module()
        model.adapter = LoRALinear(nn.Linear(3, 4), rank=2, alpha=4)
        with self.assertRaises(KeyError):
            load_lora_state_dict(model, {}, strict=True)

    def test_lora_only_load_keeps_base(self):
        model = nn.Module()
        model.adapter = LoRALinear(nn.Linear(3, 4), rank=2, alpha=4)
        before = model.adapter.base.weight.detach().clone()
        load_lora_state_dict(model, {
            "vggt.adapter.lora_A": torch.ones_like(model.adapter.lora_A),
            "vggt.adapter.lora_B": torch.ones_like(model.adapter.lora_B),
            "adapter.base.weight": torch.zeros_like(before),
        })
        torch.testing.assert_close(model.adapter.base.weight, before)

    def test_release_mano_contract(self):
        model = nn.Module()
        model.mano = Namespace(flat_hand_mean=True)
        with self.assertRaises(ValueError):
            validate_mano_release_contract(model, {"mano_flat_hand_mean": False})

    def test_global_eval_batch_size_respected(self):
        args = Namespace(batch_size=1, ho3d_batch_size=-1, dexycb_batch_size=-1, oakink_batch_size=-1)
        for name in ("ho3d", "dexycb", "oakink"):
            self.assertEqual(_protocol_batch_size(args, name), 1)
        self.assertEqual(_batch_size_retry_schedule(6), [6, 3, 1])


if __name__ == "__main__":
    unittest.main()
