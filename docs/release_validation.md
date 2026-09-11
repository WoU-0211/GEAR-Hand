# Release Validation

## Checkpoint Identity

Selected final model: the 12,000-step confidence-only Ordered-Vertex Refiner
on the final 30,000-step DexYCB/HO3D/OakInk Coarse model.

Full archived training checkpoint SHA-256:
`4725e41b5b8dbc8c269803169b6f550b426a67a50982718f865f6508a8ea26c4`.

The public `model.safetensors` includes all VGGT base, aggregator LoRA,
Coarse, and Refiner tensors. It excludes MANO assets and optimizer state.
It is an inference checkpoint, not an exact training-resume archive.
Use `weights_manifest.json` and `checksums.sha256` to verify the single file.

## Published-Model Compatibility Checks

- Eight unit tests: legacy name migration, collision rejection, empty LoRA
  rejection, LoRA/base separation, archived base-name compatibility, incomplete
  base rejection, MANO contract checking, and evaluation batch-size behavior.
- Full learned-tensor export/readback: exact equality for every included tensor.
- Original vs release preprocessing: tensor equality for one real test sample
  from each dataset, at DexYCB 8 / HO3D 5 / OakInk 4 views.
- Original vs release forward: sampled Coarse and Refiner vertices, joints,
  2D projections, mesh-derived GT joints, and projected GT match exactly.
- Real-sample backward checks, two views per dataset: finite losses and finite
  Refiner gradients; no gradients in frozen Coarse/VGGT; no optimizer steps or
  checkpoint modifications during these checks.

Test environment: Python 3.10, PyTorch 2.3.1+cu121, RTX 3080, bf16 autocast.
The existing server NumPy 1.23.0 produces a SciPy compatibility warning; the
new installation requirements use NumPy >=1.23.5,<2 instead. New dependency
installation is not claimed to have been tested on every CUDA/Python version.

These are compatibility/smoke checks, **not a fresh full-dataset evaluation
or a complete retraining**. The README result table comes from the archived
full test evaluations. End-to-end geometry-retargeting training was not rerun
for this packaging check; it requires the raw registered depth datasets.

## Clean Training Workflow Checks

The new training guide replaces the historical Tiny-MANO warm-start recipes
with Coarse A (`5e-5`, 50k), Coarse B (30k), and Ordered-Vertex Refiner (12k).
The published inference model and its evaluation config remain unchanged.

- All 16 unit tests pass, including eight new tests for configuration
  inheritance, initialization prerequisites, complete frozen-backbone loading,
  MANO mean compatibility, Refiner exclusion during warm-start, and optimizer
  group isolation.
- Stage A/B numerical optimizer, loss, sampling, and training settings were
  compared with their archived Clean-v3 YAMLs and match. Paths and initializer
  loading are adapted to the portable release layout.
- Real-data forward/backward checks cover Stage A on DexYCB/HO3D and Stage B
  and Refiner on DexYCB/HO3D/OakInk, with batch size 1 and two views. All losses
  and gradients are finite; vertex/joint shapes are `[1,778,3]` / `[1,21,3]`.
- Trainable parameter counts are 68,153,132 (A), 87,027,500 (B), and 9,917,193
  (Refiner). Stage A has no LoRA gradients; Stage B has gradients in all 192
  LoRA tensors; Refiner has gradients only in the Refiner. Frozen VGGT base
  parameters never receive gradients.
- The freshly initialized zero-output heads can block upstream gradients on
  the first backward pass. These checks verify finite output-head gradients,
  not that every new upstream tensor receives a nonzero gradient immediately.
- No optimizer steps or source checkpoint writes were performed in this
  isolated GPU diagnostic. See [the generated smoke report](clean_training_smoke.json).

Stage B was checked with the actual zero-mean Stage A 50k checkpoint. Since a
completed matching clean Stage B checkpoint was not available in the backup,
the new Refiner was also checked on Stage A for architecture/convention
compatibility only. This is **not** a Stage B quality evaluation, a Refiner
convergence test, or an end-to-end reproduction of the archived scores.

## Packaging Issues Found and Handled

1. A historical extracted VGGT base file retained `qkv.base.* / proj.base.*`
   tensor names. A permissive pre-injection load skipped 192 tensors. The
   release loader now normalizes the archived names and fails on missing base
   parameters. This does not modify the original model checkpoint.
2. The selected model's actual MANO mean buffer is nonzero, despite an old
   config saying `flat_hand_mean=true`. Public evaluation reconstructs that
   saved convention from licensed MANO assets; clean-training recipes and
   historical-checkpoint inference are documented separately.
3. Dataset-specific default batch sizes previously overrode an explicit global
   `--batch-size`. Protocol overrides are now opt-in, with global default 1.
4. Mesh-derived target configurations now fail if the mesh-derived targets are
   absent instead of silently falling back to raw dataset joints.

No original server project, training process, dataset, or archived checkpoint
was changed during preparation.
