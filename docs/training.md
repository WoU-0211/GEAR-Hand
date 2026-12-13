# Training

[Prepare the data and weights](data.md), then run from the repository root:

```bash
bash scripts/train.sh
```

Outputs: `outputs/pipeline/`. To select GPUs and a new output directory:

```bash
GPUS=0,1 RUN_DIR=outputs/run_02 bash scripts/train.sh
```

## Evaluate a trained Refiner

```bash
CONFIG=configs/evaluation_clean.yaml PROTOCOL=dexycb \
CHECKPOINT=outputs/pipeline/refiner/checkpoints/checkpoint.pt \
OUTPUT_DIR=outputs/eval/trained bash scripts/evaluate.sh
```

For the released weights, use the [README evaluation command](../README.md#evaluation).
