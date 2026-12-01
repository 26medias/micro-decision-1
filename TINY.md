# Needle Decision under 14 MB

This experimental build starts with Cactus Needle 3. It retains six of the original twenty transformer blocks and one hashed n-gram embedding site. The frozen backbone has 33,019,944 parameters. Each task adds a 196,608-parameter decision head, for 33,216,552 parameters per model.

## Run a decision

Install the Python 3.12 environment from the project README. From this branch or the extracted bundle, run:

```bash
export XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python -m needle_decision.route models/tiny/banking77.npz 'My card has still not arrived'
.venv/bin/python -m needle_decision.route models/tiny/clinc150.npz 'Will it rain tomorrow?'
.venv/bin/python -m needle_decision.predict --head models/tiny/standardized.npz 'The shop opens Monday.' 'Which day?' Monday Tuesday
```

The size budget covers the backbone, three heads, tokenizer, inference code, this guide and the Needle license. Python and JAX are separate dependencies. Inference expands weights to float32. The target measures disk footprint. This build was tested on an RTX 3080.

## How the experiment works

The Better Stack video demonstrates Cactus's published 45M-parameter Needle 2 on a microcontroller. At 2:54 the presenter explains its hashed lookup tables and Hadamard mixing. At 3:52 he describes training with two-bit weights. Our starting point is a pretrained Needle 3 checkpoint, so this experiment applies two-bit quantization after pretraining. [Video and timestamp](https://www.youtube.com/watch?v=M24yg6ZM7-I&t=232s)

1. Use Cactus's nested layer selection to keep original blocks 0, 4, 6, 9, 14 and 19. Select depth by file size before fitting any decision heads. Seven layers need 13,749,696 bytes for the backbone alone. Six need 9,111,552 bytes because that rung drops another n-gram table site.
2. For each quantized matrix, rotate groups of 128 weights into the Hadamard basis, save each group's norm in FP16 and pack four two-bit codebook indices per byte. The upstream reader reconstructs each group using the same basis and codebook. Small tensors retain their native export formats.
3. Decode the new weights, recompute frozen features, and fit the three heads with the project's existing data splits, seeds and validation selection. Each checkpoint selects its matching backbone at inference.

## Reproduce from the repository

Use the README data downloads and the pinned Cactus environment. Place the original training checkpoint in `checkpoints/needle3.safetensors`. The builder verifies its SHA-256 before export.

```bash
OPENBLAS_NUM_THREADS=1 JAX_PLATFORMS=cpu .venv/bin/python scripts/build_tiny.py
export OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python -m needle_decision.intent --tiny
.venv/bin/python -m needle_decision.standardized --tiny
for task in banking77 clinc150 standardized; do
  cp "runs/tiny/$task/head.npz" "models/tiny/$task.npz"
done
.venv/bin/python scripts/package_compact.py --tiny
```

The final command also works directly with the fitted weights in this branch. It writes `runs/needle-decision-tiny.zip` and enforces a 14,000,000-byte unpacked budget. The modified backbone derives from Cactus Compute's Needle 3 and carries the included Apache 2.0 license.

## Held-out top-choice accuracy

| Test set | Decisions | Full-depth compact | Six-layer CQ2 |
|---|---:|---:|---:|
| Banking77, all 77 intents | 3,080 | 81.46% | 80.55% |
| CLINC150, all 150 in-scope intents | 4,500 | 86.29% | 86.07% |
| Open-Jev Choice, up to 8 options and 256 tokens | 1,060 | 63.21% | 61.79% |

These scores cover single choices. The experiment evaluates the combined effects of depth selection, quantization and head refitting. The repository includes the [depth sweep and evaluation reports](benchmarks/tiny).

### Transfer to new decisions

The frozen Choice head scored 42.50% on BFCL function selection, 54.00% on COPA, 28.40% on fact-assisted OpenBookQA, and 19.25% on CommonsenseQA. Reversing the options changed the winning answer on more than half the examples in each dataset. [Baselines, input formats and per-example results](benchmarks/choice-transfer/README.md)
