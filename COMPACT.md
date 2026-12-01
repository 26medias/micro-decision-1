# Compact Needle Decision

Use Python 3.12 with the Cactus training dependencies installed. For the RTX 3080 use the following environment.

```bash
uv venv --python 3.12 .venv
uv pip install 'cactus-compute[train,gpu] @ git+https://github.com/cactus-compute/cactus.git@f16bf49d96925a636cfc296c6512a4cc7f08836f'
export XLA_PYTHON_CLIENT_PREALLOCATE=false
```

Run the commands from the extracted bundle directory. The weights, tokenizer and three fitted heads are included.

```bash
.venv/bin/python -m needle_decision.route models/compact/banking77.npz 'My card has still not arrived'
.venv/bin/python -m needle_decision.route models/compact/clinc150.npz 'Will it rain tomorrow?'
.venv/bin/python -m needle_decision.predict --head models/compact/standardized.npz 'The shop opens Monday.' 'Which day?' Monday Tuesday
```

All three heads share the original full-depth quantized Cactus archive. The loader decodes its tensors in memory and restores the JAX backbone layout. The fitted heads use features from those decoded tensors. This release targets model size on disk. JAX uses float32 arrays during inference. Python, CUDA, JAX, and their runtime libraries are separate installation dependencies.

## Rebuild from the development repository

Use the repository README for the data downloads. Fetch the pinned archive and upstream license. The packaging command uses the committed compact heads.

```bash
mkdir -p checkpoints
base=https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8
curl -fL "$base/needle3.cact" -o checkpoints/needle3.cact
curl -fL "$base/LICENSE" -o checkpoints/NEEDLE-LICENSE
.venv/bin/python scripts/package_compact.py
```

To repeat training, run `python -m needle_decision.intent --compact` and `python -m needle_decision.standardized --compact` in the project environment. Training writes to `runs/compact/`. Each head uses the same dataset, seeds and training settings as its FP16 counterpart.

## Official test results

| Task | Examples | FP16 backbone | Compact backbone |
|---|---:|---:|---:|
| Banking77, full catalog | 3,080 | 81.30% | 81.46% |
| CLINC150, full in-scope catalog | 4,500 | 86.20% | 86.29% |
| Open-Jev, eligible short Choice inputs | 1,060 | 61.98% | 63.21% |
