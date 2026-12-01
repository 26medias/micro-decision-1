# Needle Decision

Needle Decision selects an option and returns a probability for every candidate. It uses the full pretrained Needle 3 backbone with a separately trained scoring head. The backbone weights are frozen.

| Trained head | Held-out task | Test accuracy |
|---|---|---:|
| [Banking77](models/banking77.npz) | Route among 77 known intents, 3,080 utterances | 81.30% |
| [CLINC150](models/clinc150.npz) | Route among 150 known intents, 4,500 in-scope utterances | 86.20% |
| [Open-Jev](models/standardized.npz) | Choose among 2–8 options, 1,060 test examples within 256 tokens | 61.98% |

The routing heads encode the utterance and candidate names independently, then score candidates by dot product. The Open-Jev head reads the state, question, and options together. Both approaches score the supplied options directly without generating answer tokens.

The [compact release](COMPACT.md) shares one 35.34 MB Cactus archive across three retrained heads. The original heads listed above use the 231 MiB FP16 checkpoint. The [stock Needle comparison](benchmarks/stock-needle3/README.md) reports paired test accuracy, warm latency on CPU and GPU, and model weight sizes.

After installing the CUDA environment and downloading the backbone as shown below, try a committed head.

```bash
.venv/bin/python -m needle_decision.route models/banking77.npz 'My card has still not arrived'
```

## Data

Run these commands from the repository root with Bash, curl, gzip, and Python 3.10 or newer.

```bash
./scripts/download_data.sh
python -m needle_decision.data
```

The script downloads all five splits of Open-Jev's `release-v2-redistributable` at a fixed revision.
The loader streams Choice rows. It preserves each option's target probability when shuffling.
The audit checks target distributions and group overlap across splits.

The dataset card marks original generated content CC0.
It excludes upstream material from that dedication and flags some TypeSafe wording with an unverified license.
The download includes the dataset card and third-party notices. [Open-Jev release](https://huggingface.co/datasets/ZefanCai/Open-Jev/tree/c67699e13d0ae25e35b77165a4b6b079bedc8aba)

## Model

Use the full Needle 3 backbone for the first experiment.
Read each option's hidden state and the final decision marker before the vocabulary projection.
Train two 128-dimensional projections. Use their scaled dot product to score each option.

The completed runs trained only the scoring heads. LoRA, temperature calibration, and OOD evaluation remain future experiments.
The frozen-backbone trainer uses the Cactus stack output before vocabulary projection. [Cactus source](https://github.com/cactus-compute/cactus/tree/f16bf49d96925a636cfc296c6512a4cc7f08836f)

## Train the frozen head on CUDA

From the repository root, install the pinned Cactus implementation and download the Needle 3 training weights.

```bash
uv venv --python 3.12 .venv
uv pip install 'cactus-compute[train,gpu] @ git+https://github.com/cactus-compute/cactus.git@f16bf49d96925a636cfc296c6512a4cc7f08836f'
mkdir -p checkpoints
curl -fL https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/checkpoints/needle3.safetensors -o checkpoints/needle3.safetensors
export XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python -m needle_decision.train
.venv/bin/python -m needle_decision.predict 'The customer reports a duplicate charge.' 'Which team handles this?' billing shipping returns
```

The trainer samples at most 5,000 eligible training rows with seed 42.
It keeps complete inputs up to 256 tokens and 2 through 8 options.
It shuffles options once per row and caches the hidden states in memory.
The checkpoint at `runs/frozen/head.npz` contains the projections from the epoch with the lowest validation loss.
Inference also requires the base weights and tokenizer.
Accuracy counts any option tied for highest target probability as correct.
Brier score is the mean sum of squared differences from the supplied target distribution.

### First local run

The RTX 3080 trained on 5,000 examples for 10 epochs. Epoch 10 had the lowest validation loss (1.15455).
On 600 eligible validation rows the head reached 51.83% accuracy and a Brier score of 0.47288.
Uniform random selection has expected accuracy of 47.26% under the same tie rule. Uniform probabilities score 0.47454 on Brier.

## Intent routing experiments

See [the experiment journal](JOURNAL.md) for the hypotheses, published methods, splits, accuracy and input-length analysis.

```bash
bash scripts/download_intents.sh
export XLA_PYTHON_CLIENT_PREALLOCATE=false
.venv/bin/python -m needle_decision.intent
.venv/bin/python -m needle_decision.route runs/banking77/head.npz 'My card has still not arrived'
.venv/bin/python -m needle_decision.standardized
```

The intent trainer writes one head per dataset and a CSV of test outcomes for each catalog size. The routing command uses the saved catalog by default. Append candidate names to score a supplied list. The standardized Open-Jev checkpoint works with the original prediction command via `--head runs/standardized/head.npz`.
