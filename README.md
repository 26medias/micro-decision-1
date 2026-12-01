# Needle Decision

A local decision model that reads a request, scores the options you supply, and returns a choice with a probability for each candidate. Three trained heads share one frozen [Cactus Needle 3 backbone](https://huggingface.co/Cactus-Compute/needle3).

**37.97 MB unpacked** · **3 task heads** · **35.84 MB ZIP**

[Quickstart](#quickstart) · [Model card](#model-card) · [Test results](#test-results) · [Benchmarks](benchmarks/stock-needle3/README.md) · [Experiment journal](JOURNAL.md)

## What it does

> “My card has still not arrived” → **`card_arrival`** from 77 banking intents.
>
> “Will it rain tomorrow?” → **`weather`** from 150 assistant intents.

Both examples ran locally from the extracted compact bundle. The CLI returns JSON with the winning label in `choice` and the scores in `probabilities`.

## Quickstart

From the repository root, install the tested Python 3.12 CUDA environment and fetch the pinned backbone. The compact heads are included in the repository.

```bash
uv venv --python 3.12 .venv
uv pip install 'cactus-compute[train,gpu] @ git+https://github.com/cactus-compute/cactus.git@f16bf49d96925a636cfc296c6512a4cc7f08836f'

mkdir -p checkpoints
base=https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8
curl -fL "$base/needle3.cact" -o checkpoints/needle3.cact
curl -fL "$base/tokenizer/tokenizer.model" -o checkpoints/tokenizer.model
export XLA_PYTHON_CLIENT_PREALLOCATE=false

.venv/bin/python -m needle_decision.route models/compact/banking77.npz 'My card has still not arrived'
```

Use `models/compact/clinc150.npz` for general assistant intents. The routing command defaults to the head’s complete catalog. Append candidate names to score a shorter list. For a portable copy, the [packaging guide](COMPACT.md) builds an offline bundle with the tokenizer, weights, heads, and inference code.

## Model card

| Property | Compact release |
|---|---|
| Backbone | Full-depth, 20-layer Needle 3. All heads share the original 35.34 MB quantized Cactus archive. |
| Trainable weights | Two 768 × 128 projections per head, totaling 196,608 learned parameters. The backbone stays frozen. |
| Intent routing | Banking77 and CLINC150 each have a supervised head. It encodes the request and intent names independently, pools their token states, and scores each pair by scaled dot product. |
| General choice | The Open-Jev head reads the state, question, and options together. It compares each option’s hidden state with the final decision marker. It accepts 2–8 options and up to 256 encoded tokens. |
| Runtime | Python and JAX. The loader expands the quantized backbone into float32 arrays in memory. The bundle size measures files on disk and excludes runtime dependencies. |
| Intended use | Local routing among familiar intents. The Open-Jev head is an experimental option for short, single-choice questions. |

**Limits.** Routing accuracy measures new utterances from the training catalogs. Transfer to unseen intents and rejection of out-of-scope requests remain unverified. Scores come from softmax and have no fitted temperature calibration. The compact Open-Jev head selected Tuesday when the prompt explicitly said the shop opened Monday. [Experiment journal](JOURNAL.md)

**Provenance.** The Cactus backbone carries the Apache 2.0 license. Banking77 and CLINC150 come from their original dataset repositories. The Open-Jev release marks its generated material CC0 and documents separate terms for upstream wording. [Backbone license](https://huggingface.co/Cactus-Compute/needle3/blob/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/LICENSE) · [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) · [CLINC150](https://github.com/clinc/oos-eval) · [Open-Jev data card](https://huggingface.co/datasets/ZefanCai/Open-Jev)

## Test results

Each compact head was refitted on features from the quantized backbone. Both columns use the same held-out examples.

| Task and candidate set | Test examples | FP16 accuracy | Compact accuracy |
|---|---:|---:|---:|
| [Banking77](models/compact/banking77.npz) · all 77 intents | 3,080 | 81.30% | **81.46%** |
| [CLINC150](models/compact/clinc150.npz) · all 150 in-scope intents | 4,500 | 86.20% | **86.29%** |
| [Open-Jev Choice](models/compact/standardized.npz) · eligible short inputs | 1,060 | 61.98% | **63.21%** |

For Open-Jev, a selection counts as correct when its target probability is tied for highest or is the sole maximum. The [journal](JOURNAL.md) also reports how accuracy changes with prompt length and candidate count.

### Inference speed

These are **warm median latencies for the earlier FP16 decision heads**. Compact-release latency remains unmeasured. Each request ran at batch size one on an Intel Core i9-14900K workstation with an RTX 3080. The routing benchmark cached the fixed catalog’s candidate vectors.

| Paired test sample | Requests | Stock Needle 3 CPU | Decision head CPU | Decision head RTX 3080 |
|---|---:|---:|---:|---:|
| Banking77 | 154 | 219.2 ms | 34.9 ms | 4.6 ms |
| CLINC150 | 300 | 185.7 ms | 84.3 ms | 31.0 ms |
| Open-Jev | 128 | 419.8 ms | 135.1 ms | 6.7 ms |

Stock routing used one native tool per intent. Stock Open-Jev used one enumerated choice tool. The [benchmark report](benchmarks/stock-needle3/README.md) includes paired accuracy, p95 latency, confidence filtering, and per-request predictions.

## Reproduce the compact training runs

After the quickstart, fetch the pinned datasets and train the heads on the local GPU.

```bash
bash scripts/download_intents.sh
bash scripts/download_data.sh
.venv/bin/python -m needle_decision.data
.venv/bin/python -m needle_decision.intent --compact
.venv/bin/python -m needle_decision.standardized --compact
```

Training writes checkpoints and evaluation summaries to `runs/compact/`. The Open-Jev run uses 5,000 eligible training examples and selects the epoch by validation loss. See the [compact release guide](COMPACT.md) for packaging and the [experiment journal](JOURNAL.md) for the original frozen-head baseline, dataset splits, and training decisions.
