<p align="center">
  <img src="docs/images/switchyard.webp" width="100%" alt="A miniature mail sorter uses a compass needle to send an envelope down one of three tracks.">
</p>

<h1 align="center">Needle Decision</h1>

<p align="center"><strong>Give a sentence somewhere to go.</strong><br>
A local model that picks from your list and gives every option a score.</p>

<p align="center">
  <img alt="Backbone: Cactus Needle 3" src="https://img.shields.io/badge/backbone-Needle_3-246862?style=flat-square">
  <img alt="Parameters per decision model: 121.15 million" src="https://img.shields.io/badge/parameters-121.15M-246862?style=flat-square">
  <img alt="Unpacked bundle: 37.97 MB" src="https://img.shields.io/badge/unpacked-37.97_MB-d4613b?style=flat-square">
  <img alt="Runtime: Python and JAX" src="https://img.shields.io/badge/runtime-Python_%2B_JAX-374956?style=flat-square">
</p>

<p align="center"><a href="#try-it-locally"><strong>Try it locally</strong></a> · <a href="#compact-needle-vs-typesafe-jev"><strong>Needle vs Jev</strong></a> · <a href="#test-results">Full test results</a> · <a href="#model-card">Read the model card</a> · <a href="docs/architecture.md">Learn how it works</a></p>

**Model size: 121.15 million parameters per decision model.** Each uses 120,948,784 frozen backbone parameters and 196,608 trained head parameters. The three heads share the backbone.

| Compact release | Size on disk |
|---|---:|
| Quantized backbone | 35.34 MB |
| Backbone + one task head | 36.15–36.18 MB |
| All three heads, backbone, tokenizer, and inference code | **37.97 MB unpacked · 35.84 MB zipped** |

Sizes use decimal MB. JAX expands weights to float32 in memory. The parameter count excludes the stock confidence head, which the decision models skip. [Compact release details](COMPACT.md)

**Experimental 11.75 MB bundle.** The six-layer Needle 3 build includes all three decision heads and has 33.22M parameters per task. On the full test sets it scores 80.55% on Banking77, 86.07% on CLINC150, and 61.79% on eligible Open-Jev Choice. [Try the tiny model and reproduce the size experiment](TINY.md).

## Compact Needle vs TypeSafe Jev

On **2,021 external single-choice cases**, hosted Jev scored **91.79%**, the full-depth Choice head scored **25.88%**, and the six-layer Choice head scored **25.53%**. Jev kept the same answer after reversing the options on 96.73% of cases. [Per-task results and predictions](benchmarks/choice-transfer/jev/README.md)

On **582 paired test requests**, compact Needle answered seven more banking requests correctly. Jev 1.14.0 answered thirteen more assistant requests and sixteen more Open-Jev questions correctly. Local Needle had lower median latency on all three tasks.

| Task | Cases | Needle accuracy | Jev accuracy | Needle median | Jev median |
|---|---:|---:|---:|---:|---:|
| Banking77 · 77 intents | 154 | **77.9%** | 73.4% | 5.1 ms | 75.0 ms |
| CLINC150 · 150 intents | 300 | 86.7% | **91.0%** | 33.9 ms | 83.0 ms |
| Open-Jev Choice | 128 | 60.2% | **72.7%** | 6.8 ms | 75.3 ms |

Needle used task-specific heads on a warmed-up RTX 3080. Jev received the same cases without demonstrations, and its latency includes the HTTPS round trip. [Full benchmark with Brier scores, p95 latency, and per-case records](benchmarks/jev/README.md).

## The missing-card test

Two customers mention a card. One is still waiting for the mail. The other has already paid for lunch twice. Where should their tickets go?

| Message | Needle’s pick | Model score |
|---|---|---:|
| “My card has still not arrived” | `card_arrival` | 99.99% |
| “My card arrived but I have been billed twice for lunch” | `transaction_charged_twice` | 93.31% |

These are two runs of the compact banking head with the same three choices. The third was `lost_or_stolen_card`. Your app gets the winning label and a JSON object with all three probabilities.

The bundle has three heads to play with. **Banking77** routes support tickets across 77 intents. **CLINC150** handles 150 everyday assistant intents, including weather requests. **Open-Jev Choice** lets you write your own question and supply two to eight answers. All three share one copy of Needle 3 and run locally after setup.

## Try it locally

Clone the repo and install the tested Python 3.12 CUDA environment. The three compact heads come with the checkout.

```bash
git clone https://github.com/26medias/needle-decision.git
cd needle-decision
uv venv --python 3.12 .venv
uv pip install 'cactus-compute[train,gpu] @ git+https://github.com/cactus-compute/cactus.git@f16bf49d96925a636cfc296c6512a4cc7f08836f'

mkdir -p checkpoints
base=https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8
curl -fL "$base/needle3.cact" -o checkpoints/needle3.cact
curl -fL "$base/tokenizer/tokenizer.model" -o checkpoints/tokenizer.model
export XLA_PYTHON_CLIENT_PREALLOCATE=false

.venv/bin/python -m needle_decision.route models/compact/banking77.npz \
  'My card has still not arrived' \
  card_arrival transaction_charged_twice lost_or_stolen_card
```

Try the lunch ticket next. Then drop the three labels to let the model choose from all 77. Use `models/compact/clinc150.npz` for general assistant intents. For a portable copy, the [packaging guide](COMPACT.md) builds an offline bundle with the tokenizer, weights, heads, and inference code.

## Test results

Each compact head was refitted on features from the quantized backbone. Both columns use the same held-out examples.

| Task and candidate set | Test examples | FP16 accuracy | Compact accuracy |
|---|---:|---:|---:|
| [Banking77](models/compact/banking77.npz) · all 77 intents | 3,080 | 81.30% | **81.46%** |
| [CLINC150](models/compact/clinc150.npz) · all 150 in-scope intents | 4,500 | 86.20% | **86.29%** |
| [Open-Jev Choice](models/compact/standardized.npz) · eligible short inputs | 1,060 | 61.98% | **63.21%** |

For Open-Jev, a selection counts as correct when its target probability is tied for highest or is the sole maximum. The [journal](JOURNAL.md) also reports how accuracy changes with prompt length and candidate count.

### Inference speed

These are **warm median latencies for the earlier FP16 decision heads**. The [Jev comparison](#compact-needle-vs-typesafe-jev) above reports timings for the compact release. Each request ran at batch size one on an Intel Core i9-14900K workstation with an RTX 3080. The routing benchmark cached the fixed catalog’s candidate vectors.

| Paired test sample | Requests | Stock Needle 3 CPU | Decision head CPU | Decision head RTX 3080 |
|---|---:|---:|---:|---:|
| Banking77 | 154 | 219.2 ms | 34.9 ms | 4.6 ms |
| CLINC150 | 300 | 185.7 ms | 84.3 ms | 31.0 ms |
| Open-Jev | 128 | 419.8 ms | 135.1 ms | 6.7 ms |

Stock routing used one native tool per intent. Stock Open-Jev used one enumerated choice tool. The [benchmark report](benchmarks/stock-needle3/README.md) includes paired accuracy, p95 latency, confidence filtering, and per-request predictions.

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

## Reproduce the compact training runs

After setup, fetch the pinned datasets and train the heads on the local GPU.

```bash
bash scripts/download_intents.sh
bash scripts/download_data.sh
.venv/bin/python -m needle_decision.data
.venv/bin/python -m needle_decision.intent --compact
.venv/bin/python -m needle_decision.standardized --compact
```

Training writes checkpoints and evaluation summaries to `runs/compact/`. The Open-Jev run uses 5,000 eligible training examples and selects the epoch by validation loss. See the [compact release guide](COMPACT.md) for packaging and the [experiment journal](JOURNAL.md) for the original frozen-head baseline, dataset splits, and training decisions.
