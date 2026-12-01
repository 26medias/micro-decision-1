<p align="center">
  <img src="docs/images/switchyard.webp" width="100%" alt="A miniature mail sorter uses a compass needle to send an envelope down one of three tracks.">
</p>

<h1 align="center">Needle Decision</h1>

<p align="center"><strong>Give a sentence somewhere to go.</strong><br>
A local model that picks from your list and gives every option a score.</p>

<p align="center">
  <img alt="Backbone: Cactus Needle 3" src="https://img.shields.io/badge/backbone-Needle_3-246862?style=flat-square">
  <img alt="Parameters per task: 33.22M or 121.15M" src="https://img.shields.io/badge/parameters-33.22M_or_121.15M-246862?style=flat-square">
  <img alt="Unpacked bundles: 11.75 MB or 37.97 MB" src="https://img.shields.io/badge/unpacked-11.75_or_37.97_MB-d4613b?style=flat-square">
  <img alt="Runtime: Python and JAX" src="https://img.shields.io/badge/runtime-Python_%2B_JAX-374956?style=flat-square">
</p>

<p align="center"><a href="#try-it-locally"><strong>Try it locally</strong></a> · <a href="#compact-needle-vs-typesafe-jev"><strong>Needle vs Jev</strong></a> · <a href="#test-results">Full test results</a> · <a href="#model-card">Read the model card</a> · <a href="docs/architecture.md">Learn how it works</a></p>

## Two sizes, three decision heads

Both builds route banking requests, classify assistant intents, or choose one of **two to eight options you supply at runtime**. Each task uses its own head on a shared frozen backbone. The Choice head accepts a state, a question, and the options in up to 256 encoded tokens.

| Local build | Backbone alone | Parameters per task | All three heads, unpacked | ZIP |
|---|---:|---:|---:|---:|
| [Full-depth compact](COMPACT.md) · 20 layers | 35.34 MB | 121,145,392 | **37.97 MB** | 35.84 MB |
| [Tiny](TINY.md) · 6 layers | 9.11 MB | 33,216,552 | **11.75 MB** | 10.95 MB |

The six-layer bundle takes **69% less disk space**. We kept six original transformer blocks, quantized their large matrices to two bits, and refitted each head. Its backbone, Choice head, and tokenizer alone take 10.08 MB. Both Python/JAX runners expand weights to float32 in memory. Sizes use decimal MB and exclude runtime dependencies. [How the architecture works](docs/architecture.md) · [Depth sweep and compression recipe](TINY.md)

## Compact Needle vs TypeSafe Jev

### Choosing from new options

We tested the frozen Choice heads, the original Cactus Needle 3, and hosted Jev 1.14.0 on **2,021 external decisions**. Every model saw the same candidates in the same order. Each case then ran a second time with the options reversed.

| Task | Cases | Full-depth Choice | Six-layer Choice | Stock Needle, generic choice | Jev |
|---|---:|---:|---:|---:|---:|
| BFCL · select a function | 200 | 43.00% | 42.50% | 1.00% | 100.00% |
| COPA · choose a cause or effect | 100 | 52.00% | 54.00% | 11.00% | 100.00% |
| OpenBookQA · answer with a supporting fact | 500 | 26.00% | 28.40% | 8.60% | 97.40% |
| CommonsenseQA · everyday knowledge | 1,221 | 20.88% | 19.25% | 1.39% | 87.47% |
| **All cases** | **2,021** | **25.88%** | **25.53%** | **3.61%** | **91.79%** |

Reversing the options preserved the selected answer on **24.79%** of cases for full-depth Choice, **30.53%** (617 of 2,021) for six-layer Choice, and **96.73%** for Jev. The two local Choice heads can accept new options, but both were sensitive to their order and performed close to chance on these splits. [Paired predictions and baselines](benchmarks/choice-transfer/README.md) · [Hosted Jev protocol and results](benchmarks/choice-transfer/jev/README.md)

**Original Needle performed much better with native tools.** The stock generic run offered one tool that accepts a letter, counted valid suppressed proposals, and scored missing or invalid choices as misses. Given BFCL's actual function schemas, stock Needle proposed the correct function on **187/200** requests (93.5%) and released **177/200** correct calls (88.5%) by default. The test scored function identity only. [Stock benchmark and per-case outputs](benchmarks/choice-transfer/stock/README.md)

### Familiar tasks and latency

This benchmark compares **our 20-layer Needle Decision model (37.97 MB bundle)** with hosted **TypeSafe Jev 1.14.0**. On 582 paired test requests, Needle Decision answered seven more banking requests correctly. Jev 1.14.0 answered thirteen more assistant requests and sixteen more Open-Jev questions correctly. Local Needle Decision had lower median latency on all three tasks.

| Task | Cases | Needle Decision accuracy | Jev accuracy | Needle Decision median latency | Jev median latency |
|---|---:|---:|---:|---:|---:|
| Banking77 · 77 intents | 154 | **77.9%** | 73.4% | 5.1 ms | 75.0 ms |
| CLINC150 · 150 intents | 300 | 86.7% | **91.0%** | 33.9 ms | 83.0 ms |
| Open-Jev Choice | 128 | 60.2% | **72.7%** | 6.8 ms | 75.3 ms |

Needle Decision ran the trained head for each task on a warmed-up RTX 3080. Jev received the same cases without demonstrations, and its latency includes the HTTPS round trip. [Full benchmark with Brier scores, p95 latency, and per-case records](benchmarks/jev/README.md).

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

For a decision over your own options, try the six-layer Choice head included in the checkout:

```bash
.venv/bin/python -m needle_decision.predict --head models/tiny/standardized.npz \
  'The shop opens Monday.' 'Which day does it open?' Monday Tuesday
```

Use `models/compact/standardized.npz` for the full-depth build. Both return the selected option and a probability for each candidate.

## Test results

Each quantized build has heads fitted on its own frozen features. All three columns use the same held-out examples from the task families used in training.

| Task and candidate set | Test examples | FP16 accuracy | Full-depth compact | Six-layer |
|---|---:|---:|---:|---:|
| [Banking77](models/compact/banking77.npz) · all 77 intents | 3,080 | 81.30% | **81.46%** | 80.55% |
| [CLINC150](models/compact/clinc150.npz) · all 150 in-scope intents | 4,500 | 86.20% | **86.29%** | 86.07% |
| [Open-Jev Choice](models/compact/standardized.npz) · eligible short inputs | 1,060 | 61.98% | **63.21%** | 61.79% |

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

| Property | Full-depth and six-layer builds |
|---|---|
| Backbone | The 20-layer build uses 120,948,784 frozen backbone parameters. The six-layer build retains 33,019,944. Each build shares its backbone across three heads. |
| Trainable weights | Two 768 × 128 projections per head, totaling 196,608 learned parameters. The backbone stays frozen. |
| Intent routing | Banking77 and CLINC150 each have a supervised head. It encodes the request and intent names independently, pools their token states, and scores each pair by scaled dot product. |
| General choice | The Open-Jev head reads the state, question, and options together. It compares each option’s hidden state with the final decision marker. It accepts 2–8 options and up to 256 encoded tokens. |
| Runtime | Python and JAX. The loader expands the quantized backbone into float32 arrays in memory. The bundle size measures files on disk and excludes runtime dependencies. |
| Intended use | Local routing among familiar intents. The Open-Jev head is an experimental option for short, single-choice questions. |

**Limits.** Routing accuracy measures new utterances from the training catalogs. Transfer to unseen intents and rejection of out-of-scope requests remain unverified. Scores come from softmax and have no fitted temperature calibration. The compact Open-Jev head selected Tuesday when the prompt explicitly said the shop opened Monday. [Experiment journal](JOURNAL.md)

**Provenance.** The Cactus backbone carries the Apache 2.0 license. Banking77 and CLINC150 come from their original dataset repositories. The Open-Jev release marks its generated material CC0 and documents separate terms for upstream wording. [Backbone license](https://huggingface.co/Cactus-Compute/needle3/blob/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/LICENSE) · [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) · [CLINC150](https://github.com/clinc/oos-eval) · [Open-Jev data card](https://huggingface.co/datasets/ZefanCai/Open-Jev)

## Small-board experiments

The standalone **680,182-byte Banking77 student** reached 89.51% on the official banking test. A student of the same size trained on labels alone reached 89.94%. Both have a fixed vocabulary of 77 banking intents. The portable C scorer reproduced all 3,080 distilled-student predictions on the host and cross-compiled for ESP32-S3. [Student weights, C runner and training recipe](benchmarks/distillation/README.md)

The tested ESP32-S3 had 4 MiB flash and 2 MiB PSRAM. Even the smallest two-layer Needle export needed 6,878,464 bytes before a head or tokenizer. The RP2040 probe identified the chip, but USB permissions prevented a physical flash-size reading. Neither board has a verified on-device run of the generic model. [Hardware trial and experiment journal](JOURNAL.md)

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
