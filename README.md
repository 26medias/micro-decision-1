<p align="center">
  <img src="docs/images/switchyard.webp" width="100%" alt="A miniature mail sorter uses a compass needle to send an envelope down one of three tracks.">
</p>

<h1 align="center">micro-decision-1</h1>

<p align="center">
  <b>Give a sentence somewhere to go.</b><br>
  A micro decision model that runs on your machine. It reads a message, picks from <i>your</i> list, and scores every option.<br>
  No API key. No prompt. No parsing. About 5 ms a decision.
</p>

<p align="center">
  <img alt="Runs locally" src="https://img.shields.io/badge/runs-100%25_local-246862?style=flat-square">
  <img alt="Median latency: 5.1 ms" src="https://img.shields.io/badge/median_latency-5.1_ms-d4613b?style=flat-square">
  <img alt="Bundle size: 11.75 MB or 37.97 MB" src="https://img.shields.io/badge/bundle-11.75_or_37.97_MB-246862?style=flat-square">
  <img alt="Trained weights per task: 196,608" src="https://img.shields.io/badge/trained_weights-196%2C608_per_task-374956?style=flat-square">
  <img alt="Backbone: Cactus Needle 3" src="https://img.shields.io/badge/backbone-Cactus_Needle_3-374956?style=flat-square">
</p>

<p align="center">
  <a href="#try-it-locally"><b>Try it in a minute</b></a> ·
  <a href="#see-it-decide">See it decide</a> ·
  <a href="#the-numbers">The numbers</a> ·
  <a href="#pick-your-size">Pick your size</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#where-it-struggles">Where it struggles</a> ·
  <a href="#model-card">Model card</a>
</p>

---

## Stop calling a giant model to pick from a list

Most apps that "use AI" make the same small decision again and again: *which queue, which tool, which intent, which of these four?* A large hosted model is a slow and expensive way to answer that. micro-decision-1 answers it on your own machine, in a few milliseconds.

<table align="center">
  <tr>
    <td align="center"><h3>5.1 ms</h3>median for a 77-way decision<br>full-depth build, RTX 3080</td>
    <td align="center"><h3>11.75 MB</h3>the six-layer build:<br>backbone and three heads</td>
    <td align="center"><h3>77.9% vs 73.4%</h3>full-depth build against a hosted<br>decision API, 154 banking requests</td>
    <td align="center"><h3>0</h3>API keys, prompts<br>and output parsers</td>
  </tr>
</table>

- **It stays on your machine.** No request leaves the building. No key, no rate limit, no bill for each call.
- **It is fast enough to forget about.** 5.1 ms median on a GPU for a 77-way banking decision. The hosted model we compared needed 75 ms.
- **It is small.** Three ready-made decision heads and their backbone fit in **11.75 MB**. A banking-only version fits in **680 KB** and runs as C99.
- **It answers with a choice, not prose.** The output is always one of your options. There is nothing to parse and nothing to hallucinate.
- **It shows its work.** Every option gets a score, and the benchmarks here ship with their per-case predictions.
- **It is cheap to teach.** The backbone stays frozen. A new task trains two small matrices: 196,608 weights.

## See it decide

Two customers mention a card. One is still waiting for the mail. The other has already paid for lunch twice. A keyword filter sends both to the same queue. micro-decision-1 does not.

```console
$ python -m micro_decision.route models/compact/banking77.npz \
    'My card arrived but I have been billed twice for lunch' \
    card_arrival transaction_charged_twice lost_or_stolen_card

{"choice": "transaction_charged_twice",
 "probabilities": {"card_arrival": 0.0632,
                   "transaction_charged_twice": 0.9323,
                   "lost_or_stolen_card": 0.0045}}
```

| Message | The pick | Score |
|---|---|---:|
| "My card has still not arrived" | `card_arrival` | 99.99% |
| "My card arrived but I have been billed twice for lunch" | `transaction_charged_twice` | 93.23% |
| "Someone took my wallet on the train" | `lost_or_stolen_card` | >99.99% |

Same model, same three options, three different answers. Your code gets the winner **and** a probability for each option, as plain JSON. Set a threshold, send the unsure ones to a human, log the rest.

## The numbers

On 154 paired banking requests with all 77 intents on the table, local micro-decision-1 was **more accurate than a hosted decision API and about 15× faster**.

| Task | Cases | micro-decision-1 | Hosted Jev 1.14.0 | micro-decision-1 latency | Jev latency |
|---|---:|---:|---:|---:|---:|
| Banking77 · 77 intents | 154 | **77.9%** | 73.4% | **5.1 ms** | 75.0 ms |
| CLINC150 · 150 intents | 300 | 86.7% | **91.0%** | **33.9 ms** | 83.0 ms |
| Open-Jev Choice | 128 | 60.2% | **72.7%** | **6.8 ms** | 75.3 ms |

The fine print, because you should ask for it: micro-decision-1 ran its trained head for each task on a warmed-up RTX 3080 with the catalog vectors cached. [TypeSafe Jev](https://docs.typesafe.ai/primitives/choice) got the same cases with no demonstrations and no task training, and its latency includes the HTTPS round trip. Jev is a general model. micro-decision-1 is a specialist that you run yourself. [Full benchmark with Brier scores, p95 latency, and per-case records](benchmarks/jev/README.md)

On the complete official test sets:

| Task and candidate set | Test examples | FP16 backbone | Full-depth · 37.97 MB | Six-layer · 11.75 MB |
|---|---:|---:|---:|---:|
| [Banking77](models/compact/banking77.npz) · all 77 intents | 3,080 | 81.30% | **81.46%** | 80.55% |
| [CLINC150](models/compact/clinc150.npz) · all 150 in-scope intents | 4,500 | 86.20% | **86.29%** | 86.07% |
| [Open-Jev Choice](models/compact/standardized.npz) · eligible short inputs | 1,060 | 61.98% | **63.21%** | 61.79% |

The six-layer build takes **69% less disk** and gives up less than one point on the two routing tasks. Give the router a shortlist and it gets sharper: with four candidates that include the right one, the FP16-backed Banking77 head reached **97.73%** on the same test utterances.

## Try it locally

The six-layer build comes with the checkout. Clone, install, decide.

```bash
git clone https://github.com/26medias/micro-decision-1.git
cd micro-decision-1
uv venv --python 3.12 .venv
uv pip install 'cactus-compute[train,gpu] @ git+https://github.com/cactus-compute/cactus.git@f16bf49d96925a636cfc296c6512a4cc7f08836f'
export XLA_PYTHON_CLIENT_PREALLOCATE=false

.venv/bin/python -m micro_decision.route models/tiny/banking77.npz \
  'My card arrived but I have been billed twice for lunch' \
  card_arrival transaction_charged_twice lost_or_stolen_card
```

Cactus fetches its tokenizer on the first run. No GPU? Put `JAX_PLATFORMS=cpu` in front of the command.

**Now play with it.**

```bash
# Drop the labels: the model chooses from all 77 banking intents
.venv/bin/python -m micro_decision.route models/tiny/banking77.npz 'My card has still not arrived'

# Everyday assistant intents: 150 of them
.venv/bin/python -m micro_decision.route models/tiny/clinc150.npz 'Will it rain tomorrow?'
.venv/bin/python -m micro_decision.route models/tiny/clinc150.npz 'wake me up at 6 tomorrow' alarm weather play_music timer

# Your own question and your own answers (2 to 8 options)
.venv/bin/python -m micro_decision.predict --head models/tiny/standardized.npz \
  'The shop opens Monday.' 'Which day does it open?' Monday Tuesday
```

**Want the full-depth build?** Download the pinned Needle 3 archive one time, then use `models/compact/` in place of `models/tiny/`.

```bash
mkdir -p checkpoints
base=https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8
curl -fL "$base/needle3.cact" -o checkpoints/needle3.cact
curl -fL "$base/tokenizer/tokenizer.model" -o checkpoints/tokenizer.model

.venv/bin/python -m micro_decision.route models/compact/banking77.npz \
  'My card has still not arrived' \
  card_arrival transaction_charged_twice lost_or_stolen_card
```

**Only have NumPy?** The 680 KB banking student needs nothing else, and no GPU.

```console
$ python -m micro_decision.student 'Why was my transfer declined?'
declined_transfer
```

For a copy you can hand to someone, the [packaging guide](COMPACT.md) builds an offline bundle with the tokenizer, weights, heads, and inference code.

## Pick your size

| Build | What is inside | Size on disk | Banking77 test | Use it when |
|---|---|---:|---:|---|
| [**Full-depth**](COMPACT.md) | 20 layers · 121,145,392 parameters per task · 3 heads | 37.97 MB | 81.46% | You want the best routing scores |
| [**Six-layer**](TINY.md) | 6 layers · 33,216,552 parameters per task · 3 heads | **11.75 MB** | 80.55% | You want a small download and near-equal routing |
| [**Banking student**](benchmarks/distillation/README.md) | Hashed n-grams and one int8 linear layer · fixed 77 labels | **680 KB** | 89.51% | You route banking text on a very small device |

Each bundle carries three heads on one shared, frozen backbone:

- **Banking77** routes support tickets across 77 banking intents.
- **CLINC150** handles 150 everyday assistant intents, from weather to alarms.
- **Open-Jev Choice** takes a state, a question, and two to eight options that you write at runtime, in up to 256 encoded tokens. This head is experimental: read [where it struggles](#where-it-struggles) first.

Sizes use decimal MB and exclude Python, JAX, and CUDA. The Python/JAX runners expand weights to float32 in memory. For the six-layer build we kept six original transformer blocks, quantized their large matrices to two bits, and refitted each head. [Depth sweep and compression recipe](TINY.md)

## How it works

A big pretrained network does the reading. A very small trained head does the deciding.

```mermaid
flowchart LR
    A["Customer message"] --> B["Frozen Needle 3"]
    C["Your option names"] --> B
    B --> D["One 768-number vector<br>for the message"]
    B --> E["One 768-number vector<br>for each option"]
    D --> F["Trained head<br>2 × (768 × 128) weights"]
    E --> F
    F --> G["Softmax over<br>your options"]
    G --> H["Winner and a score<br>for every option"]
```

The message and each option name pass through the same frozen backbone. The head projects both sides to 128 numbers and scores each pair with a dot product. Because the backbone never changes, three heads share one copy of it, a fixed catalog can be encoded once and cached, and a new head trains on cached features.

The Choice head works differently: it reads the state, the question, and all options in one pass, so that "Monday" can mean something different when the question changes.

[**Read the illustrated architecture guide**](docs/architecture.md), with a worked example, the training loop, and an experiment where you predict the model's output before you run it.

## Speed

Warm median latency at batch size one, on an Intel Core i9-14900K workstation with an RTX 3080. These timings are from the earlier FP16 decision heads. The [comparison with Jev](#the-numbers) reports the compact release.

| Paired test sample | Requests | Stock Needle 3 CPU | Decision head CPU | Decision head RTX 3080 |
|---|---:|---:|---:|---:|
| Banking77 | 154 | 219.2 ms | 34.9 ms | **4.6 ms** |
| CLINC150 | 300 | 185.7 ms | 84.3 ms | **31.0 ms** |
| Open-Jev | 128 | 419.8 ms | 135.1 ms | **6.7 ms** |

A decision head on CPU is **2 to 6 times faster** than stock Needle 3 generating a tool call on the same CPU. Stock routing used one native tool for each intent. Stock Open-Jev used one enumerated choice tool. The routing benchmark cached the fixed catalog's candidate vectors. [Benchmark report with paired accuracy, p95 latency, confidence filtering, and per-request predictions](benchmarks/stock-needle3/README.md)

## Where it struggles

We publish the results that do not flatter us, too. Know these before you build on it.

**Routing over a familiar catalog is the strong suit. Open-ended choice is not there yet.** We tested the frozen Choice heads, the original Cactus Needle 3, and hosted Jev 1.14.0 on **2,021 external decisions** that no head was trained for. Every model saw the same candidates in the same order.

| Task | Cases | Full-depth Choice | Six-layer Choice | Stock Needle, generic choice | Jev |
|---|---:|---:|---:|---:|---:|
| BFCL · select a function | 200 | 43.00% | 42.50% | 1.00% | 100.00% |
| COPA · choose a cause or effect | 100 | 52.00% | 54.00% | 11.00% | 100.00% |
| OpenBookQA · answer with a supporting fact | 500 | 26.00% | 28.40% | 8.60% | 97.40% |
| CommonsenseQA · everyday knowledge | 1,221 | 20.88% | 19.25% | 1.39% | 87.47% |
| **All cases** | **2,021** | **25.88%** | **25.53%** | **3.61%** | **91.79%** |

- **The Choice heads are close to chance on new task families.** They accept new options, but they did not learn general reasoning from 5,000 training examples.
- **Option order matters to the Choice heads.** Each case ran a second time with the options reversed. The selected answer stayed the same on 24.79% of cases for full-depth Choice, 30.53% for six-layer Choice, and 96.73% for Jev. The two routing heads score each option independently and do not have this problem.
- **One small example shows it.** Told that "The shop opens Monday", the six-layer Choice head picks Monday (about 89%). The full-depth head picks Tuesday.
- **Scores are not calibrated.** They come from a softmax with no fitted temperature. A shortlist that omits the right answer still produces a confident winner.
- **Unseen intents and out-of-scope requests remain unverified.** Routing accuracy measures new utterances for the labels the heads were trained on.

One more result worth knowing: **stock Needle 3 is much better with its native tools** than with a generic lettered choice. Given BFCL's real function schemas, it proposed the correct function on **187/200** requests (93.5%) and released **177/200** correct calls (88.5%) by default. That test scored function identity only.

[Paired predictions and baselines](benchmarks/choice-transfer/README.md) · [Hosted Jev protocol and results](benchmarks/choice-transfer/jev/README.md) · [Stock benchmark and per-case outputs](benchmarks/choice-transfer/stock/README.md)

## Model card

| Property | Full-depth and six-layer builds |
|---|---|
| Backbone | The 20-layer build uses 120,948,784 frozen backbone parameters. The six-layer build retains 33,019,944. Each build shares its backbone across three heads. |
| Trainable weights | Two 768 × 128 projections per head, totaling 196,608 learned parameters. The backbone stays frozen. |
| Intent routing | Banking77 and CLINC150 each have a supervised head. It encodes the request and intent names independently, pools their token states, and scores each pair by scaled dot product. |
| General choice | The Open-Jev head reads the state, question, and options together. It compares each option's hidden state with the final decision marker. It accepts 2–8 options and up to 256 encoded tokens. |
| Runtime | Python and JAX. The loader expands the quantized backbone into float32 arrays in memory. The bundle size measures files on disk and excludes runtime dependencies. |
| Sizes | Full-depth: 35.34 MB backbone, 37.97 MB unpacked with all three heads, 35.84 MB zipped. Six-layer: 9.11 MB backbone, 11.75 MB unpacked, 10.95 MB zipped. |
| Intended use | Local routing among familiar intents. The Open-Jev head is an experimental option for short, single-choice questions. |

For Open-Jev, a selection counts as correct when its target probability is tied for highest or is the sole maximum. The [journal](JOURNAL.md) also reports how accuracy changes with prompt length and candidate count.

**Provenance.** The Cactus backbone carries the Apache 2.0 license. Banking77 and CLINC150 come from their original dataset repositories. The Open-Jev release marks its generated material CC0 and documents separate terms for upstream wording. [Backbone license](https://huggingface.co/Cactus-Compute/needle3/blob/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/LICENSE) · [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) · [CLINC150](https://github.com/clinc/oos-eval) · [Open-Jev data card](https://huggingface.co/datasets/ZefanCai/Open-Jev)

## Small boards

How small can a banking router get? The standalone **680,182-byte Banking77 student** reached **89.51%** on the official banking test. A student of the same size trained on labels alone reached 89.94%, so the teacher did not help here. Both have a fixed vocabulary of 77 banking intents. The portable C99 scorer reproduced all 3,080 student predictions on the host and cross-compiled for ESP32-S3. [Student weights, C runner and training recipe](benchmarks/distillation/README.md)

The generic model is not on a microcontroller yet. The tested ESP32-S3 had 4 MiB flash and 2 MiB PSRAM, and even the smallest two-layer Needle export needed 6,878,464 bytes before a head or tokenizer. The RP2040 probe identified the chip, but USB permissions prevented a physical flash-size reading. Neither board has a verified on-device run of the generic model. [Hardware trial and experiment journal](JOURNAL.md)

## Train your own heads

After setup, fetch the pinned datasets and train the full-depth heads on a local GPU. The backbone stays frozen, so training runs on cached features.

```bash
bash scripts/download_intents.sh
bash scripts/download_data.sh
.venv/bin/python -m micro_decision.data
.venv/bin/python -m micro_decision.intent --compact
.venv/bin/python -m micro_decision.standardized --compact
```

Training writes checkpoints and evaluation summaries to `runs/compact/`. The Open-Jev run uses 5,000 eligible training examples and selects the epoch by validation loss. See the [compact release guide](COMPACT.md) for packaging, the [six-layer guide](TINY.md) for the small build, and the [experiment journal](JOURNAL.md) for the original frozen-head baseline, dataset splits, and training decisions.

## Go deeper

| Read this | To learn |
|---|---|
| [Architecture guide](docs/architecture.md) | How a sentence becomes a choice, with diagrams and the math |
| [Compact release](COMPACT.md) | How to package the 37.97 MB full-depth bundle |
| [Six-layer build](TINY.md) | How six layers and two-bit weights fit under 14 MB |
| [micro-decision-1 vs Jev](benchmarks/jev/README.md) | The paired benchmark on familiar tasks |
| [Choice transfer](benchmarks/choice-transfer/README.md) | The 2,021 external decisions, case by case |
| [Stock Needle 3 comparison](benchmarks/stock-needle3/README.md) | Accuracy and latency against the original model |
| [Distillation](benchmarks/distillation/README.md) | The 680 KB student and its C99 runner |
| [Experiment journal](JOURNAL.md) | Each experiment, its result, and the decision that followed |

---

<p align="center">
  A decision model does not write text: it picks one of your options and scores each one.<br>
  Built on <a href="https://huggingface.co/Cactus-Compute/needle3">Cactus Needle 3</a>.<br>
  <b>If micro-decision-1 routed your sentence to the right place, give the repository a star.</b>
</p>
