# How Needle Decision turns a sentence into a choice

“My card arrived but I have been billed twice for lunch.” Both *card* and *arrived* sound like `card_arrival`. Yet the compact banking model chose `transaction_charged_twice` with a score of 93.31% when given those two options and `lost_or_stolen_card`. How can a model learn that distinction with less than a megabyte of task-specific weights? [Run the example](../README.md#the-missing-card-test)

The work is split between a **backbone** and a **head**. The backbone is the pretrained, 20-layer Needle 3 network. It supplies a *hidden state*, a vector of 768 numbers, for each input token. In a causal network each token can incorporate evidence from earlier tokens. The hidden state for “twice” can therefore depend on “billed”. The head learns how to combine these features to score the available choices. We can inspect the scores and test their behavior. We cannot infer from this example which particular words or coordinates caused the decision.

## Follow the lunch ticket through the router

Banking77 and CLINC150 use the same architecture with separately trained heads. Each string passes through the same frozen Needle backbone. The two branches below show two uses of that one set of weights.

```mermaid
flowchart TD
    A["Customer message"] --> B["Needle 3 · one state per token"]
    C["Each candidate name, with spaces for underscores"] --> D["Same Needle 3 weights"]
    B --> E["Mean of real token states · 768 numbers"]
    D --> F["One 768-number mean per candidate"]
    E --> G["Standardize message features, then project to 128"]
    F --> H["Standardize label features, then project to 128"]
    G --> I["One scaled dot product per candidate"]
    H --> I
    I --> J["Softmax across the supplied candidates"]
    J --> K["Winning label and all probabilities"]
```

**Pooling** converts a variable-length sentence into a fixed-size vector. The router averages the final-layer states for the actual tokens. It excludes padding so that the same short message has the same mathematical representation when batched with longer messages. Although the average discards token positions, each state already carries context. Averaging the final states is therefore different from averaging isolated dictionary entries. [Encoder and pooling implementation](../needle_decision/intent.py)

**Standardization** gives each coordinate a useful scale. For every message coordinate, subtract its training-set mean and divide by its training-set standard deviation, with a minimum divisor of $10^{-6}$. Do this separately for the catalog of label vectors. A short label such as “card arrival” can have quite different feature statistics from a sentence. Both sets of statistics travel with the head. A request containing just three labels still uses the saved catalog statistics. [Training](../needle_decision/intent.py) · [Inference](../needle_decision/route.py)

**Projection** is where supervision enters. Let $x$ be the standardized message vector and $u_i$ the standardized vector of option $i$. Two learned matrices produce a *query* and a *key*. Here those terms simply mean the vector asking for a match and the vector being matched.

$$
q=xW_q,\qquad k_i=u_iW_k,\qquad s_i=\frac{q\cdot k_i}{\sqrt{128}}
$$

Each matrix maps 768 coordinates to 128, so one head learns $2\times768\times128=196{,}608$ weights. The dot product adds up agreement across the learned coordinates. Scaling by the square root of the width helps control how large those sums become before softmax. Separate matrices let the head learn an asymmetric relationship: a customer describes a problem in ordinary language, while the catalog names it in a few words. Looking at the formula another way, the head learns a compatibility matrix $W_qW_k^T$ of rank at most 128. The pretrained backbone supplies the richer nonlinear text features.

**Softmax** turns the raw scores, or *logits*, into probabilities that sum to one across the supplied options. For a small worked example, logits of 2, 1 and 0 give probabilities of roughly 67%, 24% and 9%. Remove the third option and the first two become 73% and 27%. Their raw scores stayed the same. This is why a model score always belongs to a particular candidate list. It also explains why a shortlist that omits the right answer can still produce a confident winner.

## How the head learns what “billed twice” means

```mermaid
flowchart LR
    A["Labeled training utterances and catalog"] --> B["Frozen Needle 3"]
    B --> C["Cached pooled features"]
    C --> D["Score the entire catalog with the head"]
    D --> E["Cross-entropy with the labeled intent"]
    E --> F["Update the two projection matrices"]
    F --> D
    F --> G["Save the epoch with lowest validation loss"]
```

Suppose the training label is `transaction_charged_twice` and the head assigns it probability 0.10. Its loss on that example is $-\ln(0.10)\approx2.30$. Raising the probability to 0.80 lowers the loss to about 0.22. For a candidate with predicted probability $p_i$ and target $y_i$, the gradient of this loss with respect to its logit is $p_i-y_i$. An over-scored wrong label gets a positive gradient, so gradient descent pushes its score down. This feedback teaches the projections which distinctions matter across many examples.

Freezing the backbone makes its outputs reusable. The intent trainer encodes the utterances once and can run 40 head-training epochs over the cached features. It fits message normalization on training utterances only, updates the head from training labels, and uses validation loss to choose the checkpoint. At serving time the same independence lets a resident service cache a fixed catalog's vectors. The one-shot CLI also accepts fresh lists and computes their vectors on demand. [Trainer](../needle_decision/intent.py) · [Serving benchmark methodology](../benchmarks/stock-needle3/README.md)

## Why the general Choice head reads the options together

Consider the option “Monday”. Its relevance depends on the state and on whether the question asks when a shop *opens* or *closes*. For Open-Jev we let the candidate representation itself depend on the question. The head points to positions in one combined sequence.

```mermaid
flowchart TD
    A["State → question → first option and END → second option and END → DECIDE"] --> B["One causal pass through Needle 3"]
    B --> C["State at the end of each END marker"]
    B --> D["State at the end of the final DECIDE marker"]
    C --> E["Standardize and project each option to a key"]
    D --> F["Standardize and project the decision to a query"]
    E --> G["Score candidates and mask unused slots"]
    F --> G
    G --> H["Softmax over real options"]
```

The brackets in `[END]` and `[DECIDE]` are literal input text. The encoder records the **last token position** of each marker, so it also works when the existing tokenizer splits a marker into pieces. The last decision state can attend to all options. An early option state can see the state and question, plus only the options preceding it. That asymmetry makes order sensitivity possible. In the first frozen-head experiment, reversing the list changed 292 of 600 validation selections. The two-tower router scores every candidate independently, so reordering its list merely reorders the logits, apart from numerical effects and tie handling. [Choice serialization and extraction](../needle_decision/train.py) · [Experiment journal](../JOURNAL.md)

Open-Jev supplies a target distribution for each row. If two candidates each receive half the target mass, soft-target cross-entropy rewards allocating probability to both. The loader shuffles options and their targets together. The trainer excludes padded slots before softmax and uses separate training statistics for the decision state and real option states. Accuracy credits a selection tied for the highest target probability. This measures a different skill from assigning a support ticket to one known department. [Data loader](../needle_decision/data.py) · [Standardized pointer-head trainer](../needle_decision/standardized.py)

## How three models fit in 38 MB

The large object is the backbone, and all three heads can share it. The original JAX path loads a 242,047,978-byte FP16 training checkpoint. The compact path starts with Cactus’s 35,335,380-byte full-depth archive. Quantization represents groups of weights with compact codes and scales. The loader decodes them, restores Needle’s tensor layout, and runs the backbone in JAX. We refit the heads and their normalization statistics on features from those decoded weights because quantization changes the feature values. [Backbone loader](../needle_decision/backbone.py)

The resulting bundle totals **37,971,111 bytes unpacked**, including the tokenizer, three heads and inference code. That figure is a disk measurement. The loader expands weights into float32 arrays in memory. The published latency measurements used the earlier FP16-backed decision heads. Compact inference latency remains a separate measurement. [Packaging guide](../COMPACT.md) · [Latency results](../benchmarks/stock-needle3/README.md)

## Where the explanation meets the evidence

| Question | What the experiments showed |
|---|---|
| Can a small head read useful intent features from frozen Needle? | The compact heads reached **81.46%** on all 77 Banking77 intents and **86.29%** on all 150 in-scope CLINC150 intents. Both used familiar label catalogs and held-out utterances. |
| Does candidate count matter? | On the same Banking77 test utterances, the FP16-backed head scored **97.73%** with four options and **81.30%** with 77. Each sampled shortlist included the correct label. More candidates give plausible rivals more chances to outrank it. |
| How much did standardization help? | Open-Jev validation accuracy rose from **51.83% to 65.83%** when we changed standardization **and** the optimization schedule. We would need a controlled ablation to assign the gain to either change alone. |
| Does a high score imply reliable reasoning? | The compact Open-Jev head reached **63.21%** on 1,060 eligible test rows. In a fresh example it chose Tuesday after reading that the shop opened Monday. Softmax measures relative preference among options. Calibration on unfamiliar tasks is still unverified. |

[Full journal and split definitions](../JOURNAL.md) · [Compact test results](../COMPACT.md)

## Try to predict the prediction

After the [quickstart](../README.md#try-it-locally), run the lunch ticket twice. Before the second run, predict which quantities should change when you remove one distractor.

```bash
model=models/compact/banking77.npz
message='My card arrived but I have been billed twice for lunch'
.venv/bin/python -m needle_decision.route "$model" "$message" \
  card_arrival transaction_charged_twice lost_or_stolen_card
.venv/bin/python -m needle_decision.route "$model" "$message" \
  card_arrival transaction_charged_twice
```

The two remaining options keep their ordering. Their probabilities grow because they now share the mass previously assigned to the third candidate. For a second experiment, run the first command with the three labels in reverse order. Match the results **by label**. Each probability should agree up to numerical precision. You can now predict the router’s behavior from its architecture before running it.
