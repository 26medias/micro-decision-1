# Needle Decision experiment journal

## Starting point

The original frozen pointer head reached 51.83% validation accuracy on 600 eligible Open-Jev Choice rows. Reversing the options changed 292 selections. Of these 600 rows, 545 came from games. The input limit excluded customer-support examples.

## Intent routing experiment

Before testing, choose Banking77 and the in-scope portion of CLINC150. Both provide human-written utterances, intent labels and official test splits. Score all supplied intents, then report seeded 4-, 8- and 16-option subsets separately. Each subset includes the annotated intent. The full catalog is the primary endpoint for each dataset. Use validation for epoch selection. Report prompt and option token counts using the Needle tokenizer.

Jeff trains a correction to a pretrained answer-letter readout and standardizes training features. Its authors also study position sensitivity. Kev uses a shared pointer scorer conditioned on a question. Sentence-BERT encodes each side independently to allow cached comparisons. These motivate a frozen Needle encoder with pooled token states, training-only normalization and a shared bilinear scorer. Independent candidate encoding makes scores invariant to catalog order and removes the joint prompt length limit. This experiment specializes in intent routing with known label vocabularies. [Jeff paper](https://arxiv.org/abs/2610.17205) · [Kev implementation](https://github.com/jaredpalmer/kev) · [Sentence-BERT paper](https://aclanthology.org/D19-1410/) · [Banking77](https://github.com/PolyAI-LDN/task-specific-datasets/tree/master/banking_data) · [CLINC150](https://github.com/clinc/oos-eval)

### Full-catalog results

Each run used the same frozen Needle 3 checkpoint on the local RTX 3080. Each dataset trained a separate pair of 128-dimensional projections. Mean pooling excludes padding. The scaler uses training utterances and catalog label names. Both projections learned from cross-entropy on the entire catalog. Validation loss selected the epoch. Normalized exact matches with validation or test utterances were removed from training.

| Dataset | Train | Validation | Selected epoch | Official test | Full catalog | Accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Banking77 | 8,996 | 1,000 | 4 | 3,080 | 77 | 81.30% |
| CLINC150 in-scope | 14,995 | 3,000 | 5 | 4,500 | 150 | 86.20% |

Both tasks have familiar intent vocabularies. CLINC excludes out-of-scope requests. These results establish supervised intent routing. General decision reasoning and transfer to unseen intents need separate measurements. At inference the Banking77 checkpoint chose card_arrival for a fresh missing-card request.

### Input size

Each test utterance was scored against its whole catalog and three nested random subsets. Seed 87 selected distractors. Every subset contained the correct label. These are conditional shortlist accuracies. A real retrieval system can also omit the correct label.

| Dataset | 4 options | 8 options | 16 options | Full catalog |
|---|---:|---:|---:|---:|
| Banking77 | 97.73% | 95.62% | 92.99% | 81.30% |
| CLINC150 | 98.78% | 97.69% | 96.31% | 86.20% |

Point-biserial correlations below compare binary correctness with Needle token counts. The full catalog fixes total option length within each dataset. The 8-option subsets allow total option length to vary.

| Dataset | Prompt length, full | Correct option length, full | Total option length, 8 options |
|---|---:|---:|---:|
| banking77 | -0.0382 | -0.0144 | 0.0079 |
| clinc150 | 0.0062 | 0.0807 | 0.032 |

Full-catalog accuracy by prompt-length quartile (token range in parentheses). Equal-sized bins can split tied lengths.

- banking77 79.1% (3–10), 83.5% (10–12), 84.2% (12–16), 78.4% (16–91).
- clinc150 85.9% (1–8), 86.2% (8–10), 85.2% (10–12), 87.6% (12–39).

Option count had the clearest relationship with accuracy in this experiment. Prompt length had little linear association within these short utterances. Option wording and intent difficulty can both affect the label-length correlations. The measurements do not isolate a causal effect of adding words.

Reproduce the runs with the commands in README.md. Each run writes per-example measurements to `runs/<dataset>/test.csv` and the aggregate metrics to `result.json`.

## Open-Jev follow-up

Repeat the original training subset, eligibility limits and validation order. Standardize the query and option features separately with training-only statistics, then train the frozen pointer head for 30 epochs at learning rate 0.0003. Select the lowest validation loss and evaluate the saved head once on eligible official test examples. This experiment changes both the feature scaling and optimization schedule, so it measures their combined effect.

Epoch 30 won validation selection. Accuracy rose from 51.83% to 65.83% on the same 600 validation rows, and Brier score fell from 0.47288 to 0.40373. On 1,060 eligible test rows the new head reached 61.98% and Brier 0.44558. The short-input mixed decision benchmark remains below 70%. No formal OOD evaluation was run.

A fresh two-option smoke test exposed a failure. Given “A blue cube is on the table” and “What color is it?”, the Open-Jev head chose red over blue with 99.16% probability. The head's raw softmax can be confidently wrong on an unfamiliar prompt.

## Stock Needle 3 benchmark

Compared the untouched full-depth native archive with all three trained heads on 582 paired test requests. Stock used an enum selection tool, plus a second evaluation with one tool per intent. The trained heads improved accuracy on all three samples. Their warm CPU and GPU median latencies were lower than the stock native CPU medians. The current JAX weights plus a head occupy about 6.87 times the disk space of the quantized stock archive. See the [paired results, p95 latencies and raw predictions](benchmarks/stock-needle3/README.md).
