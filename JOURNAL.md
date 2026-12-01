# micro-decision-1 experiment journal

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

## Compact weights

Target a 50,000,000-byte unpacked model budget. Reuse the original full-depth 35,335,380-byte Needle 3 archive and decode its quantized tensors with the pinned upstream reader. Convert native tensor layouts back to the JAX stack in memory. Refit all three heads on the resulting frozen features using the previous training and validation procedure. Quantization can change those features, particularly their training-set normalization statistics.

The loader restored every expected backbone tensor with the same shape as the FP16 reference. It skips the stock confidence head, which the trained decision heads do not use. The bundle includes a local tokenizer. A packaging check rejects bundles over the decimal size limit. JAX still expands the weights in memory.

The final ZIP is 35,841,747 bytes. Its extracted files total 37,971,111 bytes. Banking77 reached 81.46% on 3,080 held-out examples, CLINC150 reached 86.29% on 4,500, and Open-Jev reached 63.21% on 1,060. The corresponding FP16 results were 81.30%, 86.20% and 61.98%.

All three normal inference commands loaded from a clean extracted bundle with the Hugging Face Hub offline and no FP16 checkpoint. Banking77 returned card_arrival from 77 options, and CLINC150 returned weather from 150. The Open-Jev head produced a valid distribution but chose Tuesday for a shop explicitly opening Monday.

## Hosted Jev comparison

Both engines completed all 582 paired cases. See [accuracy, Brier score, latency and per-case records](benchmarks/jev/README.md).

## 2026-12-01 · Needle 3 under 14 MB

Fetched the Better Stack transcript with content-gen-mcp. The presenter runs the published Needle 2 model and describes quantization-aware training at two bits. We tested a different route available from our Needle 3 checkpoint: post-training CQ2 on matrices, Cactus depth rungs, and fitting new decision heads against the decoded weights. [Video at 3:52](https://www.youtube.com/watch?v=M24yg6ZM7-I&t=232s)

A full-depth two-bit export still took 33.25 MB. With an 11.30 MB backbone allowance, the first rung that fit had six layers. Moving from seven to six dropped one n-gram embedding site and saved 4.64 MB. We chose depth on size alone, then used validation loss to choose each head's training epoch.

The bundle measured 11.75 MB unpacked, down 69.1% from the 37.97 MB compact release. Across the same official splits, accuracy fell by 0.91 percentage points on Banking77, 0.22 on CLINC150 and 1.42 on eligible Open-Jev Choice. From a clean extraction with Hugging Face offline, the packaged heads selected card_arrival from 77 labels, weather from 150, and Monday from two choices. We tested the Python/JAX runner on the RTX 3080. [Build, evaluation and reproduction guide](TINY.md)

## 2026-12-01 · Bare ESP32-S3 USB test

The ROM responded to `esptool --port /dev/ttyACM0 flash-id` over native USB Serial/JTAG. It identified an ESP32-S3 revision 0.2 with 4 MiB flash (4,194,304 bytes) and 2 MiB embedded PSRAM. The current six-layer backbone alone occupies 9,111,552 bytes. We also exported the minimum two-layer Cactus rung using the same CQ2 settings and measured 6,878,464 bytes before adding a tokenizer, head or firmware. Both exceed the entire onboard flash. The probe reset the board and left flash contents intact. On-device inference remains untested.

## 2026-12-01 · Distilling the banking router

Used the six-layer banking teacher's logits on the training split to fit an 8,192-bin lexical classifier. The exported int8 student scored 89.51%. The same student trained with labels alone reached 89.94%. Both exceeded the 70% target and the 80.55% teacher on the fixed 77-intent task. Checked every official test prediction in the portable C scorer against Python and compiled the scorer for ESP32-S3. Each checkpoint is 680,182 bytes. This experiment measures fixed-label classification. [Methods, hardware footprint and results](benchmarks/distillation/README.md)

## 2026-12-01 · Generic Choice transfer

Ran the unchanged six-layer Choice head on four external labeled splits. All 2,021 examples fit. On BFCL function selection the model got 85/200 and a word-overlap scorer got 188/200. COPA, fact-assisted OpenBookQA and CommonsenseQA were close to random choice. Reversing the same options changed the selected answer in 55–73% of cases across the four datasets. These results limit the generality suggested by the earlier 61.79% on eligible Open-Jev test questions. [Methods, datasets and per-case predictions](benchmarks/choice-transfer/README.md)

## 2026-12-01 · Full-depth Choice transfer comparison

Tested the 37.97 MB compact release on the same 2,021 examples and both option orders as the six-layer run. Its fitted Choice head scored 43.00% on BFCL, 52.00% on COPA, 26.00% on fact-assisted OpenBookQA and 20.88% on CommonsenseQA. Across these splits it gained seven correct answers. On reversing candidates it retained the same choice on 501 of 2,021 cases. [Paired results and predictions for both releases](benchmarks/choice-transfer/README.md)

## 2026-12-01 · Original Needle 3 transfer

Used the untouched native 20-layer archive for all 2,021 generic Choice cases in both orders. On the primary order it proposed 259 valid selections, of which 73 were correct. The SDK released 17 correct selections by default. Supplying the original BFCL tools directly changed the result: it proposed the correct function on 187/200 cases and released 177 correct calls. Reversing the schemas also yielded 187 correct proposals. The two native-tool passes agreed on 184 of 194 cases with a valid selection in both orders. This test graded only the selected function name. [Results, scoring rules and per-case records](benchmarks/choice-transfer/stock/README.md)

## Hosted Jev on external decisions

Ran Jev 1.14.0 on all 2,021 saved transfer cases in each order. Verified 4,042 unique case/order responses and the served model ID. Jev answered 1,855 primary and 1,857 reversed cases correctly and kept the same candidate identity in 1,955 pairs. On BFCL it selected all 200 correct tool names in the primary order. [Accuracy by task and per-case records](benchmarks/choice-transfer/jev/README.md)
