# Original Needle 3 on external Choice tasks

We ran the published 20-layer, 35,335,380-byte Needle 3 archive with its native CPU runtime and no fitted Choice head. The source IDs, gold labels and option permutations match the two trained runs. Each of the 2,021 cases was submitted twice, with the second submission reversing its options.

## Generic choices

Each stateless request lists the options by letter and provides one tool named `route` with a required enumerated choice. Generation allows up to 256 new tokens. A valid proposal contains exactly one route call with an allowed letter. The default score counts only valid calls the SDK released. The proposed score also credits valid suppressed calls. Missing or malformed selections earn zero on both measures. Percentages use every case in the split.

| Dataset | Cases | Stock default correct | Stock proposed correct | Valid proposals | Full-depth Choice | Tiny Choice |
|---|---:|---:|---:|---:|---:|---:|
| BFCL function selection | 200 | 0 (0.00%) | 2 (1.00%) | 8 | 43.00% | 42.50% |
| COPA | 100 | 3 (3.00%) | 11 (11.00%) | 24 | 52.00% | 54.00% |
| OpenBookQA with fact | 500 | 8 (1.60%) | 43 (8.60%) | 152 | 26.00% | 28.40% |
| CommonsenseQA | 1,221 | 6 (0.49%) | 17 (1.39%) | 75 | 20.88% | 19.25% |

## Returned outputs and reversed order

The four status columns count outputs on the primary order. Invalid includes multiple calls or a selection outside the schema. Reverse correct includes suppressed proposals. Agreement counts identical candidate identities among cases with a valid proposal in both orders.

| Dataset | Valid released | Valid suppressed | No call | Invalid | Reverse correct / all | Agreement / both valid |
|---|---:|---:|---:|---:|---:|---:|
| BFCL function selection | 1 | 7 | 173 | 19 | 4 / 200 | 0 / 3 |
| COPA | 9 | 15 | 75 | 1 | 10 / 100 | 0 / 15 |
| OpenBookQA with fact | 32 | 120 | 149 | 199 | 37 / 500 | 7 / 97 |
| CommonsenseQA | 35 | 40 | 729 | 417 | 28 / 1,221 | 7 / 34 |

## BFCL using native function schemas

In a separate test we gave Needle the original user request and the original function definitions, including their parameter schemas, in the same candidate orders. We scored function identity only. Stock selected the correct function in **187/200 (93.50%)** counting suppressed calls, and released a correct single call in **177/200 (88.50%)** by default. With the schemas reversed, 187/200 proposed function names were correct. This measures routing only. No function was executed or its arguments graded. [Per-case native-tool outputs](bfcl-native.csv)

## Reproduce

Use the pinned environment and data downloads in the [paired benchmark](../README.md), plus the original archive from the [compact build guide](../../../COMPACT.md). Both commands verify the archived weights. Each process uses one native CPU thread.

```bash
CACTUS_TELEMETRY=0 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m needle_decision.stock_transfer --workers 14
CACTUS_TELEMETRY=0 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m needle_decision.stock_bfcl --workers 4
```
