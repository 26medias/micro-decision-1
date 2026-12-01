# Hosted Jev versus micro-decision-1 on external decisions

Jev answered 1,855 of 2,021 primary-order cases correctly. All datasets used the previously recorded prompts, candidates, gold labels and permutations. Each case also ran with the candidates reversed. The pooled result weights datasets by their case counts.

| Task | Cases | Jev | Stock Needle (generic) | Full-depth Choice | Six-layer Choice | Jev reversed | Jev same choice after reversal |
|---|---:|---:|---:|---:|---:|---:|---:|
| BFCL function selection | 200 | 100.00% | 1.00% | 43.00% | 42.50% | 99.50% | 99.50% |
| COPA validation | 100 | 100.00% | 11.00% | 52.00% | 54.00% | 100.00% | 100.00% |
| OpenBookQA test with supporting fact | 500 | 97.40% | 8.60% | 26.00% | 28.40% | 97.80% | 98.80% |
| CommonsenseQA validation | 1,221 | 87.47% | 1.39% | 20.88% | 19.25% | 87.55% | 95.17% |
| All cases | 2,021 | 91.79% | 3.61% | 25.88% | 25.53% | 91.89% | 96.73% |

Jev received one Choice question per request. The question was its instructions field, the state supplied context, and the criteria used neutral positional IDs with option descriptions as values. The requested and returned model was `jev-1.14.0`. No demonstrations or task-specific fitting were used. Reversed predictions are mapped back to primary-order indices before checking agreement. Stock generic accuracy includes valid suppressed calls and counts missing or malformed calls as misses.

On BFCL the generic comparison supplies names and descriptions and grades function identity. A separate stock Needle run supplied the original tool schemas, including parameters. It reached 187/200 (93.50%) counting suppressed calls and released 177/200 (88.50%) correct selections by default. Jev was evaluated as a Choice model. [Stock native-tool results](../stock/README.md)

These are public benchmarks. Training-data overlap for the hosted model is unknown.

## Reproduce

Use the [transfer benchmark environment and dataset downloads](../README.md), export `JEV_API_KEY`, and run the command below from the project root. It resumes from completed requests in `runs/jev-transfer/`. A fresh run makes 4,042 successful hosted requests, apart from retries. Per-case CSV files include both predicted positions and HTTPS elapsed time in milliseconds for the successful attempt. Up to six requests share the network concurrently.

```bash
.venv/bin/python -m micro_decision.jev_transfer
```
