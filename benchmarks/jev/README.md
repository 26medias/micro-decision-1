# TypeSafe Jev vs compact micro-decision-1

The local model is our 20-layer micro-decision-1 build (37.97 MB bundle), with a trained head for each task. This run uses the same 582 held-out requests as the [stock Needle comparison](../stock-needle3/README.md). Banking77 and CLINC150 use two examples per intent and their full 77- and 150-option catalogs. Open-Jev uses 128 sampled short Choice rows with the previously fixed option order.

We called TypeSafe directly with `jev-1.14.0` and a single Choice question per request. Each option had a neutral ID and its text as the criterion. The intent question asked which intent best matched the request. Open-Jev used the dataset question verbatim. The compact micro-decision-1 heads had task-specific training. Jev received no benchmark-specific training or demonstrations from us. [TypeSafe Choice API](https://docs.typesafe.ai/primitives/choice)

Accuracy counts a choice tied at the maximum target probability as correct. Brier is the mean sum of squared differences between the returned probabilities and the reference distribution. Smaller is better. We use the probabilities as returned, including Jev's rounding. For Open-Jev the target is the published soft distribution.

Latency is single-request wall time. Jev includes HTTPS round trip to the hosted endpoint through a persistent session. micro-decision-1 uses the local RTX 3080 after warm-up, with fixed catalog vectors cached. Both streams ran on the same workstation. These times characterize the two serving configurations. The benchmark does not establish Jev's parameter count or weight size.

## Results

| Task | N | Model | Correct | Accuracy | Brier | Median ms | p95 ms |
|---|---:|---|---:|---:|---:|---:|---:|
| banking77 | 154 | Jev | 113 | 73.4% | 0.403 | 75.0 | 105.1 |
| banking77 | 154 | micro-decision-1 (20-layer) | 120 | 77.9% | 0.341 | 5.1 | 6.7 |
| clinc150 | 300 | Jev | 273 | 91.0% | 0.140 | 83.0 | 116.1 |
| clinc150 | 300 | micro-decision-1 (20-layer) | 260 | 86.7% | 0.178 | 33.9 | 52.0 |
| standardized | 128 | Jev | 93 | 72.7% | 0.372 | 75.3 | 115.7 |
| standardized | 128 | micro-decision-1 (20-layer) | 77 | 60.2% | 0.470 | 6.8 | 8.0 |

## Reproduce

Use the project environment with both datasets, the compact heads, the Cactus archive and the tokenizer installed. Configure `JEV_API_KEY` in the local environment.

```bash
.venv/bin/python -m micro_decision.jev jev
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -m micro_decision.jev compact
```

The runner resumes from per-case metrics under `runs/jev/`. A fresh output directory starts a new measurement.
