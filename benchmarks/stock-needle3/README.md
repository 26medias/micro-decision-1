# Stock Needle 3 comparison

We ran the original 20-layer Cactus archive and the three trained heads on identical official test examples. Banking77 and CLINC150 use two random examples per intent and the full catalog. Open-Jev uses 128 random eligible Choice examples, a shuffled option order, and the existing 256-token and eight-option limits. A prediction earns credit for any option tied at the highest target probability. The source code fixes the seeds.

Stock Needle uses the native CPU runtime and a stateless tool call with one required enumerated choice. For routing, the enum contains every intent name. For Open-Jev, the prompt contains the state, question, and lettered options. The enum contains the allowed letters. We allow up to 256 generated tokens. The proposed-choice score includes low-confidence calls available in the SDK's suppressed calls field. Default API accuracy counts withheld calls as misses. A missing or invalid selection earns zero credit in both scores.

Head inference scores the options directly. The benchmark runs JAX on both CPU and GPU with batch size one. For fixed intent catalogs it precomputes candidate vectors, as a resident routing service can do. The routing CLI also supports fresh catalogs and incurs encoding time for them. Open-Jev encodes fresh candidates with every request. All timings include tokenization and retrieval of a host-readable answer. They exclude process startup, loading weights, JIT compilation, and initial catalog setup. The backends run sequentially on the same Intel Core i9-14900K workstation with a GeForce RTX 3080. The shipped Cactus inference backend runs on CPU in this test.

## Disk size

| Artifact | Bytes |
|---|---:|
| Stock quantized needle3.cact | 35,335,380 |
| Frozen FP16 needle3.safetensors used by the JAX loader | 242,047,978 |
| Banking77 scoring head and metadata | 815,228 |
| CLINC150 scoring head and metadata | 815,444 |
| Open-Jev standardized scoring head and metadata | 842,716 |

The base training file contains 121,019,861 FP16 scalar values. Each trained head adds two 768 × 128 projections, or 196,608 trainable parameters. Size comparisons count model artifacts only. The JAX path casts backbone tensors to float32 for inference. Disk size and process memory measure different quantities.

## Reproduce

Use the CUDA environment, original data, and backbone checkpoint from the repository README. Download the stock archive from the same model revision.

```bash
curl -fL https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/needle3.cact -o checkpoints/needle3.cact
CACTUS_TELEMETRY=0 .venv/bin/python -m needle_decision.compare stock
JAX_PLATFORMS=cpu .venv/bin/python -m needle_decision.compare head
XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -m needle_decision.compare head
```

The stock archive SHA-256 is `c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38`.

We also run the native tool-selection interface on the intent catalogs, with one zero-argument tool per intent. Each tool's description is its label with underscores replaced by spaces. This tests a second stock interface on the same examples. Reproduce it with `CACTUS_TELEMETRY=0 .venv/bin/python -m needle_decision.compare stock-tools`.

The intent benchmark reuses normalized option vectors. It still applies the scoring head's key projection in the timed path. Passing the explicit stock archive uses the Cactus Python SDK worker, so its wall times include the SDK call. The workstation had other processes running. Treat the measured latencies as local serving measurements. They do not isolate the effect of the architecture, quantization, runtime, or processor.

The trained heads saw labeled training examples from their respective task families. Stock Needle used the published weights directly. This comparison measures the deployed task-specific benefit. It does not measure generalization to new domains or a matched-precision ablation.

## Paired results

| Task | Implementation | N | Correct choices | Correct default outputs | Median ms | p95 ms |
|---|---|---:|---:|---:|---:|---:|
| banking77 | stock-native-cpu | 154 | 16 (10.4%) | 3.2% | 171.5 | 654.7 |
| banking77 | stock-tools-native-cpu | 154 | 20 (13.0%) | 13.0% | 219.2 | 326.6 |
| banking77 | head-cpu | 154 | 123 (79.9%) | 79.9% | 34.9 | 63.2 |
| banking77 | head-gpu | 154 | 123 (79.9%) | 79.9% | 4.6 | 5.6 |
| clinc150 | stock-native-cpu | 300 | 32 (10.7%) | 3.3% | 129.8 | 376.5 |
| clinc150 | stock-tools-native-cpu | 300 | 71 (23.7%) | 22.0% | 185.7 | 309.2 |
| clinc150 | head-cpu | 300 | 263 (87.7%) | 87.7% | 84.3 | 124.7 |
| clinc150 | head-gpu | 300 | 263 (87.7%) | 87.7% | 31.0 | 47.0 |
| standardized | stock-native-cpu | 128 | 11 (8.6%) | 0.0% | 419.8 | 652.1 |
| standardized | head-cpu | 128 | 77 (60.2%) | 60.2% | 135.1 | 169.4 |
| standardized | head-gpu | 128 | 76 (59.4%) | 59.4% | 6.7 | 7.8 |

CPU and GPU head predictions matched on all 454 intent examples and differed on one Open-Jev example. Each CSV contains one row per timed request and includes the prediction, correctness and elapsed milliseconds.
