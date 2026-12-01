# How well does the six-layer Choice model transfer?

We ran the existing Open-Jev Choice head and 9,111,552-byte Needle 3 backbone on four external English datasets. Every labeled example in the selected splits fit within eight options and 256 encoded tokens. The model received zero demonstrations and no task-specific fitting. All runs used JAX on an RTX 3080.

| Task and split | Correct / scored | Choice accuracy | Uniform random¹ | Word overlap² | Reversed order | Same choice after reversal |
|---|---:|---:|---:|---:|---:|---:|
| BFCL v3 multiple · function selection | 85 / 200 | 42.50% | 38.42% | 94.00% | 38.50% | 45.00% |
| COPA validation · cause or effect | 54 / 100 | 54.00% | 50.00% | 51.00% | 44.00% | 36.00% |
| OpenBookQA additional test · science with supporting fact | 142 / 500 | 28.40% | 25.00% | 36.00% | 21.60% | 27.20% |
| CommonsenseQA validation · everyday knowledge | 235 / 1,221 | 19.25% | 20.00% | 22.28% | 19.90% | 29.07% |

¹ Expected accuracy from picking uniformly on each row. BFCL supplies two to four functions. COPA, OpenBookQA and CommonsenseQA have two, four and five options respectively.

² Pick the option with the most distinct lowercased alphanumeric words shared with the state and question. Ties go to the first option in the seeded shuffle. This baseline uses no training or dataset labels.

### What went into the model

- **BFCL** supplies the user's request as state and each function's name and description as an option. We ask which function to call and score only the function identity. The official BFCL evaluation also scores arguments. [BFCL v3 data and reference calls](https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/tree/61fc0608cfd831fcfbbaa676ebdfef0ed963eeda)
- **COPA** supplies the premise as state. Its cause/effect field determines whether the question asks for the most likely cause or effect. Both candidate sentences are supplied verbatim. [SuperGLUE COPA validation split](https://huggingface.co/datasets/aps/super_glue/tree/3de24cf8022e94f4ee4b9d55a6f539891524d646/copa)
- **OpenBookQA** supplies the dataset's human-provided supporting fact as state, followed by its question and candidate answers. This evaluates the fact-assisted setting. [OpenBookQA additional split](https://huggingface.co/datasets/allenai/openbookqa/tree/388097ea7776314e93a529163e0fea805b8a6454/additional)
- **CommonsenseQA** supplies the original question and answer options with an empty state. [CommonsenseQA validation split](https://huggingface.co/datasets/tau/commonsense_qa/tree/94630fe30dad47192a8546eb75f094926d47e155/data)

### What changed the answer?

The primary run deterministically shuffles each row's candidates, independently of its label. A second pass reverses that same list and maps the prediction back to the original candidate identity. On every dataset the model changed its choice on more than half of the examples. On COPA it changed its answer on 64 of 100 questions after swapping just two sentences.

Longer inputs had little consistent association with correctness. The within-dataset Pearson correlations between total encoded tokens and correctness were −0.119 for BFCL, +0.071 for COPA, −0.008 for OpenBookQA, and +0.028 for CommonsenseQA. These are descriptive correlations on the evaluated splits.

### Reproduce

Run from the project root with the pinned Cactus environment in the project README.

```bash
uv pip install --python .venv/bin/python pyarrow==26.0.1
bash scripts/download_choice_transfer.sh
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -m needle_decision.choice_transfer
```

The download script verifies each source against [data.sha256](data.sha256). The Choice head SHA-256 is `16c2ff91868ff4e89345f2ee7a4d42fed2520c7130e1433132fc88e93f5ec4ee`. The adjacent CSVs give the source ID, token count, permutation, gold index and all three predictions. Indices are zero-based and refer to the shuffled list, including for the reversed pass.
