# Can a Banking77 router fit in 4 MiB?

The distilled student picked the correct banking intent for 2,757 of 3,080 test utterances. It accepts English text and has a fixed output vocabulary of 77 banking labels. A caller who supplies new options needs a different architecture. The [six-layer teacher](../../TINY.md) also has a separate Open-Jev Choice head for caller-supplied options.

| Banking77 model | Correct on official test | Accuracy | Export |
|---|---:|---:|---:|
| Six-layer Needle 3 + banking head | 2,481 / 3,080 | 80.55% | 9.93 MB backbone + head |
| Int8 student with teacher and labels | 2,757 / 3,080 | 89.51% | 680,182 bytes |
| Same int8 student, labels alone | 2,770 / 3,080 | 89.94% | 680,182 bytes |

We reused the teacher's split and duplicate filter, leaving 8,996 training examples and 1,000 validation examples. The student hashes words, adjacent word pairs and character trigrams into 8,192 bins. It applies square-root term frequency, training-set inverse document frequency and L2 normalization before a linear classification layer. The distilled run mixes equal parts label cross-entropy and temperature-scaled teacher cross-entropy at temperature 3. Both runs start from zeros and select weights by validation loss before per-class int8 quantization. Dropping the teacher produced 13 additional correct predictions in this single comparison. [Raw results](banking77.json)

## Try it

From the repository root in the project environment:

```sh
.venv/bin/python -m needle_decision.student 'My card has still not arrived'
OPENBLAS_NUM_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false .venv/bin/python -m needle_decision.distill
.venv/bin/python scripts/export_student.py models/distilled/banking77.npz runs/distill/student_weights.h
cc -std=c99 -Os -DBANKING_CLI -Iruns/distill embedded/banking.c -lm -o runs/distill/banking
echo 'Why was my transfer declined?' | runs/distill/banking
```

The C99 runner matched all 3,080 Python top choices on the host. Cross-compilation for ESP32-S3 produced 666,759 bytes across code, literal and read-only data sections, plus a caller-provided 32 KiB histogram. The compiler reports a 368-byte stack frame for the scoring function, excluding callees. Board firmware, startup code and device I/O are additional. Physical device execution and latency remain unmeasured.
