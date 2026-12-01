# Needle Decision

This project starts with the Needle 3 backbone. A trainable pointer head will return one probability per supplied option.

## Data

Run these commands from the repository root with Bash, curl, gzip, and Python 3.10 or newer.

```bash
./scripts/download_data.sh
python -m needle_decision.data
```

The script downloads all five splits of Open-Jev's `release-v2-redistributable` at a fixed revision.
The loader streams Choice rows. It preserves each option's target probability when shuffling.
The audit checks target distributions and group overlap across splits.

The dataset card marks original generated content CC0.
It excludes upstream material from that dedication and flags some TypeSafe wording with an unverified license.
The download includes the dataset card and third-party notices. [Open-Jev release](https://huggingface.co/datasets/ZefanCai/Open-Jev/tree/c67699e13d0ae25e35b77165a4b6b079bedc8aba)

## Model

Use the full Needle 3 backbone for the first experiment.
Read each option's hidden state and the final decision marker before the vocabulary projection.
Train two 128-dimensional projections. Use their scaled dot product to score each option.

First train the head with the backbone frozen. Then compare it with a head trained jointly with LoRA.
Use the calibration split for temperature fitting. Report accuracy and Brier score on the test and OOD splits.
The repository currently includes the data loader and audit. [Cactus source](https://github.com/cactus-compute/cactus/tree/f16bf49d96925a636cfc296c6512a4cc7f08836f)
