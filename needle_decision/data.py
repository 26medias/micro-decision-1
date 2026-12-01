"""Load and audit single-choice examples from Open-Jev."""

import argparse
from collections import Counter
from dataclasses import dataclass, replace
import gzip
import json
import math
from pathlib import Path
from random import Random

SPLITS = ("train", "validation", "calibration", "test", "ood")
DATA_DIR = (
    Path(__file__).resolve().parent.parent / "data/open-jev/release-v2-redistributable"
)


@dataclass(frozen=True)
class Choice:
    id: str
    group_id: str
    source: str
    state: str
    question: str
    options: tuple[str, ...]
    target: tuple[float, ...]

    def shuffled(self, rng: Random) -> "Choice":
        pairs = list(zip(self.options, self.target, strict=True))
        rng.shuffle(pairs)
        options, target = zip(*pairs)
        return replace(self, options=options, target=target)


def iter_choices(split, data_dir=DATA_DIR):
    if split not in SPLITS:
        raise ValueError(f"Unknown split {split!r}")

    with gzip.open(data_dir / f"{split}.jsonl.gz", "rt", encoding="utf-8") as rows:
        for line in rows:
            row = json.loads(line)
            if row["kind"] != "choice":
                continue
            options = tuple(row["options"])
            target = tuple(row["target"])
            if (
                len(options) < 2
                or len(options) != len(target)
                or any(not math.isfinite(value) or value < 0 for value in target)
                or not math.isclose(sum(target), 1.0, abs_tol=1e-6)
            ):
                raise ValueError(f"Invalid Choice target in {row['id']}")
            state = row["state"]
            yield Choice(
                id=row["id"],
                group_id=row["group_id"],
                source=row["source"],
                state=state if isinstance(state, str) else json.dumps(state, ensure_ascii=False),
                question=row["question"],
                options=options,
                target=target,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    args = parser.parse_args()
    groups = {}
    for split in SPLITS:
        choices = list(iter_choices(split, args.data_dir))
        groups[split] = {choice.group_id for choice in choices}
        options = Counter(len(choice.options) for choice in choices)
        print(f"{split:12} {len(choices):6,} Choice rows  options: {dict(sorted(options.items()))}")
    for index, split in enumerate(SPLITS):
        for other in SPLITS[index + 1:]:
            overlap = groups[split] & groups[other]
            if overlap:
                raise SystemExit(f"{split} and {other} share {len(overlap)} Choice groups")


if __name__ == "__main__":
    main()
