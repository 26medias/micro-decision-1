"""Run Jev Choice on the saved external transfer cases and both option orders."""

import csv
import json
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests

from .choice_transfer import OUT, cases
from .jev import MODEL, hosted

DATASETS = ("bfcl", "copa", "openbook", "csqa")
CACHE = Path("runs/jev-transfer") / f"{MODEL}.jsonl"
LOCAL = threading.local()


def evaluate(job):
    dataset, case, order, reverse = job
    if not hasattr(LOCAL, "session"):
        LOCAL.session = requests.Session()
        LOCAL.session.headers["Authorization"] = "Bearer " + os.environ["JEV_API_KEY"]
    options = [case.options[i] for i in order]
    choice, probs, ms, model = hosted(
        LOCAL.session,
        case.state,
        case.question,
        options,
    )
    if (
        model != MODEL
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or abs(probs.sum() - 1) > 0.025
    ):
        raise ValueError(f"Unexpected model or probabilities for {dataset}/{case.id}")
    return dict(
        dataset=dataset,
        id=case.id,
        reverse=reverse,
        model=model,
        prediction=order[choice],
        ms=round(ms, 2),
    )


def main():
    output = OUT / "jev"
    output.mkdir(exist_ok=True)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    saved = {}
    if CACHE.exists():
        for row in map(json.loads, CACHE.read_text().splitlines()):
            saved[row["dataset"], row["id"], row["reverse"]] = row

    with CACHE.open("a") as log, ThreadPoolExecutor(max_workers=6) as pool:
        for dataset in DATASETS:
            with (OUT / f"{dataset}.csv").open() as f:
                references = list(csv.DictReader(f))
            jobs = []
            for case, ref in zip(cases(dataset), references, strict=True):
                order = list(map(int, ref["permutation"].split()))
                assert (
                    case.id == ref["id"]
                    and order[int(ref["gold_position"])] == case.gold
                )
                for reverse in (False, True):
                    if (dataset, case.id, reverse) not in saved:
                        jobs.append(
                            (dataset, case, order[::-1] if reverse else order, reverse)
                        )
            for row in bounded(pool, jobs):
                key = row["dataset"], row["id"], row["reverse"]
                saved[key] = row
                log.write(json.dumps(row) + "\n")
                log.flush()
            records = []
            for ref in references:
                order = list(map(int, ref["permutation"].split()))
                row = {k: ref[k] for k in ("id", "permutation", "gold_position")}
                for reverse in (False, True):
                    prefix = "reversed_" if reverse else ""
                    result = saved[dataset, ref["id"], reverse]
                    row[prefix + "prediction"] = order.index(result["prediction"])
                    row[prefix + "ms"] = result["ms"]
                records.append(row)
            with (output / f"{dataset}.csv").open("w") as f:
                writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
                writer.writeheader()
                writer.writerows(records)
            print(dataset, len(records), flush=True)


def bounded(pool, jobs):
    for start in range(0, len(jobs), 24):
        yield from pool.map(evaluate, jobs[start : start + 24])


if __name__ == "__main__":
    main()
