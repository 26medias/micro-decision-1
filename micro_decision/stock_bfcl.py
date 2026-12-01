"""Score stock Needle's native function selection on the same BFCL option orders."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

from cactus import Cactus
from cactus.agent import runtime

from .backbone import ARCHIVE, ARCHIVE_SHA
from .choice_transfer import DATA, OUT


def evaluate(pair):
    row, source = pair
    runtime.set_threads(1)
    order = list(map(int, row["permutation"].split()))
    assert row["id"] == source["id"]
    result = {key: row[key] for key in ("id", "permutation", "gold_position")}
    for rev in (False, True):
        indices = order[::-1] if rev else order
        tools = [source["function"][i] for i in indices]
        with Cactus(
            tools=tools, weights=str(ARCHIVE), stateless=True, auto_date=False
        ) as agent:
            response = agent.complete(
                source["question"][0][0]["content"], max_new_tokens=256
            )
        calls = response.get("function_calls") or []
        status = "released" if calls else "suppressed"
        calls = calls or response.get("suppressed_calls") or []
        names = [source["function"][i]["name"] for i in order]
        pred = ""
        if len(calls) == 1 and calls[0].get("name") in names:
            pred = names.index(calls[0]["name"])
        else:
            status = "invalid" if calls else "no_call"
        prefix = "reversed_" if rev else ""
        result[prefix + "prediction"] = pred
        result[prefix + "status"] = status
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected stock archive")
    source = [
        json.loads(line) for line in (DATA / "bfcl.json").read_text().splitlines()
    ]
    with (OUT / "bfcl.csv").open() as f:
        comparison = list(csv.DictReader(f))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate, zip(comparison, source, strict=True)))
    output = OUT / "stock"
    output.mkdir(exist_ok=True)
    with (output / "bfcl-native.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
