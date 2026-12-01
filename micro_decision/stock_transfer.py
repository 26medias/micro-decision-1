"""Benchmark unmodified Needle 3 on the recorded Choice transfer cases."""

import argparse
import csv
import hashlib
from concurrent.futures import ProcessPoolExecutor, as_completed

from cactus.agent import runtime

from .backbone import ARCHIVE, ARCHIVE_SHA
from .choice_transfer import OUT, cases
from .compare import stock_agent


def decide(agent, case, options, letters):
    prompt = "\n".join(
        [case.state, case.question]
        + [f"{k}: {v}" for k, v in zip(letters, options, strict=True)]
    )
    response = agent.complete(prompt, max_new_tokens=256)
    calls = response.get("function_calls") or []
    status = "released" if calls else "suppressed"
    calls = calls or response.get("suppressed_calls") or []
    if not calls:
        return "", "no_call"
    if len(calls) == 1 and calls[0].get("name") == "route":
        key = calls[0].get("arguments", {}).get("choice")
        if key in letters:
            return letters.index(key), status
    return "", "invalid"


def run_batch(batch):
    runtime.set_threads(1)
    letters = tuple(chr(65 + i) for i in range(len(batch[0][1].options)))
    result = []
    with stock_agent(letters) as agent:
        for index, case, record in batch:
            order = list(map(int, record["permutation"].split()))
            assert sorted(order) == list(range(len(case.options)))
            assert order[int(record["gold_position"])] == case.gold
            options = [case.options[i] for i in order]
            chosen, status = decide(agent, case, options, letters)
            reverse, reverse_status = decide(agent, case, options[::-1], letters)
            result.append(
                (
                    index,
                    dict(
                        id=case.id,
                        permutation=record["permutation"],
                        gold_position=record["gold_position"],
                        predicted=chosen,
                        status=status,
                        reversed_prediction=len(options) - 1 - reverse
                        if reverse != ""
                        else "",
                        reversed_status=reverse_status,
                    ),
                )
            )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Unexpected stock archive")
    output = OUT / "stock"
    output.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in ("bfcl", "copa", "openbook", "csqa"):
            with (OUT / f"{name}.csv").open() as f:
                records = list(csv.DictReader(f))
            groups = {}
            for i, (case, row) in enumerate(zip(cases(name), records, strict=True)):
                assert case.id == row["id"] and row["status"] == "scored"
                groups.setdefault(len(case.options), []).append((i, case, row))
            jobs = [
                pool.submit(run_batch, group[i : i + 12])
                for group in groups.values()
                for i in range(0, len(group), 12)
            ]
            results = []
            for job in as_completed(jobs):
                results.extend(job.result())
                if len(results) % 120 == 0:
                    print(name, len(results), "/", len(records), flush=True)
            results.sort()
            temp = output / f"{name}.tmp"
            with temp.open("w") as f:
                writer = csv.DictWriter(
                    f, fieldnames=results[0][1], lineterminator="\n"
                )
                writer.writeheader()
                writer.writerows(row for _, row in results)
            temp.replace(output / f"{name}.csv")
            print(name, "complete", len(results), flush=True)


if __name__ == "__main__":
    main()
