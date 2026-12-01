"""Benchmark hosted Jev and compact micro-decision-1 on the stock comparison sample."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter, sleep

import numpy as np
import requests
from cactus.model.tokenizer import get_tokenizer
from .compare import cases, trained
from .data import iter_choices
from .train import encode

MODEL = "jev-1.14.0"


def hosted(session, text, question, options):
    keys = [f"o{i}" for i in range(len(options))]
    descriptions = list(options) if question else [s.replace("_", " ") for s in options]
    payload = dict(
        model=MODEL,
        state=text,
        questions={
            "decision": dict(
                type="choice",
                instructions=question
                or "Which intent best matches the user's request?",
                criteria=dict(zip(keys, descriptions, strict=True)),
            )
        },
    )
    for attempt in range(5):
        start = perf_counter()
        response = session.post(
            "https://api.typesafe.ai/v1/systemone",
            json=payload,
            timeout=45,
            allow_redirects=False,
        )
        ms = (perf_counter() - start) * 1000
        if response.status_code not in {429, 502, 503, 504} or attempt == 4:
            response.raise_for_status()
            break
        sleep(max(2**attempt, float(response.headers.get("Retry-After", 0))))
    result = response.json()
    answer = result["answers"]["decision"]
    probs = np.array([answer["probabilities"][k] for k in keys])
    return keys.index(answer["choice"]), probs, ms, result["model"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("jev", "compact"))
    args = parser.parse_args()
    path = Path("runs/jev") / f"{args.engine}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    done = (
        {
            (r["dataset"], r["id"])
            for r in map(json.loads, path.read_text().splitlines())
        }
        if path.exists()
        else set()
    )
    session = requests.Session()
    if args.engine == "jev":
        session.headers["Authorization"] = "Bearer " + os.environ["JEV_API_KEY"]
    tok = get_tokenizer()
    references = {
        r.id: dict(zip(r.options, r.target, strict=True)) for r in iter_choices("test")
    }
    with path.open("a") as output:
        for dataset, rows in cases(tok):
            if args.engine == "compact":
                predict = trained(
                    dataset, rows[0][3], tok, compact=True, probabilities=True
                )
                warmed = set()
                for _, text, q, opts, _ in rows:
                    size = (
                        len(encode(tok, text, q, opts)[0])
                        if q
                        else len(tok.encode(text))
                    )
                    shape = ((size + 15) // 16, len(opts))
                    if shape not in warmed:
                        predict(text, q, opts)
                        warmed.add(shape)
            for idx, text, q, opts, gold in rows:
                if (dataset, idx) in done:
                    continue
                if args.engine == "jev":
                    choice, p, ms, model = hosted(session, text, q, opts)
                else:
                    start = perf_counter()
                    p = predict(text, q, opts)
                    choice = int(p.argmax())
                    ms = (perf_counter() - start) * 1000
                    model = "compact"
                if (
                    not np.isfinite(p).all()
                    or (p < 0).any()
                    or abs(p.sum() - 1) > 0.025
                ):
                    raise ValueError(
                        f"Invalid probabilities for {dataset}/{idx}, sum={p.sum()}"
                    )
                target = np.array(
                    [references[idx][s] if q else float(s in gold) for s in opts]
                )
                record = dict(
                    dataset=dataset,
                    id=idx,
                    model=model,
                    correct=opts[choice] in gold,
                    brier=float(((p - target) ** 2).sum()),
                    ms=ms,
                )
                output.write(json.dumps(record) + "\n")
                output.flush()
            print(dataset, flush=True)


if __name__ == "__main__":
    main()
