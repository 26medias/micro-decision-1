"""Evaluate the frozen micro-decision-1 Choice heads on external labeled decisions."""

import argparse
import csv
from dataclasses import dataclass
import json
from pathlib import Path
from random import Random
import re

from cactus.model.architecture import SimpleAttentionNetwork
import jax
import jax.numpy as jnp
import numpy as np
import pyarrow.parquet as pq

from .backbone import decision_tokenizer, load_backbone
from .train import encode, extractor, logits

DATA = Path("data/choice-transfer")
OUT = Path("benchmarks/choice-transfer")


@dataclass
class Case:
    id: str
    state: str
    question: str
    options: list
    gold: int


def cases(name):
    if name == "bfcl":

        def read(file):
            return [json.loads(line) for line in (DATA / file).read_text().splitlines()]

        answers = {a["id"]: a["ground_truth"] for a in read("bfcl-labels.json")}
        for row in read("bfcl.json"):
            (answer,) = answers[row["id"]]
            (target,) = answer
            tools = row["function"]
            (msg,) = row["question"][0]
            yield Case(
                row["id"],
                msg["content"],
                "Which function should be called?",
                [t["name"] + ": " + t["description"] for t in tools],
                [t["name"] for t in tools].index(target),
            )
        return
    for row in pq.read_table(DATA / f"{name}.parquet").to_pylist():
        if name == "copa":
            yield Case(
                str(row["idx"]),
                row["premise"],
                f"What was the most likely {row['question']}?",
                [row["choice1"], row["choice2"]],
                row["label"],
            )
        else:
            choices = row["choices"]
            yield Case(
                row["id"],
                row.get("fact1", ""),
                row.get("question", row.get("question_stem")),
                choices["text"],
                choices["label"].index(row["answerKey"]),
            )


def wordset(text):
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=("tiny", "compact"), default="tiny")
    model = parser.parse_args().model
    output = OUT if model == "tiny" else OUT / model
    output.mkdir(parents=True, exist_ok=True)
    p, c = load_backbone(compact=model == "compact", tiny=model == "tiny")
    c.dtype = "float32"
    params = jax.device_put(jax.tree.map(lambda a: np.asarray(a, np.float32), p))
    tok = decision_tokenizer(c, True)
    extract = extractor(SimpleAttentionNetwork(c))
    with np.load(f"models/{model}/standardized.npz") as archive:
        head = dict(archive)

    @jax.jit
    def forward(ids, positions, mask):
        vec = (extract(params, ids, positions) - head["means"]) / head["scales"]
        return jnp.argmax(logits(head, vec, mask), axis=1)

    for name in ("bfcl", "copa", "openbook", "csqa"):
        records, pending = [], []
        for case in cases(name):
            order = list(range(len(case.options)))
            Random(f"choice-transfer-42/{name}/{case.id}").shuffle(order)
            opts = [case.options[i] for i in order]
            seq, ends = encode(tok, case.state, case.question, opts)
            reverse_seq, reverse_ends = encode(
                tok, case.state, case.question, opts[::-1]
            )
            gold = order.index(case.gold)
            record = dict(
                id=case.id,
                options=len(opts),
                tokens=len(seq),
                gold_position=gold,
                permutation=" ".join(map(str, order)),
                status="scored",
                predicted="",
                reversed_prediction="",
                lexical_prediction="",
            )
            records.append(record)
            if not 2 <= len(opts) <= 8 or max(len(seq), len(reverse_seq)) > 256:
                record["status"] = "outside_limits"
                continue
            query = wordset(case.state + " " + case.question)
            record["lexical_prediction"] = int(
                np.argmax([len(query & wordset(o)) for o in opts])
            )
            pending.extend(
                [(seq, ends, record, False), (reverse_seq, reverse_ends, record, True)]
            )
        for start in range(0, len(pending), 16):
            batch = pending[start : start + 16]
            ids = np.full((16, 256), tok.pad_token_id, np.int32)
            positions = np.zeros((16, 9), np.int32)
            mask = np.zeros((16, 8), bool)
            for i, (seq, ends, _, _) in enumerate(batch):
                ids[i, : len(seq)] = seq
                positions[i, : len(ends)] = ends
                mask[i, : len(ends) - 1] = True
            predictions = np.asarray(forward(ids, positions, mask))
            for pred, (_, _, r, rev) in zip(predictions, batch):
                if rev:
                    r["reversed_prediction"] = r["options"] - 1 - int(pred)
                else:
                    r["predicted"] = int(pred)
        with (output / f"{name}.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
            w.writeheader()
            w.writerows(records)
        valid = [r for r in records if r["status"] == "scored"]
        print(
            name,
            len(valid),
            len(records),
            sum(r["predicted"] == r["gold_position"] for r in valid),
            flush=True,
        )


if __name__ == "__main__":
    main()
