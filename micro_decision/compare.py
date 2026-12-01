"""Paired stock and trained Needle 3 benchmarks using deterministic test samples."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from random import Random
from time import perf_counter
import jax
import jax.numpy as jnp
import numpy as np
from cactus import Cactus
from cactus.model.architecture import SimpleAttentionNetwork
from .backbone import load_backbone
from cactus.model.tokenizer import get_tokenizer
from .data import iter_choices
from .intent import datasets, encoder, scores
from .train import encode, extractor, logits


def stock_agent(options, separate_tools=False):
    schema = dict(
        name="route",
        description="Select the best matching option for the user's request.",
        parameters=dict(
            type="object",
            properties={"choice": {"type": "string", "enum": list(options)}},
            required=["choice"],
        ),
    )
    tools = [schema]
    if separate_tools:
        tools = [
            dict(
                name=name,
                description=name.replace("_", " "),
                parameters=dict(type="object", properties={}),
            )
            for name in options
        ]
    return Cactus(
        tools=tools,
        weights="checkpoints/needle3.cact",
        stateless=True,
        auto_date=False,
    )


def cases(tok):
    for name, _, _, test in datasets():
        groups = defaultdict(list)
        for i, (text, label) in enumerate(test):
            groups[label].append((i, text))
        options = tuple(sorted(groups))
        rng = Random(8001)
        rows = [
            (str(i), text, "", options, {label})
            for label in options
            for i, text in rng.sample(groups[label], 2)
        ]
        rng.shuffle(rows)
        yield name, rows
    rows = []
    rng = Random(8002)
    for r in iter_choices("test"):
        r = r.shuffled(rng)
        if (
            len(r.options) <= 8
            and len(encode(tok, r.state, r.question, r.options)[0]) <= 256
        ):
            rows.append(
                (
                    r.id,
                    r.state,
                    r.question,
                    r.options,
                    {s for s, t in zip(r.options, r.target) if t == max(r.target)},
                )
            )
    yield "standardized", rng.sample(rows, 128)


def trained(name, options, tok, *, compact=False, probabilities=False):
    directory = Path("models/compact" if compact else "models")
    h = dict(np.load(directory / f"{name}.npz"))

    def readout(raw, names):
        values = raw[0, :len(names)]
        if probabilities:
            return np.asarray(jax.nn.softmax(values))
        return names[int(jnp.argmax(values))]
    if name != "standardized":
        embed = encoder(batch_size=1, compact=compact)
        vec, _ = embed([s.replace("_", " ") for s in options])
        keys = (vec - h["option_mean"]) / h["option_scale"]

        def decide(text, question, names):
            v, _ = embed([text])
            return readout(scores(h, (v - h["mean"]) / h["scale"], keys), names)

        return decide
    p, c = load_backbone(compact)
    c.dtype = "float32"
    p = jax.device_put(jax.tree.map(lambda v: np.asarray(v, np.float32), p))
    extract = extractor(SimpleAttentionNetwork(c))

    def decide(text, question, names):
        ids, ends = encode(tok, text, question, names)
        width = 16 * ((len(ids) + 15) // 16)
        tokens = np.full((1, width), tok.pad_token_id, np.int32)
        tokens[0, : len(ids)] = ids
        positions = np.zeros((1, 9), np.int32)
        positions[0, : len(ends)] = ends
        v = (extract(p, tokens, positions) - h["means"]) / h["scales"]
        mask = jnp.arange(8)[None, :] < len(names)
        return readout(logits(h, v, mask), names)

    return decide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["stock", "stock-tools", "head"])
    args = parser.parse_args()
    tok = get_tokenizer()
    out = Path("runs/comparison")
    out.mkdir(exist_ok=True, parents=True)
    backend = "native-cpu" if args.mode != "head" else jax.default_backend()
    with (out / f"{args.mode}-{backend}.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["dataset", "id", "correct", "answered", "ms", "prediction", "released"]
        )
        for name, rows in cases(tok):
            if args.mode == "stock-tools" and name == "standardized":
                continue
            if args.mode == "head":
                decide = trained(name, rows[0][3], tok)
                # Compile every measured shape before timing.
                shapes = set()
                for _, text, q, opts, _ in rows:
                    length = (
                        len(encode(tok, text, q, opts)[0])
                        if q
                        else len(tok.encode(text))
                    )
                    shape = (length + 15) // 16
                    if shape not in shapes:
                        decide(text, q, opts)
                        shapes.add(shape)
            else:
                agents = {}

                def decide(text, q, opts):
                    names = tuple(chr(65 + i) for i in range(len(opts))) if q else opts
                    if names not in agents:
                        agents[names] = stock_agent(names, args.mode == "stock-tools")
                    prompt = (
                        text
                        if not q
                        else text
                        + "\n"
                        + q
                        + "\n"
                        + "\n".join(
                            f"{key}: {value}" for key, value in zip(names, opts)
                        )
                    )
                    response = agents[names].complete(prompt, max_new_tokens=256)
                    calls = response.get("function_calls") or []
                    released = bool(calls)
                    calls = calls or response.get("suppressed_calls") or []
                    key = (
                        calls[0]["arguments"].get("choice") if len(calls) == 1 else None
                    )
                    if args.mode == "stock-tools" and len(calls) == 1:
                        key = calls[0].get("name")
                    return (opts[names.index(key)] if key in names else None), released

                warmed = set()
                for _, text, q, opts, _ in rows:
                    if len(opts) not in warmed:
                        decide(text, q, opts)
                        warmed.add(len(opts))
            for idx, text, q, opts, gold in rows:
                start = perf_counter()
                pred = decide(text, q, opts)
                elapsed = (perf_counter() - start) * 1000
                pred, released = pred if args.mode != "head" else (pred, True)
                writer.writerow(
                    [
                        name,
                        idx,
                        int(pred in gold),
                        int(pred is not None),
                        elapsed,
                        pred,
                        int(released),
                    ]
                )
                f.flush()
            if args.mode != "head":
                for agent in agents.values():
                    agent.close()
            print(name, len(rows), flush=True)


if __name__ == "__main__":
    main()
