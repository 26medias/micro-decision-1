"""Train a shared Needle scorer for closed-catalog intent decisions."""

import argparse
import csv
import json
from pathlib import Path
import jax
import jax.numpy as jnp
import numpy as np
import optax
from .backbone import decision_tokenizer, load_backbone
from cactus.model.architecture import SimpleAttentionNetwork, Stack


def datasets():
    root = Path("data")

    def banking(split):
        with (root / "banking77" / f"{split}.csv").open() as f:
            return [(r["text"], r["category"]) for r in csv.DictReader(f)]

    train = banking("train")
    idx = np.random.default_rng(42).permutation(len(train))
    yield (
        "banking77",
        [train[i] for i in idx[1000:]],
        [train[i] for i in idx[:1000]],
        banking("test"),
    )
    clinc = json.loads((root / "clinc150/full.json").read_text())
    yield "clinc150", clinc["train"], clinc["val"], clinc["test"]


def encoder(batch_size=32, compact=False, tiny=False):
    p, c = load_backbone(compact, tiny)
    c.dtype = "float32"
    model = SimpleAttentionNetwork(c)
    params = jax.device_put(jax.tree.map(lambda a: np.asarray(a, np.float32), p))

    @jax.jit
    def pool(params, ids, mask):
        _, aux = model.apply(
            {"params": params},
            ids,
            capture_intermediates=lambda m, f: isinstance(m, Stack) and f == "__call__",
            mutable=["intermediates"],
        )
        h = aux["intermediates"]["stack"]["__call__"][0][0]
        return (h * mask[:, :, None]).sum(1) / mask.sum(1, keepdims=True)

    tokenizer = decision_tokenizer(c, compact or tiny)

    def encode(texts):
        tokens = [tokenizer.encode(s) for s in texts]
        lengths = np.array([len(s) for s in tokens])
        width = int(np.ceil(lengths.max() / 16) * 16)
        features = []
        for start in range(0, len(tokens), batch_size):
            batch = tokens[start : start + batch_size]
            ids = np.zeros((batch_size, width), np.int32)
            mask = np.zeros_like(ids)
            for i, s in enumerate(batch):
                ids[i, : len(s)] = s
                mask[i, : len(s)] = 1
            features.append(np.asarray(pool(params, ids, mask))[: len(batch)])
        return np.concatenate(features), lengths

    return encode


def scores(head, x, options):
    return ((x @ head["q"]) @ (options @ head["k"]).T) / np.sqrt(128)


def fit(train, val, y, yval, options):
    rng = np.random.default_rng(42)
    head = {
        k: jnp.array(
            rng.normal(0, train.shape[1] ** -0.5, (train.shape[1], 128)), jnp.float32
        )
        for k in ("q", "k")
    }
    opt = optax.adamw(0.001)
    state = opt.init(head)

    def loss(h, x, labels):
        return optax.softmax_cross_entropy_with_integer_labels(
            scores(h, x, options), labels
        ).mean()

    @jax.jit
    def step(h, state, x, labels):
        updates, state = opt.update(jax.grad(loss)(h, x, labels), state, h)
        return optax.apply_updates(h, updates), state

    best_loss = np.inf
    for epoch in range(40):
        for idx in np.array_split(rng.permutation(len(y)), int(np.ceil(len(y) / 128))):
            head, state = step(head, state, train[idx], y[idx])
        v = float(loss(head, val, yval))
        if v < best_loss:
            best, best_epoch, best_loss = head, epoch + 1, v
    return best, best_epoch


def analyze(result, lengths):
    if np.std(lengths) == 0 or np.std(result) == 0:
        return None
    return round(float(np.corrcoef(result, lengths)[0, 1]), 4)


def evaluate(logits, y, lengths, optlen):
    rng = np.random.default_rng(87)
    records = []
    for i, label in enumerate(y):
        others = rng.permutation(np.delete(np.arange(len(optlen)), label))
        for count in (4, 8, 16, len(optlen)):
            choices = np.r_[label, others[: count - 1]]
            # Use canonical catalog order for deterministic ties.
            choices.sort()
            pred = choices[logits[i, choices].argmax()]
            records.append(
                (
                    i,
                    count,
                    int(pred == label),
                    lengths[i],
                    optlen[label],
                    optlen[choices].sum(),
                )
            )
    a = np.array(records)
    summary = {}
    for count in np.unique(a[:, 1]):
        s = a[a[:, 1] == count]
        summary[int(count)] = dict(
            n=len(s),
            accuracy=s[:, 2].mean(),
            prompt_r=analyze(s[:, 2], s[:, 3]),
            correct_option_r=analyze(s[:, 2], s[:, 4]),
            total_option_r=analyze(s[:, 2], s[:, 5]),
            prompt_bins=[
                (len(b), int(b[:, 3].min()), int(b[:, 3].max()), float(b[:, 2].mean()))
                for b in np.array_split(s[s[:, 3].argsort()], 4)
            ],
        )
    return a, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--compact", action="store_true")
    variants.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    output = Path("runs/tiny" if args.tiny else "runs/compact" if args.compact else "runs")
    encode = encoder(compact=args.compact, tiny=args.tiny)
    for name, train, val, test in datasets():
        directory = output / name
        directory.mkdir(exist_ok=True, parents=True)
        names = sorted({label for _, label in train})
        label_id = {s: i for i, s in enumerate(names)}

        # Exclude verbatim cross-split duplicates from model fitting.
        def norm(s):
            return " ".join(s.lower().split())

        held = {norm(s) for s, _ in val + test}
        train = [row for row in train if norm(row[0]) not in held]
        options, optlen = encode([s.replace("_", " ") for s in names])
        x, lengths = encode([s for s, _ in train + val + test])
        y = np.array([label_id[label] for _, label in train + val + test])
        n = len(train)
        end = n + len(val)
        mean = x[:n].mean(0)
        scale = np.maximum(x[:n].std(0), 1e-6)
        om = options.mean(0)
        os = np.maximum(options.std(0), 1e-6)
        x = (x - mean) / scale
        options = (options - om) / os
        head, epoch = fit(x[:n], x[n:end], y[:n], y[n:end], options)
        np.savez(
            directory / "head.npz",
            **head,
            mean=mean,
            scale=scale,
            option_mean=om,
            option_scale=os,
            names=names,
            compact=args.compact, tiny=args.tiny,
        )
        logits = np.asarray(scores(head, x[end:], options))
        records, summary = evaluate(logits, y[end:], lengths[end:], optlen)
        np.savetxt(
            directory / "test.csv",
            records,
            fmt="%d",
            delimiter=",",
            header="row,count,correct,prompt_tokens,correct_option_tokens,all_option_tokens",
            comments="",
        )
        report = dict(dataset=name, train=n, val=len(val), epoch=epoch, results=summary)
        (directory / "result.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
