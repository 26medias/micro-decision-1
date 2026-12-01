"""Compare a standardized frozen pointer head on the original short Open-Jev task."""

from pathlib import Path
from random import Random
import argparse
import json
import jax
import numpy as np
import optax
from cactus.model.architecture import SimpleAttentionNetwork
from .backbone import decision_tokenizer, load_backbone
from .train import extractor, features, logits, loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--compact", action="store_true")
    variants.add_argument("--tiny", action="store_true")
    args = parser.parse_args()
    output = Path("runs/tiny" if args.tiny else "runs/compact" if args.compact else "runs")
    p, c = load_backbone(args.compact, args.tiny)
    c.dtype = "float32"
    p = jax.device_put(jax.tree.map(lambda v: np.asarray(v, np.float32), p))
    tok = decision_tokenizer(c, args.compact or args.tiny)
    extract = extractor(SimpleAttentionNetwork(c))

    def load(split, count, seed):
        return features(split, count, tok, extract, p, Random(seed))

    train = load("train", 5000, 42)
    val = load("validation", 10000, 43)
    q, k = np.asarray(train[0][:, 0]), np.asarray(train[0][:, 1:])[np.asarray(train[2])]
    means = np.stack([q.mean(0)] + [k.mean(0)] * 8)
    scales = np.maximum(np.stack([q.std(0)] + [k.std(0)] * 8), 1e-6)

    def normalize(batch):
        return ((batch[0] - means) / scales, *batch[1:])

    train, val = normalize(train), normalize(val)
    width = q.shape[1]
    rng = np.random.default_rng(42)
    head = {
        k: jax.numpy.asarray(
            rng.normal(0, width**-0.5, (width, 128)), jax.numpy.float32
        )
        for k in ("query", "key")
    }
    opt = optax.adamw(0.0003)
    state = opt.init(head)

    @jax.jit
    def step(h, s, x, y, m):
        updates, s = opt.update(jax.grad(loss)(h, x, y, m), s, h)
        return optax.apply_updates(h, updates), s

    best_loss = np.inf
    for epoch in range(30):
        for ix in np.array_split(rng.permutation(len(q)), 80):
            head, state = step(head, state, *(a[ix] for a in train))
        v = float(loss(head, *val))
        if v < best_loss:
            best, best_epoch, best_loss = head, epoch + 1, v
    directory = output / "standardized"
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / "head.npz", **best, means=means, scales=scales, compact=args.compact, tiny=args.tiny
    )
    results = {}
    for split, batch in [
        ("validation", val),
        ("test", normalize(load("test", 100000, 44))),
    ]:
        x, y, m = batch
        probs = np.asarray(jax.nn.softmax(logits(best, x, m)))
        result = np.asarray(y)[np.arange(len(y)), probs.argmax(1)] == np.asarray(y).max(
            1
        )
        results[split] = dict(
            n=len(y),
            accuracy=float(result.mean()),
            brier=float(((probs - y) ** 2).sum(1).mean()),
        )
    report = dict(epoch=best_epoch, results=results)
    (directory / "result.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
