"""Compare a standardized frozen pointer head on the original short Open-Jev task."""

from pathlib import Path
from random import Random
import json
import jax
import numpy as np
import optax
from cactus.model.architecture import SimpleAttentionNetwork
from cactus.model.run import load_checkpoint
from cactus.model.tokenizer import get_tokenizer
from .train import extractor, features, logits, loss


def main():
    p, c = load_checkpoint("checkpoints/needle3.safetensors")
    c.dtype = "float32"
    p = jax.device_put(jax.tree.map(lambda v: np.asarray(v, np.float32), p))
    tok = get_tokenizer(c.vocab_size)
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
    directory = Path("runs/standardized")
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(directory / "head.npz", **best, means=means, scales=scales)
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
