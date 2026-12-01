"""Train a pointer head on cached hidden states from the full frozen Needle backbone."""

import argparse
import json
import math
from pathlib import Path
from random import Random

import jax
import jax.numpy as jnp
import numpy as np
import optax
from cactus.model.architecture import SimpleAttentionNetwork, Stack
from cactus.model.run import load_checkpoint
from cactus.model.tokenizer import get_tokenizer

from .data import iter_choices


def encode(tokenizer, state, question, options):
    ids = tokenizer.encode(f"State: {state}\nQuestion: {question}")
    ends = []
    for option in options:
        ids.extend(tokenizer.encode(f"\nOption: {option}\n[END]"))
        ends.append(len(ids) - 1)
    ids.extend(tokenizer.encode("\n[DECIDE]"))
    return ids, [len(ids) - 1, *ends]


def extractor(model):
    @jax.jit
    def extract(params, ids, positions):
        _, aux = model.apply(
            {"params": params}, ids,
            capture_intermediates=lambda module, method: isinstance(module, Stack) and method == "__call__",
            mutable=["intermediates"],
        )
        hidden = aux["intermediates"]["stack"]["__call__"][0][0]
        return hidden[jnp.arange(len(ids))[:, None], positions]
    return extract


def features(split, limit, tokenizer, extract, params, rng, length=256, batch=8):
    rows = list(iter_choices(split))
    rng.shuffle(rows)
    encoded, targets = [], []
    for row in rows:
        if len(row.options) > 8:
            continue
        row = row.shuffled(rng)
        ids, ends = encode(tokenizer, row.state, row.question, row.options)
        if len(ids) > length:
            continue
        encoded.append((ids, ends))
        targets.append(row.target)
        if len(encoded) == limit:
            break
    if not encoded:
        raise ValueError(f"No eligible examples in {split}")
    vectors = []
    for offset in range(0, len(encoded), batch):
        tokens = np.full((batch, length), tokenizer.pad_token_id, np.int32)
        positions = np.zeros((batch, 9), np.int32)
        for i, (ids, ends) in enumerate(encoded[offset:offset + batch]):
            tokens[i, :len(ids)] = ids
            positions[i, :len(ends)] = ends
        vectors.append(np.asarray(extract(params, tokens, positions))[:min(batch, len(encoded)-offset)])
    labels = np.zeros((len(encoded), 8), np.float32)
    mask = np.zeros_like(labels, dtype=bool)
    for i, target in enumerate(targets):
        labels[i, :len(target)] = target
        mask[i, :len(target)] = True
    return tuple(map(jnp.asarray, (np.concatenate(vectors), labels, mask)))


def logits(head, vectors, mask):
    query = vectors[:, 0] @ head["query"]
    keys = vectors[:, 1:] @ head["key"]
    scores = jnp.einsum("bd,bkd->bk", query, keys) / math.sqrt(query.shape[-1])
    return jnp.where(mask, scores, -1e9)


def loss(head, vectors, labels, mask):
    return optax.softmax_cross_entropy(logits(head, vectors, mask), labels).mean()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=5000)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--output", type=Path, default=Path("runs/frozen/head.npz"))
    args = parser.parse_args()
    if min(args.rows, args.epochs) < 1:
        parser.error("rows and epochs must be positive")
    params, config = load_checkpoint("checkpoints/needle3.safetensors")
    config.dtype = "float32"
    params = jax.device_put(jax.tree.map(lambda v: np.asarray(v, np.float32), params))
    tokenizer = get_tokenizer(config.vocab_size)
    extract = extractor(SimpleAttentionNetwork(config))
    print(jax.devices(), flush=True)
    train = features("train", args.rows, tokenizer, extract, params, Random(42))
    valid = features("validation", 10000, tokenizer, extract, params, Random(43))
    print(f"Eligible examples used: train={len(train[0])} validation={len(valid[0])}", flush=True)
    rng = np.random.default_rng(42)
    width = train[0].shape[-1]
    head = {k: jnp.asarray(rng.normal(0, width**-0.5, (width, 128)), jnp.float32)
            for k in ("query", "key")}
    optimizer = optax.adam(0.001)
    state = optimizer.init(head)

    @jax.jit
    def update(head, state, vectors, labels, mask):
        gradient = jax.grad(loss)(head, vectors, labels, mask)
        updates, state = optimizer.update(gradient, state, head)
        return optax.apply_updates(head, updates), state

    best = float("inf")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        indices = rng.permutation(len(train[0]))
        for start in range(0, len(indices), 64):
            batch = indices[start:start + 64]
            head, state = update(head, state, *(a[batch] for a in train))
        vectors, labels, mask = valid
        prediction = jax.nn.softmax(logits(head, vectors, mask))
        nll = float(loss(head, *valid))
        print(json.dumps(dict(epoch=epoch+1, validation_loss=nll,
              accuracy=float((labels[jnp.arange(len(labels)), prediction.argmax(1)] == labels.max(1)).mean()),
              brier=float(((prediction-labels)**2).sum(1).mean()))), flush=True)
        if nll < best:
            best = nll
            np.savez(args.output, **head)


if __name__ == "__main__":
    main()
