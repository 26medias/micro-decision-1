"""Score a single Choice question using a trained head."""

import argparse
import json
import jax
import jax.numpy as jnp
import numpy as np
from cactus.model.architecture import SimpleAttentionNetwork
from .backbone import decision_tokenizer, load_backbone

from .train import encode, extractor, logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("state")
    parser.add_argument("question")
    parser.add_argument("options", nargs="+")
    parser.add_argument("--head", default="runs/frozen/head.npz")
    args = parser.parse_args()
    if not 2 <= len(args.options) <= 8:
        parser.error("Supply 2 through 8 options")
    with np.load(args.head) as head:
        compact = bool(head.get("compact", False))
        tiny = bool(head.get("tiny", False))
        params, config = load_backbone(compact, tiny)
    config.dtype = "float32"
    ids, ends = encode(decision_tokenizer(config, compact or tiny), args.state, args.question, args.options)
    if len(ids) > 256:
        parser.error("Encoded input exceeds the training limit of 256 tokens")
    params = jax.tree.map(lambda v: jnp.asarray(v, jnp.float32), params)
    vectors = extractor(SimpleAttentionNetwork(config))(params, jnp.array([ids]), jnp.array([ends]))
    with np.load(args.head) as head:
        if "means" in head:
            count = vectors.shape[1]
            vectors = (vectors - head["means"][:count]) / head["scales"][:count]
        scores = logits(head, vectors, jnp.ones((1, len(args.options)), dtype=bool))
    probs = np.asarray(jax.nn.softmax(scores)[0])
    print(json.dumps({"choice": args.options[int(probs.argmax())], "probabilities": [
        {"option": name, "probability": float(p)} for name, p in zip(args.options, probs)
    ]}))


if __name__ == "__main__":
    main()
