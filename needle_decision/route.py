"""Route an utterance using an intent checkpoint and a supplied catalog."""

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from .intent import encoder, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", type=Path)
    parser.add_argument("prompt")
    parser.add_argument("options", nargs="*")
    args = parser.parse_args()
    with np.load(args.head) as head:
        encode = encoder(compact=bool(head.get("compact", False)), tiny=bool(head.get("tiny", False)))
        names = args.options or head["names"].tolist()
        if not args.prompt.strip() or any(not name.strip() for name in names):
            parser.error("Supply nonempty text")
        if len(names) < 2 or len(set(names)) != len(names):
            parser.error("Supply at least two distinct options")
        vectors, _ = encode([args.prompt])
        options, _ = encode([s.replace("_", " ") for s in names])
        vectors = (vectors - head["mean"]) / head["scale"]
        options = (options - head["option_mean"]) / head["option_scale"]
        probs = np.asarray(jax.nn.softmax(scores(head, vectors, options)[0]))
    print(
        json.dumps(
            {
                "choice": names[int(probs.argmax())],
                "probabilities": dict(zip(names, probs.tolist(), strict=True)),
            }
        )
    )


if __name__ == "__main__":
    main()
