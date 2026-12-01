"""Route a banking prompt using the standalone int8 Banking77 student."""

import argparse
from collections import Counter
import re
from zlib import crc32

import numpy as np


def feature_counts(text, bins):
    words = [w.lower() for w in re.findall(r"[A-Za-z0-9]+", text)]
    counts = Counter()

    def add(term):
        counts[crc32(term.encode("ascii")) % bins] += 1

    for i, word in enumerate(words):
        add("w" + word)
        if i:
            add("b" + words[i - 1] + " " + word)
        padded = "^" + word + "$"
        for j in range(len(padded) - 2):
            add("c" + padded[j : j + 3])
    return counts


def predict(model, text):
    counts = feature_counts(text, len(model["idf"]))
    ix = np.array(list(counts), dtype=np.int32)
    weights = (
        np.sqrt(np.array(list(counts.values()), dtype=np.float32)) * model["idf"][ix]
    )
    weights /= max(np.linalg.norm(weights), 1e-9)
    logits = (weights @ model["weights"][ix].astype(np.float32)) * model[
        "scale"
    ] + model["bias"]
    return str(model["names"][logits.argmax()])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt")
    parser.add_argument("--model", default="models/distilled/banking77.npz")
    args = parser.parse_args()
    with np.load(args.model) as archive:
        print(predict(dict(archive), args.prompt))
