"""Write a C header containing a fitted int8 Banking77 student."""

import argparse
import json
from pathlib import Path
import numpy as np


def export(source, output):
    with np.load(source) as model, output.open("w") as f:
        w = model["weights"]
        bins, classes = w.shape
        f.write(f"#define BINS {bins}\n#define CLASSES {classes}\n")
        f.write("static const signed char weights[BINS][CLASSES] = {\n")
        for row in w:
            f.write("{" + ",".join(map(str, row)) + "},\n")
        f.write("};\n")
        for key in ("scale", "bias", "idf"):
            f.write(f"static const float {key}[] = {{\n")
            for row in np.array_split(model[key], (len(model[key]) + 15) // 16):
                f.write(",".join(float(v).hex() + "f" for v in row) + ",\n")
            f.write("};\n")
        f.write(
            "static const char * const names[] = {"
            + ",".join(map(json.dumps, model["names"].tolist()))
            + "};\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("header", type=Path)
    args = parser.parse_args()
    export(args.model, args.header)
