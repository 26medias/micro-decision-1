"""Build the offline model bundle from the pinned archive and fitted compact heads."""

import argparse
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import hashlib

from cactus.model.tokenizer import get_tokenizer

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiny", action="store_true", help="Package the six-layer CQ2 model")
    args = parser.parse_args()
    variant = "tiny" if args.tiny else "compact"
    backbone = "models/tiny/needle3.cact" if args.tiny else "checkpoints/needle3.cact"
    guide = "TINY.md" if args.tiny else "COMPACT.md"
    limit = 14_000_000 if args.tiny else 50_000_000
    files = {
        backbone: ROOT / backbone,
        "checkpoints/tokenizer.model": Path(get_tokenizer().model_path),
        "NEEDLE-LICENSE": ROOT / "checkpoints/NEEDLE-LICENSE",
        guide: ROOT / guide,
    }
    if args.tiny:
        files["NEEDLE-LICENSE"] = ROOT / "models/tiny/NEEDLE-LICENSE"
    for name in ("banking77", "clinc150", "standardized"):
        files[f"models/{variant}/{name}.npz"] = ROOT / f"models/{variant}/{name}.npz"
    for name in ("__init__", "backbone", "data", "intent", "route", "train", "predict"):
        files[f"needle_decision/{name}.py"] = ROOT / f"needle_decision/{name}.py"
    for name, digest in {
        backbone: "58e65792a9de8231b1eea986dd9fddf03e0457c8b32447d45ee9cd59e77c947e" if args.tiny else "c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38",
        "checkpoints/tokenizer.model": "97dfd5666620b19875deba9e55953d312364e7763bd08bee428b94f1b9491b25",
    }.items():
        if hashlib.sha256(files[name].read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {name}")
    total = sum(path.stat().st_size for path in files.values())
    if total > limit:
        raise ValueError(f"Unpacked bundle exceeds budget: {total:,} bytes")
    output = ROOT / f"runs/needle-decision-{variant}.zip"
    output.parent.mkdir(exist_ok=True)
    staging = output.with_suffix(".tmp")
    with ZipFile(staging, "w", compression=ZIP_DEFLATED) as archive:
        for name, path in files.items():
            archive.write(path, name)
    staging.replace(output)
    print(f"{total:,} bytes unpacked; {output.stat().st_size:,} bytes in {output}")


if __name__ == "__main__":
    main()
