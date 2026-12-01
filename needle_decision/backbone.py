"""Load the Needle backbone from training weights or the pinned Cactus archive."""

import hashlib
from pathlib import Path

import numpy as np
from cactus.model.checkpoints import unflatten
from cactus.model.config import TransformerConfig
from cactus.model.export import HADAMARD, read_export
from cactus.model.run import load_checkpoint
from cactus.model.tokenizer import SANTokenizer, get_tokenizer

ARCHIVE = Path("checkpoints/needle3.cact")
ARCHIVE_SHA = "c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38"


def decision_tokenizer(config, compact):
    local = ARCHIVE.with_name("tokenizer.model")
    if compact and local.exists():
        return SANTokenizer(str(local))
    return get_tokenizer(config.vocab_size)


def load_backbone(compact=False):
    if not compact:
        return load_checkpoint("checkpoints/needle3.safetensors")
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != ARCHIVE_SHA:
        raise ValueError("Expected the documented full-depth Needle 3 archive")
    geometry, tensors = read_export(ARCHIVE)
    config = TransformerConfig.from_saved(geometry)
    # Undo the layout changes in cactus.model.export._tensors. read_export
    # already decodes the native codebooks and group norms.
    stream = iter(tensors)
    flat = {"embedding/embedding": next(stream)}
    layers = {}
    for _ in range(config.num_layers):
        block = {"ZCRMSNorm_0/scale": next(stream)}
        for proj in ("q", "k", "v"):
            block[f"self_attn/{proj}_proj/kernel"] = next(stream).T
        for proj in ("q", "k", "v"):
            block[f"self_attn/{proj}_taps"] = next(stream)
        for proj in ("q", "k"):
            block[f"self_attn/{proj}_norm/scale"] = next(stream)
        for proj in ("gate", "out"):
            block[f"self_attn/{proj}_proj/kernel"] = next(stream).T
        block["post_attn_norm/scale"] = next(stream)
        block["attn_gate"] = next(stream).reshape(())
        block["pre_hada_norm/scale"] = next(stream)
        for name in HADAMARD:
            block[f"hadamard_mlp/{name}"] = next(stream)
        for name, value in block.items():
            layers.setdefault(name, []).append(value)
    for name, values in layers.items():
        flat[f"stack/layers/block/{name}"] = np.stack(values)
    for prefix in ("a", "b", "phi"):
        for side in ("pre", "post", "res"):
            value = next(stream)
            if prefix == "phi":
                value = value.reshape(
                    config.num_layers, -1, config.d_model * config.mhc_lanes
                ).transpose(0, 2, 1)
            flat[f"stack/mhc_{prefix}_{side}"] = value
    # JAX constructs these two Hadamard permutations from config.
    next(stream)
    next(stream)
    for site in range(len(config.engram_layers)):
        prefix = f"engrams_{site}"
        flat[f"{prefix}/embedding"] = next(stream).reshape(
            geometry["num_engram_tables"], config.engram_slots, -1
        )
        for proj in ("key", "value"):
            flat[f"{prefix}/{proj}_proj/kernel"] = next(stream).T
        flat[f"{prefix}/taps"] = next(stream)
    flat["stack/final_norm/scale"] = next(stream)
    return unflatten(flat), config
