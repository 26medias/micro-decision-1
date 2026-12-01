"""Export the deepest two-bit Needle 3 rung within the backbone byte budget."""

from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

import numpy as np
from cactus.model import export
from cactus.model.config import ladder_layer_indices
from cactus.model.finetune import rung
from cactus.model.run import load_checkpoint

SOURCE = Path("checkpoints/needle3.safetensors")
SOURCE_SHA = "c234c70dccc7a9115e7c41ac2e41d3655fea3b85c245dd898b46179fb90c6c0c"
OUTPUT = Path("models/tiny/needle3.cact")
# Reserve room for all three FP32 heads, SentencePiece, license and runner.
BACKBONE_BUDGET = 11_300_000


def pack_two_bit(weights, bits, group):
    """Use the upstream decoder's group norm, Hadamard basis and CQ2 codebook."""
    assert bits == 2
    padded = np.pad(weights, ((0, 0), (0, -weights.shape[1] % group)))
    rotated = padded.reshape(len(weights), -1, group) @ export._cq_hadamard_np(group)
    norm = np.sqrt(np.sum(rotated ** 2, axis=-1, keepdims=True))
    indices = export._nearest_idx(
        rotated / np.maximum(norm, 1e-12), export._cq_codebook_np(bits, group)
    )
    return export._pack_lsb(indices.reshape(padded.shape), bits), norm[..., 0].astype(np.float16)


def main():
    if sha256(SOURCE.read_bytes()).hexdigest() != SOURCE_SHA:
        raise ValueError("Unexpected Needle 3 training checkpoint")
    params, config = load_checkpoint(str(SOURCE))
    # The decision runner consumes only the backbone and uses a separate tokenizer.
    params = {k: v for k, v in params.items() if not k.endswith("_head")}
    for depth in range(config.num_layers, 1, -1):
        sliced, geometry = rung(params, config, depth)
        with patch.object(export, "_cq_pack", pack_two_bit):
            blob, _ = export._pack_cact(sliced, geometry, 2, 128, tokenizer=None)
        print(depth, len(blob), flush=True)
        if len(blob) <= BACKBONE_BUDGET:
            OUTPUT.parent.mkdir(exist_ok=True, parents=True)
            OUTPUT.write_bytes(blob)
            print(ladder_layer_indices(config, depth), sha256(blob).hexdigest())
            return
    raise ValueError("No rung fits the backbone budget")


if __name__ == "__main__":
    main()
