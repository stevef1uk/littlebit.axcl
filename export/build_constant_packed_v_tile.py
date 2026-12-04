#!/usr/bin/env python3
"""Build a constant-packed binary V128 tile for Objective L12."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "models" / "gate14b_tile_5120x128.onnx"
WEIGHTS = ROOT / "models" / "littlebit_compact_v1" / "layer_01" / "weights.npz"
OUTPUT = ROOT / "models" / "objective_l_constant_packed_v128.onnx"


def main() -> None:
    model = onnx.load(TEMPLATE)
    packed = np.load(WEIGHTS)["gate_V_packed"][:128].astype("<u4").view(np.uint8)
    initializer = numpy_helper.from_array(
        packed.reshape(1, 5, 16384),
        name="packed",
    )
    # Keep only the activation input; the packed tensor is now a constant.
    activation = next(value for value in model.graph.input if value.name == "input")
    del model.graph.input[:]
    model.graph.input.extend([activation])
    model.graph.initializer.append(initializer)
    onnx.save(model, OUTPUT)
    print(f"wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    print(f"packed initializer shape={initializer.dims} bytes={packed.nbytes}")


if __name__ == "__main__":
    main()
