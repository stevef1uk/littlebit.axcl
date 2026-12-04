#!/usr/bin/env python3
"""Create constant-packed V rank controls from validated layer-one factors."""

from pathlib import Path
import re

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "models" / "objective_l_constant_packed_v_full_layer1_unitlut_fp32.onnx"
RANKS = (1024, 2048, 3072, 3584)


def main():
    for rank in RANKS:
        tiles = rank // 256
        model = onnx.load(SOURCE)
        keep = re.compile(r"V_tile(\d{3})")
        nodes = [
            node for node in model.graph.node
            if not (match := keep.search(node.name))
            or int(match.group(1)) < tiles
        ]
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        initializers = [
            value for value in model.graph.initializer
            if not (match := keep.search(value.name))
            or int(match.group(1)) < tiles
        ]
        del model.graph.initializer[:]
        model.graph.initializer.extend(initializers)
        inputs = [
            value for value in model.graph.input
            if not (match := keep.search(value.name))
            or int(match.group(1)) < tiles
        ]
        del model.graph.input[:]
        model.graph.input.extend(inputs)
        concat = next(node for node in model.graph.node if node.op_type == "AxConcat")
        del concat.input[:]
        outputs = []
        for tile in range(tiles):
            prefix = f"V_tile{tile:03d}_output"
            matmul = next(
                node for node in model.graph.node
                if node.name.startswith(prefix)
                and node.op_type == "AxQuantizedMatMul"
            )
            outputs.append(matmul.output[0])
        concat.input.extend(outputs)
        model.graph.output[0].type.tensor_type.shape.dim[1].dim_value = rank
        output = ROOT / "models" / f"objective_l_rank{rank}_v_fp32.onnx"
        onnx.save(model, output)
        print(f"wrote {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
