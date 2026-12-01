import copy
import onnx
from onnx import helper, TensorProto

for factor, K, N in (
    ("V", 5120, 3712),
    ("U", 3712, 13824),
):
    nodes = []
    inputs = []
    initializers = []
    outputs = []

    for tile, start in enumerate(range(0, N, 256)):
        width = min(256, N-start)

        base = onnx.load(
            f"models/gate14b_tile_{K}x{width}.onnx"
        )

        prefix = f"{factor}_tile{tile:03d}_"

        def rename(name):
            if name == "input" or not name:
                return name
            return prefix + name

        for v in base.graph.input:
            if v.name == "input" and tile != 0:
                continue
            v = copy.deepcopy(v)
            v.name = rename(v.name)
            inputs.append(v)

        for t in base.graph.initializer:
            t = copy.deepcopy(t)
            t.name = rename(t.name)
            initializers.append(t)

        for node in base.graph.node:
            node = copy.deepcopy(node)
            node.name = prefix + node.name

            for i in range(len(node.input)):
                node.input[i] = rename(node.input[i])

            for i in range(len(node.output)):
                node.output[i] = rename(node.output[i])

            nodes.append(node)

        outputs.append(
            rename(base.graph.output[0].name)
        )

    nodes.append(
        helper.make_node(
            "AxConcat",
            outputs,
            ["output"],
            name="concat_tiles",
            dim=1
        )
    )

    name = f"gate14b_factor_{factor}"

    graph = helper.make_graph(
        nodes,
        name,
        inputs,
        [helper.make_tensor_value_info(
            "output", TensorProto.FLOAT, [1,N]
        )],
        initializers
    )

    model = copy.deepcopy(base)
    model.graph.CopyFrom(graph)

    onnx.save(model, f"models/{name}.onnx")

    print(name)
    print("  Tiles:", len(outputs))
    print("  Inputs:", len(inputs))
    print("  Nodes:", len(nodes))
