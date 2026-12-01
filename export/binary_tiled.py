import copy
import onnx
from onnx import helper, TensorProto

base = onnx.load("models/binary_rect_2048x512.onnx")

nodes = []
inputs = []
initializers = []
outputs = []

for tile in range(4):
    prefix = f"tile{tile}_"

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

    outputs.append(rename(base.graph.output[0].name))

nodes.append(
    helper.make_node(
        "AxConcat",
        outputs,
        ["output"],
        name="concat_tiles",
        dim=1
    )
)

graph = helper.make_graph(
    nodes,
    "binary_tiled_2048",
    inputs,
    [
        helper.make_tensor_value_info(
            "output", TensorProto.FLOAT, [1, 2048]
        )
    ],
    initializers
)

model = copy.deepcopy(base)
model.graph.CopyFrom(graph)

onnx.save(model, "models/binary_tiled_2048.onnx")

print("Inputs:", [v.name for v in graph.input])
print("Nodes:", len(graph.node))
print("Saved tiled model")
