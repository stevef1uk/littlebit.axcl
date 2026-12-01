import json
import tarfile
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper

rng = np.random.default_rng(42)

values = np.arange(256, dtype=np.uint32)
shifts = np.arange(8, dtype=np.uint32)

lut = 1.0 - 2.0 * (
    (values[:, None] >> shifts) & 1
).astype(np.float32)

for n in (1024, 16384, 65536, 262144):

    name = f"binary_bulk_{n}"
    count = n // 8

    graph = helper.make_graph(
        [
            helper.make_node(
                "Gather",
                ["lut", "packed"],
                ["unpacked"],
                axis=0
            ),
            helper.make_node(
                "Reshape",
                ["unpacked", "shape"],
                ["output"]
            )
        ],
        name,
        [
            helper.make_tensor_value_info(
                "packed", TensorProto.INT32,
                [1, count]
            )
        ],
        [
            helper.make_tensor_value_info(
                "output", TensorProto.FLOAT,
                [1, n]
            )
        ],
        [
            numpy_helper.from_array(lut, "lut"),
            numpy_helper.from_array(
                np.array([1, n], dtype=np.int64),
                "shape"
            )
        ]
    )

    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=8
    )

    onnx.checker.check_model(model)
    onnx.save(model, f"models/{name}.onnx")

    folder = Path(f"calibration/{name}")
    folder.mkdir(parents=True, exist_ok=True)

    for i in range(16):
        x = rng.integers(
            0, 256,
            size=(1, count),
            dtype=np.int32
        )
        np.save(folder / f"sample_{i:03d}.npy", x)

    archive = Path(f"calibration/{name}.tar")

    with tarfile.open(archive, "w") as tar:
        for p in sorted(folder.glob("*.npy")):
            tar.add(p, arcname=p.name)

    c = json.loads(
        Path("configs/baseline.json").read_text()
    )

    c["quant"]["input_configs"][0].update({
        "tensor_name": "packed",
        "calibration_dataset": str(archive.resolve()),
        "calibration_size": 16
    })

    Path(f"configs/{name}.json").write_text(
        json.dumps(c, indent=2)
    )

    print(name, "READY", "weights:", n)

print("ALL MODELS READY")
