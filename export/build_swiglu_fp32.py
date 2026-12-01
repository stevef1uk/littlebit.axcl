import onnx
from onnx import helper, TensorProto
from pathlib import Path

source = Path("models/swiglu_joint_v1")
target = Path("models/swiglu_fp32_v1")

target.mkdir(parents=True, exist_ok=True)

for branch in ["gate", "up"]:
    for factor in ["V", "U"]:

        filename = f"gate14b_factor_{factor}_joint.onnx"

        candidates = [
            p for p in source.rglob(filename)
            if branch in p.parts
        ]

        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected one graph for {branch}/{factor}, "
                f"found {candidates}"
            )

        m = onnx.load(str(candidates[0]))

        removed = []

        for mm in m.graph.node:

            if mm.op_type != "AxQuantizedMatMul":
                continue

            consumers = [
                n for n in m.graph.node
                if mm.output[0] in n.input
            ]

            assert len(consumers) == 1

            dq = consumers[0]

            assert dq.op_type == "AxDequantizeLinear"

            attrs = {
                "output_dtype": "FP32",
                "output_scales": [1.0],
                "output_zeropoints": [0],
            }

            for i, a in enumerate(mm.attribute):
                if a.name in attrs:
                    mm.attribute[i].CopyFrom(
                        helper.make_attribute(
                            a.name, attrs[a.name]
                        )
                    )

            mm.output[0] = dq.output[0]

            removed.append(dq)

        for dq in removed:
            m.graph.node.remove(dq)

        del m.graph.value_info[:]

        m.graph.output[0].type.tensor_type.elem_type = (
            TensorProto.FLOAT
        )

        outdir = target / branch
        outdir.mkdir(parents=True, exist_ok=True)

        path = outdir / f"gate14b_factor_{factor}_fp32.onnx"

        onnx.save(m, str(path))

        expected = 15 if factor == "V" else 54

        assert len(removed) == expected

        print(
            branch, factor,
            "FP32 MatMuls:", len(removed),
            "Saved:", path
        )

print("PASS")
