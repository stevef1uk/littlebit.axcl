import numpy as np
import axengine as axe

from runtime.resident_tiled import ResidentWeights


class PackedGate14B:

    def __init__(self):
        self.sessions = {}
        self.factors = {}

        with np.load(
            "models/real_qat_v1/gate14b_tiled_weights.npz"
        ) as data:

            self.v2 = data["v2"].copy()
            self.u1 = data["u1"].copy()
            self.rank_scale = data["rank_scale"].copy()

            for factor in ("V", "U"):
                print(f"Loading factor {factor}", flush=True)

                session = axe.InferenceSession(
                    f"models/swiglu_joint_v1/gate/gate14b_factor_{factor}_joint.axmodel",
                    providers=["AXCLRTExecutionProvider"]
                )

                resident = ResidentWeights(session)
                packed = {}

                for meta in session.get_inputs():
                    if meta.name == "input":
                        continue

                    key = meta.name.removesuffix("_packed")

                    packed[meta.name] = np.ascontiguousarray(
                        data[key].reshape(meta.shape),
                        dtype=np.uint8
                    )

                resident.set_weights(packed)

                self.sessions[factor] = session
                self.factors[factor] = resident

                size = sum(a.nbytes for a in packed.values())

                print(
                    f"  Resident buffers: {len(packed)}"
                )
                print(
                    f"  Packed MiB: {size/1048576:.6f}"
                )

    def run(self, x):
        x = np.ascontiguousarray(
            x * self.v2, dtype=np.float32
        )

        v = self.factors["V"].run(x)[0]

        h = np.ascontiguousarray(
            v * self.rank_scale, dtype=np.float32
        )

        u = self.factors["U"].run(h)[0]

        return u * self.u1
