import numpy as np
import axengine as axe


class FP32Down:

    SI = 0.09190262109041214
    ZI = 140

    def __init__(
        self,
        model_path=(
            "models/dense_down_fp32_v1/"
            "down_proj_compensated_fp32.axmodel"
        ),
        passes=2,
    ):
        if passes not in (1, 2):
            raise ValueError("passes must be 1 or 2")

        self.passes = passes

        self.session = axe.InferenceSession(
            model_path,
            providers=["AXCLRTExecutionProvider"]
        )

    def scale(self, x):
        pos = max(float(x.max()), 0.0)
        neg = max(float(-x.min()), 0.0)

        return max(
            pos / ((255-self.ZI)*self.SI),
            neg / (self.ZI*self.SI),
            1e-8
        )

    def qdq(self, x):
        return (
            np.clip(
                np.rint(x/self.SI) + self.ZI,
                0, 255
            ) - self.ZI
        ) * self.SI

    def run(self, x):
        residual = np.asarray(
            x, dtype=np.float32
        ).reshape(1, 13824).copy()

        output = np.zeros(
            (1, 5120), dtype=np.float32
        )

        for _ in range(self.passes):

            scale = self.scale(residual)

            quantized = self.qdq(
                residual / scale
            )

            quantized = np.ascontiguousarray(
                quantized, dtype=np.float32
            )

            y = self.session.run(
                None,
                {"input": quantized}
            )[0]

            output += y * scale
            residual -= quantized * scale

        return output
