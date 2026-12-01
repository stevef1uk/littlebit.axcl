from pathlib import Path

import numpy as np
import axengine as axe


class ResidualDown:

    INPUT_SCALE = np.float32(0.09190262109041214)
    INPUT_ZP = 140

    OUTPUT_SCALE = np.float32(0.040150437504053116)
    OUTPUT_ZP = 116

    def __init__(
        self,
        model_path=(
            "models/dense_down_v1/"
            "down_proj_compensated_int8.axmodel"
        ),
        headroom=(2.0, 16.0)
    ):

        self.headroom = tuple(headroom)

        self.session = axe.InferenceSession(
            str(Path(model_path)),
            providers=["AXCLRTExecutionProvider"]
        )

        inputs = self.session.get_inputs()
        outputs = self.session.get_outputs()

        assert len(inputs) == 1
        assert len(outputs) == 1

        assert tuple(inputs[0].shape) == (1, 13824)
        assert tuple(outputs[0].shape) == (1, 5120)

        self.input_name = inputs[0].name

    def execute(self, x):

        x = np.ascontiguousarray(
            x, dtype=np.float32
        )

        return self.session.run(
            None,
            {self.input_name: x}
        )[0].copy()

    def run(self, x):

        x = np.asarray(
            x, dtype=np.float32
        ).reshape(1, 13824)

        residual = x.copy()

        output = np.zeros(
            (1, 5120), dtype=np.float32
        )

        si = self.INPUT_SCALE
        zi = self.INPUT_ZP

        for headroom in self.headroom:

            pos = max(float(residual.max()), 0.0)
            neg = max(float(-residual.min()), 0.0)

            scale = np.float32(
                max(
                    pos / ((255 - zi) * float(si)),
                    neg / (zi * float(si)),
                    1e-8
                ) * headroom
            )

            normalized = residual / scale

            q = np.clip(
                np.rint(normalized / si) + zi,
                0, 255
            )

            quantized = np.ascontiguousarray(
                (q - zi) * si,
                dtype=np.float32
            )

            # Execute the same resident AXModel.
            y = self.execute(quantized)

            output += y * scale

            residual -= quantized * scale

        return output
