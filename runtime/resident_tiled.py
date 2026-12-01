import time
import numpy as np
from axengine._axclrt import axclrt_lib as lib
from axengine._axclrt import axclrt_cffi as ffi


class ResidentWeights:
    def __init__(self, session):
        self.session = session
        self.s = session._sess
        self.inputs = self.s.get_inputs(0)
        self.outputs = self.s.get_outputs(0)
        self.weights_loaded = False

    def check(self, ret, operation):
        if ret != 0:
            raise RuntimeError(
                f"{operation} failed: 0x{ret:08x}"
            )

    def context(self):
        self.check(
            lib.axclrtSetCurrentContext(
                self.s._thread_context[0]
            ),
            "SetCurrentContext"
        )

    def upload(self, name, array):
        array = np.ascontiguousarray(array)

        for i, meta in enumerate(self.inputs):
            if meta.name != name:
                continue

            if (
                list(array.shape) != list(meta.shape)
                or array.dtype != meta.dtype
            ):
                raise ValueError(f"Invalid input: {name}")

            ptr = ffi.new("void **")
            size = ffi.new("uint64_t *")

            self.check(
                lib.axclrtEngineGetInputBufferByIndex(
                    self.s._io[0], i, ptr, size
                ),
                "GetInputBuffer"
            )

            if array.nbytes > size[0]:
                raise ValueError("Input exceeds buffer")

            self.check(
                lib.axclrtMemcpy(
                    ptr[0],
                    ffi.cast("void *", array.ctypes.data),
                    array.nbytes,
                    lib.AXCL_MEMCPY_HOST_TO_DEVICE
                ),
                "Upload " + name
            )
            return

        raise KeyError(name)

    def set_weights(self, packed):
        self.weights_loaded = False
        self.context()
        for name, array in packed.items():
            self.upload(name, array)
        self.weights_loaded = True

    def run(self, x):
        if not self.weights_loaded:
            raise RuntimeError("Weights not uploaded")

        t0 = time.perf_counter()
        self.context()
        self.upload("input", x)
        t1 = time.perf_counter()

        self.check(
            lib.axclrtEngineExecute(
                self.s._model_id[0],
                self.s._context_id[0],
                0,
                self.s._io[0]
            ),
            "Execute"
        )

        t2 = time.perf_counter()
        results = []

        for i, meta in enumerate(self.outputs):
            ptr = ffi.new("void **")
            size = ffi.new("uint64_t *")

            self.check(
                lib.axclrtEngineGetOutputBufferByIndex(
                    self.s._io[0], i, ptr, size
                ),
                "GetOutputBuffer"
            )

            y = np.empty(meta.shape, dtype=meta.dtype)

            if y.nbytes > size[0]:
                raise ValueError("Output exceeds buffer")

            self.check(
                lib.axclrtMemcpy(
                    ffi.cast("void *", y.ctypes.data),
                    ptr[0],
                    y.nbytes,
                    lib.AXCL_MEMCPY_DEVICE_TO_HOST
                ),
                "Download output"
            )

            results.append(y)

        t3 = time.perf_counter()
        self.timings = np.array([
            t1-t0, t2-t1, t3-t2
        ]) * 1000
        return results
