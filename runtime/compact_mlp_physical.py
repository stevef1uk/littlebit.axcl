"""Reusable physical runtime for compact LittleBit MLP manifests.

This module deliberately keeps factor intermediates on the host.  The
compiled factor graphs are reused while packed weights and layer calibration
are switched explicitly between calls.
"""

import gc
import json
import time
from pathlib import Path

import numpy as np
import axengine as axe

from runtime.compact_down_int4 import CompactDownINT4
from runtime.qwen14b_hybrid_cpu import close_model
from runtime.resident_tiled import ResidentWeights


GAIN = 127.0 * 0.007843137718737125
TILE_WIDTH = 256


def _sha256(path):
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _unpack_bits(packed, rows, columns):
    raw = np.asarray(packed, dtype="<i4").view(np.uint8).reshape(rows, -1)
    return np.unpackbits(raw, axis=1, bitorder="little")[:, :columns]


def _dynamic_codes(values, scale):
    positive = np.maximum(np.max(values, axis=-1, keepdims=True), 0.0)
    negative = np.maximum(np.max(-values, axis=-1, keepdims=True), 0.0)
    multiplier = np.maximum(
        np.maximum(positive / (127.0 * scale), negative / (128.0 * scale)),
        1e-12,
    )
    effective_scale = (multiplier * scale).astype(np.float32)
    codes = np.clip(
        np.rint((values / multiplier) / scale), -128, 127
    ).astype(np.int8)
    return codes, effective_scale


def _static_codes(values, scale):
    return np.clip(np.rint(values / scale), -128, 127).astype(np.int8)


def _silu(values):
    return values / (1.0 + np.exp(-np.clip(values, -80.0, 80.0)))


def _pack_tiles(session, bits):
    packed = {}
    width = bits.shape[0]
    count = 0
    for meta in session.get_inputs():
        if meta.name == "input":
            continue
        prefix, separator, suffix = meta.name.partition("_tile")
        if separator != "_tile" or not suffix.endswith("_packed"):
            raise ValueError(f"Unexpected packed input: {meta.name}")
        tile_index = int(suffix[:-7])
        start = tile_index * TILE_WIDTH
        stop = min(start + TILE_WIDTH, width)
        if start >= width:
            raise ValueError(f"Tile exceeds factor width: {meta.name}")
        tile = bits.T[:, start:stop]
        encoded = np.packbits(tile.reshape(-1), bitorder="little")
        expected = int(np.prod(meta.shape))
        if encoded.size != expected:
            raise ValueError(
                f"{meta.name}: got {encoded.size} bytes, expected {expected}"
            )
        packed[meta.name] = np.ascontiguousarray(
            encoded.reshape(meta.shape), dtype=meta.dtype
        )
        count += 1
    expected_count = (width + TILE_WIDTH - 1) // TILE_WIDTH
    if count != expected_count:
        raise ValueError(f"Found {count} tiles, expected {expected_count}")
    return packed


class CompactManifest:
    """Validated manifest and arrays for one compact layer."""

    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        self.manifest = json.loads(
            (self.directory / "manifest.json").read_text()
        )
        manifest = self.manifest
        if manifest.get("format") != "littlebit_compact_v1":
            raise ValueError("Unsupported compact manifest format")
        self.hidden = int(manifest["hidden_size"])
        self.intermediate = int(manifest["intermediate_size"])
        self.rank = int(manifest["rank"])
        if manifest.get("passes") != [2, 1]:
            raise ValueError("Only two-pass V and one-pass U manifests are supported")
        if manifest.get("binary_encoding") != "int32_lsb_first_0_positive":
            raise ValueError("Unsupported binary factor encoding")
        if manifest.get("down_encoding") != "signed_int4_even_low_nibble":
            raise ValueError("Unsupported down encoding")
        weights_path = self.directory / "weights.npz"
        if _sha256(weights_path) != manifest["weights_sha256"]:
            raise ValueError("Compact weights SHA256 mismatch")
        expected = {}
        for branch in ("gate", "up"):
            expected.update({
                f"{branch}_U_packed": (
                    (self.intermediate, (self.rank + 31) // 32), "int32"
                ),
                f"{branch}_V_packed": (
                    (self.rank, (self.hidden + 31) // 32), "int32"
                ),
            })
            for name, shape in (
                ("u1", (1, self.intermediate)),
                ("u2", (1, self.rank)),
                ("v1", (1, self.rank)),
                ("v2", (1, self.hidden)),
            ):
                expected[f"{branch}_{name}"] = (shape, "float32")
        expected["down_packed"] = (
            (self.hidden, self.intermediate // 2), "uint8"
        )
        expected["down_scales"] = (
            (self.hidden, (self.intermediate + 31) // 32), "float16"
        )
        with np.load(weights_path, allow_pickle=False) as archive:
            if set(archive.files) != set(expected):
                raise ValueError("Compact array names do not match manifest")
            self.arrays = {}
            payload = 0
            for name, (shape, dtype) in expected.items():
                array = np.ascontiguousarray(archive[name])
                if array.shape != shape or str(array.dtype) != dtype:
                    raise ValueError(
                        f"{name}: expected {shape}/{dtype}, got "
                        f"{array.shape}/{array.dtype}"
                    )
                if not np.isfinite(array).all():
                    raise ValueError(f"{name} contains nonfinite values")
                self.arrays[name] = array
                payload += array.nbytes
            if payload != int(manifest["payload_bytes"]):
                raise ValueError("Compact payload byte count mismatch")
        self.weight_bytes = payload
        self.gate_scales = tuple(float(x) for x in manifest["gate_scales"])
        self.up_scales = tuple(float(x) for x in manifest["up_scales"])
        if any(x <= 0 or not np.isfinite(x) for x in self.gate_scales + self.up_scales):
            raise ValueError("Compact calibration scales must be positive and finite")


class _Factor:
    def __init__(self, path):
        self.session = axe.InferenceSession(
            str(path), providers=["AXCLRTExecutionProvider"]
        )
        self.resident = ResidentWeights(self.session)
        self.timings_ms = []

    def set_weights(self, bits):
        packed = _pack_tiles(self.session, bits)
        started = time.perf_counter()
        self.resident.set_weights(packed)
        elapsed = (time.perf_counter() - started) * 1000.0
        return elapsed, sum(value.nbytes for value in packed.values())

    def run(self, value):
        output = self.resident.run(np.ascontiguousarray(value, dtype=np.float32))[0]
        self.timings_ms.append(self.resident.timings.copy())
        if not np.isfinite(output).all():
            raise FloatingPointError("Factor graph produced nonfinite output")
        return output

    def close(self):
        if self.session is not None:
            session = self.session
            self.session = None
            self.resident = None
            close_model(session)
            gc.collect()


class CompactMLPPhysical:
    """Run arbitrary compatible compact manifests through shared factor graphs."""

    def __init__(
        self, model_dir, library_path, graph_calibration, threads=2
    ):
        self.model_dir = Path(model_dir)
        self.library_path = Path(library_path)
        self.graph_calibration = {}
        for branch in ("gate", "up"):
            self.graph_calibration[branch] = graph_calibration.get(
                f"{branch}_scales",
                graph_calibration.get(branch),
            )
            if self.graph_calibration[branch] is None:
                raise ValueError(f"Missing graph calibration for {branch}")
        self.threads = threads
        self.factors = {
            (branch, factor): _Factor(
                self.model_dir / branch / f"gate14b_factor_{factor}_fp32.axmodel"
            )
            for branch in ("gate", "up")
            for factor in ("V", "U")
        }
        self.down = None
        self.layer = None
        self.manifest = None
        self.arrays = None
        self.transfer_bytes = 0
        self.switch_ms = []
        self.switch_history = []

    def load_layer(self, directory):
        """Switch packed weights and all layer-local calibration atomically."""
        candidate = CompactManifest(directory)
        self.manifest = None
        self.arrays = None
        self.layer = None
        self.down = None
        started = time.perf_counter()
        uploads = 0
        upload_bytes = 0
        for branch in ("gate", "up"):
            for factor, rows, columns in (
                ("V", candidate.rank, candidate.hidden),
                ("U", candidate.intermediate, candidate.rank),
            ):
                bits = _unpack_bits(
                    candidate.arrays[f"{branch}_{factor}_packed"],
                    rows,
                    columns,
                )
                elapsed, transferred = self.factors[(branch, factor)].set_weights(bits)
                uploads += 1
                upload_bytes += transferred
                del bits
        self.arrays = candidate.arrays
        self.manifest = candidate
        self.layer = candidate.manifest["layer"]
        if self.down is not None:
            self.down = CompactDownINT4(
                self.library_path,
                candidate.arrays["down_packed"],
                candidate.arrays["down_scales"],
                threads=self.threads,
            )
        self.transfer_bytes += upload_bytes
        elapsed = (time.perf_counter() - started) * 1000.0
        self.switch_ms.append(elapsed)
        self.switch_history.append({
            "layer": self.layer,
            "milliseconds": elapsed,
            "factor_uploads": uploads,
            "weight_bytes": upload_bytes,
            "state_reset": True,
        })
        return self.switch_history[-1].copy()

    def set_down_kernel(self, library_path):
        if self.manifest is None:
            raise RuntimeError("Load a compact layer before setting down kernel")
        self.library_path = Path(library_path)
        self.down = CompactDownINT4(
            self.library_path,
            self.manifest.arrays["down_packed"],
            self.manifest.arrays["down_scales"],
            threads=self.threads,
        )

    def forward(self, x):
        if self.manifest is None or self.down is None:
            raise RuntimeError("Layer and down kernel must be loaded")
        x = np.ascontiguousarray(x, dtype=np.float32).reshape(self.manifest.hidden)
        outputs = {}
        for branch, scales in (
            ("gate", self.manifest.gate_scales),
            ("up", self.manifest.up_scales),
        ):
            arrays = self.manifest.arrays
            v2 = arrays[f"{branch}_v2"]
            rank_scale = arrays[f"{branch}_v1"] * arrays[f"{branch}_u2"]
            v_input = x.reshape(1, -1) * v2
            first, first_scale = _dynamic_codes(v_input, scales[0])
            first_value = first.astype(np.float32) * first_scale
            second, second_scale = _dynamic_codes(
                v_input - first_value, scales[0]
            )
            v_output = np.zeros((1, self.manifest.rank), dtype=np.float32)
            graph_scale = float(self.graph_calibration[branch]["V_input"])
            for codes, effective_scale in (
                (first, first_scale), (second, second_scale)
            ):
                graph_output = self.factors[(branch, "V")].run(
                    codes.astype(np.float32) * graph_scale
                )
                v_output += graph_output * (effective_scale / graph_scale)
            u_codes = _static_codes(v_output * rank_scale, scales[1])
            graph_scale = float(self.graph_calibration[branch]["U_input"])
            u_output = self.factors[(branch, "U")].run(
                u_codes.astype(np.float32) * graph_scale
            )
            outputs[branch] = (
                u_output * (scales[1] / graph_scale)
                * arrays[f"{branch}_u1"]
            ).reshape(-1)
        hidden = _silu(outputs["gate"]) * outputs["up"]
        return self.down.matvec(hidden)

    def close(self):
        for factor in self.factors.values():
            factor.close()
        self.factors.clear()
        self.down = None
        self.manifest = None
        self.arrays = None
        self.layer = None
