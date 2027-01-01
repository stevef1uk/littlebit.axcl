"""Content fingerprinting for an immutable checkpoint snapshot."""

import copy
import hashlib
import os
import pathlib
import time


def signature(stat):
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


class CheckpointFingerprint:
    def __init__(self, checkpoint):
        begin = time.perf_counter()
        self.root = pathlib.Path(checkpoint.path).resolve(strict=True)
        self.mapping = dict(checkpoint.weights)
        self.config = copy.deepcopy(checkpoint.config)
        names = sorted({"config.json", "model.safetensors.index.json", *checkpoint.weights.values()})
        if any(pathlib.Path(name).name != name for name in names):
            raise ValueError("invalid checkpoint filename")
        self.signatures = {}
        overall = hashlib.sha256()
        for name in names:
            path = (self.root / name).resolve(strict=True)
            if path.parent != self.root:
                raise ValueError("checkpoint file outside snapshot")
            hasher = hashlib.sha256()
            with path.open("rb") as stream:
                before = signature(os.fstat(stream.fileno()))
                while True:
                    chunk = stream.read(1024 * 1024)
                    if not chunk:
                        break
                    hasher.update(chunk)
                after = signature(os.fstat(stream.fileno()))
            if before != after or signature(path.stat()) != after:
                raise ValueError(f"checkpoint changed while fingerprinting: {name}")
            self.signatures[str(path)] = after
            encoded = name.encode("utf-8")
            overall.update(len(encoded).to_bytes(4, "little"))
            overall.update(encoded)
            overall.update(hasher.digest())
        self.digest = overall.hexdigest()
        self.seconds = time.perf_counter() - begin

    def verify(self, checkpoint):
        if pathlib.Path(checkpoint.path).resolve(strict=True) != self.root:
            raise ValueError("checkpoint does not match fingerprint")
        if checkpoint.weights != self.mapping or checkpoint.config != self.config:
            raise ValueError("checkpoint metadata changed after fingerprinting")
        for path, expected in self.signatures.items():
            if signature(os.stat(path)) != expected:
                raise ValueError(f"checkpoint changed after fingerprinting: {path}")
