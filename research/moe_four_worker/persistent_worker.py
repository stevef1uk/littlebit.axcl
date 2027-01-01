#!/usr/bin/env python3
"""Single isolated worker for the persistent MoE experiment."""

import argparse
import collections
import ctypes
import hashlib
import os
import pathlib
import socket
import time

import numpy as np

from persistent_checkpoint import signature
from persistent_protocol import Math, encode, receive
from qwen3_checkpoint_demo import read_bf16


class Worker:
    def __init__(self, rank, capacity, library, root, fingerprint, session):
        self.rank = rank
        self.capacity = capacity
        self.math = Math(library)
        self.root = pathlib.Path(root).resolve(strict=True)
        self.fingerprint = fingerprint
        self.session = session
        self.last_request = 0
        self.cache = collections.OrderedDict()

    def load(self, layer, expert, locations, hidden, intermediate):
        if not isinstance(locations, list) or len(locations) != 3:
            raise ValueError("invalid expert locations")
        parsed = []
        for item in locations:
            if not isinstance(item, list) or len(item) != 3:
                raise ValueError("invalid tensor location")
            path = pathlib.Path(item[0]).resolve(strict=True)
            offset = item[1]
            expected = tuple(item[2])
            if (path.parent != self.root or not isinstance(offset, int) or offset < 0
                    or len(expected) != 5 or signature(path.stat()) != expected):
                raise ValueError("checkpoint identity or tensor location changed")
            parsed.append((path, offset, expected))
        key = (self.fingerprint, layer, expert)
        descriptor = tuple(parsed)
        if key in self.cache:
            previous, weights = self.cache.pop(key)
            if previous != descriptor:
                raise ValueError("expert identity changed")
            self.cache[key] = (previous, weights)
            return weights, True
        if len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)
        weights = []
        for (path, offset, expected), shape in zip(
            parsed, ((intermediate, hidden), (intermediate, hidden), (hidden, intermediate))
        ):
            matrix = read_bf16((path, offset), shape)
            if signature(path.stat()) != expected:
                raise ValueError("checkpoint changed during expert loading")
            weights.append(matrix)
        self.cache[key] = (descriptor, weights)
        return weights, False

    def run(self, message, data):
        required = {"type", "fingerprint", "session", "request", "worker", "layer",
                    "tokens", "hidden", "intermediate", "experts", "top_k",
                    "routes", "locations", "data_sha256", "test_exit"}
        if set(message) != required or message["type"] != "work":
            raise ValueError("invalid work message")
        if (message["fingerprint"] != self.fingerprint or message["session"] != self.session
                or type(message["worker"]) is not int or message["worker"] != self.rank
                or type(message["request"]) is not int or message["request"] != self.last_request + 1):
            raise ValueError("invalid request identity")
        layer, tokens = message["layer"], message["tokens"]
        hidden, intermediate = message["hidden"], message["intermediate"]
        experts, top_k = message["experts"], message["top_k"]
        if (any(type(value) is not int for value in (layer, tokens, hidden, intermediate, experts, top_k))
                or layer < 0 or not 1 <= tokens <= 64 or not 1 <= hidden <= 2048
                or not 1 <= intermediate <= 768 or not 1 <= experts <= 128
                or not 1 <= top_k <= min(8, experts)
                or type(message["test_exit"]) is not bool
                or len(data) != 4 * tokens * (hidden + experts)
                or hashlib.sha256(data).hexdigest() != message["data_sha256"]):
            raise ValueError("invalid request dimensions or payload")
        values = np.frombuffer(data, dtype="<f4")
        activations = values[:tokens * hidden].reshape(tokens, hidden)
        logits = values[tokens * hidden:].reshape(tokens, experts)
        if not np.isfinite(activations).all():
            raise ValueError("non-finite activation")
        plan = self.math.plan(logits, top_k)
        expected = [[index, token, expert] for index, (token, expert, _) in enumerate(plan)
                    if expert % 4 == self.rank]
        if (not isinstance(message["routes"], list)
                or any(not isinstance(route, list) or len(route) != 3
                       or any(type(value) is not int for value in route)
                       for route in message["routes"])
                or message["routes"] != expected):
            raise ValueError("work does not match original routing plan")
        used = {str(expert) for _, _, expert in expected}
        if not isinstance(message["locations"], dict) or set(message["locations"]) != used:
            raise ValueError("invalid expert location set")
        if message["test_exit"] and expected:
            os._exit(23)
        results, hits, misses = [], 0, 0
        load_seconds = compute_seconds = 0.0
        for _, token, expert in expected:
            begin = time.perf_counter()
            weights, hit = self.load(layer, expert, message["locations"][str(expert)],
                                     hidden, intermediate)
            load_seconds += time.perf_counter() - begin
            hits += int(hit)
            misses += int(not hit)
            begin = time.perf_counter()
            results.append(self.math.expert(weights, activations[token]))
            compute_seconds += time.perf_counter() - begin
        result = np.stack(results).astype("<f4", copy=False).tobytes() if results else b""
        self.last_request = message["request"]
        return {
            "type": "result", "fingerprint": self.fingerprint, "session": self.session,
            "request": self.last_request, "worker": self.rank, "layer": layer,
            "routes": expected, "hits": hits, "misses": misses,
            "load_seconds": load_seconds, "compute_seconds": compute_seconds,
            "resident": len(self.cache), "data_sha256": hashlib.sha256(result).hexdigest(),
        }, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fd", type=int, required=True)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument("--capacity", type=int, required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--root", required=True)
    parser.add_argument("--fingerprint", required=True)
    parser.add_argument("--session", required=True)
    parser.add_argument("--parent", type=int, required=True)
    args = parser.parse_args()
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(1, 9, 0, 0, 0) != 0 or os.getppid() != args.parent:
        raise RuntimeError("parent death protection failed")
    if not 0 <= args.rank < 4 or args.capacity < 1:
        raise ValueError("invalid worker configuration")
    worker = Worker(args.rank, args.capacity, args.library, args.root, args.fingerprint, args.session)
    sock = socket.socket(fileno=args.fd)
    try:
        sock.sendall(encode({"type": "ready", "worker": args.rank, "session": args.session,
                             "fingerprint": args.fingerprint, "pid": os.getpid()}))
        while True:
            try:
                message, data = receive(sock)
            except (EOFError, ConnectionResetError):
                break
            if message == {"type": "stop", "session": args.session} and not data:
                sock.sendall(encode({"type": "stopped", "worker": args.rank, "session": args.session}))
                break
            response, result = worker.run(message, data)
            try:
                sock.sendall(encode(response, result))
            except (BrokenPipeError, ConnectionResetError):
                break
    finally:
        sock.close()


if __name__ == "__main__":
    main()
