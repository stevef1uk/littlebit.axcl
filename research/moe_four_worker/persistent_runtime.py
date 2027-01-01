"""Bounded local persistent expert pool, isolated from production inference."""

import hashlib
import os
import pathlib
import selectors
import socket
import subprocess
import sys
import threading
import time
import uuid

import numpy as np

from persistent_protocol import HEADER, MAGIC, MAX_DATA, MAX_META, VERSION, Math, decode, encode


def collect(sockets, timeout):
    deadline = time.monotonic() + timeout
    buffers = {rank: bytearray() for rank in sockets}
    sizes = {}
    results = {}
    with selectors.DefaultSelector() as selector:
        for rank, sock in sockets.items():
            sock.setblocking(False)
            selector.register(sock, selectors.EVENT_READ, rank)
        while len(results) != len(sockets):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("persistent worker response timeout")
            events = selector.select(remaining)
            if not events:
                raise TimeoutError("persistent worker response timeout")
            for key, _ in events:
                rank = key.data
                chunk = key.fileobj.recv(65536)
                if not chunk:
                    raise RuntimeError(f"persistent worker {rank} exited")
                buffer = buffers[rank]
                buffer.extend(chunk)
                if len(buffer) >= HEADER.size and rank not in sizes:
                    magic, version, meta, data = HEADER.unpack_from(buffer)
                    if (magic != MAGIC or version != VERSION or not 1 <= meta <= MAX_META
                            or data > MAX_DATA):
                        raise ValueError("invalid persistent response header")
                    sizes[rank] = HEADER.size + meta + data
                if rank in sizes and len(buffer) >= sizes[rank]:
                    if len(buffer) != sizes[rank]:
                        raise ValueError("trailing persistent response")
                    results[rank] = decode(buffer)
                    selector.unregister(key.fileobj)
    return results


class PersistentRuntime:
    def __init__(self, checkpoint, fingerprint, library, capacity, timeout=30):
        if type(capacity) is not int or not 1 <= capacity <= 128:
            raise ValueError("capacity must be between 1 and 128 experts per worker")
        if not 0 < timeout <= 120:
            raise ValueError("invalid worker timeout")
        fingerprint.verify(checkpoint)
        self.checkpoint = checkpoint
        self.fingerprint = fingerprint
        self.library = pathlib.Path(library).resolve(strict=True)
        self.capacity = capacity
        self.timeout = timeout
        self.lock = threading.Lock()
        self.math = Math(self.library)
        self.processes = {}
        self.sockets = {}
        self.poisoned = False
        self.closed = False
        self.session = uuid.uuid4().hex
        self.request = 0
        begin = time.perf_counter()
        try:
            self._start()
        except BaseException:
            self._dispose()
            raise
        self.startup_seconds = time.perf_counter() - begin

    def _start(self):
        worker = pathlib.Path(__file__).with_name("persistent_worker.py")
        environment = os.environ.copy()
        environment.update(PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1",
                           OMP_NUM_THREADS="1")
        for rank in range(4):
            parent, child = socket.socketpair()
            try:
                process = subprocess.Popen(
                    [sys.executable, "-u", str(worker), "--fd", str(child.fileno()),
                     "--rank", str(rank), "--capacity", str(self.capacity),
                     "--library", str(self.library), "--root", str(self.fingerprint.root),
                     "--fingerprint", self.fingerprint.digest, "--session", self.session,
                     "--parent", str(os.getpid())],
                    pass_fds=(child.fileno(),), env=environment,
                )
            except BaseException:
                parent.close()
                raise
            finally:
                child.close()
            self.processes[rank] = process
            self.sockets[rank] = parent
        ready = collect(self.sockets, self.timeout)
        for rank, (message, data) in ready.items():
            if (data or message != {
                "type": "ready", "worker": rank, "session": self.session,
                "fingerprint": self.fingerprint.digest, "pid": self.processes[rank].pid
            }):
                raise ValueError("invalid persistent worker startup")

    def _dispose(self, require_success=False):
        for sock in self.sockets.values():
            sock.close()
        self.sockets.clear()
        survivors = {}
        failures = []
        for rank, process in self.processes.items():
            try:
                process.wait(timeout=0.25)
            except subprocess.TimeoutExpired:
                process.terminate()
                try:
                    process.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    try:
                        process.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        survivors[rank] = process
            if require_success and process.returncode not in (0, None):
                failures.append((process.pid, process.returncode))
        self.processes = survivors
        if survivors:
            raise RuntimeError(f"persistent workers survived cleanup: "
                               f"{[process.pid for process in survivors.values()]}")
        if failures:
            raise RuntimeError(f"persistent workers exited unsuccessfully: {failures}")

    def close(self):
        with self.lock:
            if self.closed:
                return
            error = None
            if not self.poisoned:
                try:
                    for sock in self.sockets.values():
                        sock.settimeout(self.timeout)
                        sock.sendall(encode({"type": "stop", "session": self.session}))
                    replies = collect(self.sockets, self.timeout)
                    for rank, (message, data) in replies.items():
                        if data or message != {"type": "stopped", "worker": rank, "session": self.session}:
                            raise ValueError("invalid persistent worker shutdown")
                except (OSError, EOFError, ValueError, RuntimeError) as exc:
                    error = exc
            self._dispose(require_success=not self.poisoned and error is None)
            self.closed = True
            if error is not None:
                raise RuntimeError("persistent worker shutdown failed") from error

    def __enter__(self):
        return self

    def __exit__(self, _type, _value, _traceback):
        self.close()

    def run(self, checkpoint, stages, selected, layer, details=False, test_exit=None):
        with self.lock:
            if self.closed or self.poisoned:
                raise RuntimeError("persistent pool is closed or invalid; create a new pool")
            try:
                return self._run(checkpoint, stages, selected, layer, details, test_exit)
            except BaseException:
                self.poisoned = True
                self._dispose()
                raise

    def _run(self, checkpoint, stages, selected, layer, details, test_exit):
        begin = time.perf_counter()
        if checkpoint is not self.checkpoint:
            raise ValueError("pool is bound to a different checkpoint")
        self.fingerprint.verify(checkpoint)
        config = checkpoint.config
        hidden, intermediate = config["hidden_size"], config["moe_intermediate_size"]
        experts, top_k = config["num_experts"], config["num_experts_per_tok"]
        if type(layer) is not int or not 0 <= layer < config["num_hidden_layers"]:
            raise ValueError("invalid layer")
        if test_exit is not None and (type(test_exit) is not int or not 0 <= test_exit < 4):
            raise ValueError("invalid worker fault")
        input_activations = np.asarray(stages["post_norm"])
        input_logits = np.asarray(stages["router_logits"])
        if (input_activations.ndim != 2 or not 1 <= input_activations.shape[0] <= 64
                or input_activations.shape[1] != hidden or not 1 <= hidden <= 2048
                or not 1 <= intermediate <= 768 or not 1 <= experts <= 128
                or input_logits.shape != (input_activations.shape[0], experts)):
            raise ValueError("invalid activation or router shapes")
        activations = np.ascontiguousarray(input_activations, dtype=np.float32)
        logits = np.ascontiguousarray(input_logits, dtype=np.float32)
        if (logits.shape != (activations.shape[0], experts)
                or not np.isfinite(activations).all()):
            raise ValueError("invalid activation or router shapes")
        plan = self.math.plan(logits, top_k)
        expected_selection = [{expert for token, expert, _ in plan if token == i}
                              for i in range(len(activations))]
        if len(selected) != len(activations) or any(
            len(row) != top_k or set(row) != expected
            for row, expected in zip(selected, expected_selection)
        ):
            raise ValueError("selected experts do not match routing plan")
        locations = {}
        for expert in sorted({expert for _, expert, _ in plan}):
            prefix = f"model.layers.{layer}.mlp.experts.{expert}"
            entries = []
            for projection, shape in (("gate", (intermediate, hidden)), ("up", (intermediate, hidden)),
                                      ("down", (hidden, intermediate))):
                path, offset = checkpoint.location(f"{prefix}.{projection}_proj.weight", shape)
                path = str(path)
                if path not in self.fingerprint.signatures:
                    raise ValueError("expert tensor is outside fingerprinted checkpoint")
                entries.append([path, offset, self.fingerprint.signatures[path]])
            locations[str(expert)] = entries
        payload = activations.astype("<f4", copy=False).tobytes() + logits.astype("<f4", copy=False).tobytes()
        digest = hashlib.sha256(payload).hexdigest()
        self.request += 1
        expected_routes = {}
        send_begin = time.perf_counter()
        for rank, sock in self.sockets.items():
            routes = [[i, token, expert] for i, (token, expert, _) in enumerate(plan)
                      if expert % 4 == rank]
            expected_routes[rank] = routes
            used = {str(expert) for _, _, expert in routes}
            message = {
                "type": "work", "fingerprint": self.fingerprint.digest, "session": self.session,
                "request": self.request, "worker": rank, "layer": layer,
                "tokens": len(activations), "hidden": hidden, "intermediate": intermediate,
                "experts": experts, "top_k": top_k, "routes": routes,
                "locations": {expert: locations[expert] for expert in used}, "data_sha256": digest,
                "test_exit": test_exit == rank,
            }
            sock.settimeout(self.timeout)
            sock.sendall(encode(message, payload))
        send_seconds = time.perf_counter() - send_begin
        collect_begin = time.perf_counter()
        replies = collect(self.sockets, self.timeout)
        collect_seconds = time.perf_counter() - collect_begin
        values = [None] * len(plan)
        hits = misses = 0
        load_seconds = compute_seconds = 0.0
        residents = [0] * 4
        for rank, (reply, data) in replies.items():
            if (set(reply) != {"type", "fingerprint", "session", "request", "worker", "layer",
                               "routes", "hits", "misses", "load_seconds", "compute_seconds",
                               "resident", "data_sha256"}
                    or reply["type"] != "result" or reply["fingerprint"] != self.fingerprint.digest
                    or reply["session"] != self.session
                    or type(reply["request"]) is not int or reply["request"] != self.request
                    or type(reply["worker"]) is not int or reply["worker"] != rank
                    or type(reply["layer"]) is not int or reply["layer"] != layer
                    or not isinstance(reply["routes"], list)
                    or any(not isinstance(route, list) or len(route) != 3
                           or any(type(value) is not int for value in route)
                           for route in reply["routes"])
                    or reply["routes"] != expected_routes[rank]
                    or len(data) != len(expected_routes[rank]) * hidden * 4
                    or hashlib.sha256(data).hexdigest() != reply["data_sha256"]
                    or type(reply["hits"]) is not int or type(reply["misses"]) is not int
                    or reply["hits"] < 0 or reply["misses"] < 0
                    or reply["hits"] + reply["misses"] != len(expected_routes[rank])
                    or type(reply["resident"]) is not int or not 0 <= reply["resident"] <= self.capacity
                    or any(type(reply[key]) not in (int, float) or not np.isfinite(reply[key])
                           or reply[key] < 0 for key in ("load_seconds", "compute_seconds"))):
                raise ValueError("invalid persistent worker response")
            hits += reply["hits"]
            misses += reply["misses"]
            residents[rank] = reply["resident"]
            load_seconds += reply["load_seconds"]
            compute_seconds += reply["compute_seconds"]
            tensors = np.frombuffer(data, dtype="<f4").reshape(len(expected_routes[rank]), hidden)
            if not np.isfinite(tensors).all():
                raise ValueError("non-finite expert result")
            for route, tensor in zip(expected_routes[rank], tensors):
                if values[route[0]] is not None:
                    raise ValueError("duplicate expert result")
                values[route[0]] = tensor
        if any(value is None for value in values):
            raise ValueError("missing expert result")
        self.fingerprint.verify(checkpoint)
        result = np.zeros_like(activations)
        routes = {}
        for (token, expert, weight), tensor in zip(plan, values):
            result[token] += weight * tensor
            if details:
                routes[token, expert] = tensor.copy()
        fields = {
            "cache_hits": [str(hits)], "cache_misses": [str(misses)],
            "weight_load_seconds": [str(load_seconds)], "expert_compute_seconds": [str(compute_seconds)],
            "encode_send_seconds": [str(send_seconds)], "collect_seconds": [str(collect_seconds)],
            "persistent_seconds": [str(time.perf_counter() - begin)],
            "resident_experts": [str(value) for value in residents],
        }
        counts = [len(expected_routes[rank]) for rank in range(4)]
        return result, routes, fields, counts
