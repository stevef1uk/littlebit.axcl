#!/usr/bin/env python3
"""Experimental greedy coordinator using bounded, chunked target prefill."""

import argparse
import json
import select
import socket
import struct
import sys
import time
import zlib
from collections import deque


HEADER = struct.Struct("<IHHIIII")
MAGIC = 0x3244424C
HELLO, HELLO_ACK, RESET, RESET_ACK = 0, 1, 2, 3
FORWARD_TOKENS, ERROR, SHUTDOWN, BYE, RESULT_TOKEN = 4, 7, 8, 9, 12
STOP_TOKENS = {151643, 151645}


def send(sock, kind, request=0, payload=b"", flags=0):
    sock.sendall(HEADER.pack(MAGIC, 2, kind, flags, request, len(payload),
                             zlib.crc32(payload)) + payload)


def recv_exact(sock, count):
    parts = bytearray()
    while len(parts) < count:
        part = sock.recv(count - len(parts))
        if not part:
            raise RuntimeError("worker connection closed")
        parts.extend(part)
    return bytes(parts)


def recv(sock):
    magic, version, kind, flags, request, size, crc = HEADER.unpack(
        recv_exact(sock, HEADER.size))
    if magic != MAGIC or version != 2 or size > 256 * 1024 * 1024:
        raise RuntimeError("invalid worker frame")
    payload = recv_exact(sock, size)
    if zlib.crc32(payload) != crc:
        raise RuntimeError("worker frame checksum mismatch")
    return kind, request, flags, payload


def worker_error(payload):
    if len(payload) < 8:
        raise RuntimeError("truncated worker error")
    code, size = struct.unpack_from("<iI", payload)
    if len(payload) != 8 + size:
        raise RuntimeError("invalid worker error length")
    raise RuntimeError(f"worker error {code}: {payload[8:].decode('utf-8')}")


class Cluster:
    def __init__(self, endpoints, max_pos):
        self.sockets = []
        self.info = []
        try:
            for endpoint in endpoints:
                host, port = endpoint.rsplit(":", 1)
                sock = socket.create_connection((host, int(port)), timeout=180)
                sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self.sockets.append(sock)
                name = b"prefill-prototype"
                send(sock, HELLO, payload=struct.pack("<II", 0, len(name)) + name)
                kind, request, _, payload = recv(sock)
                if kind == ERROR:
                    worker_error(payload)
                if kind != HELLO_ACK or request != 0 or len(payload) != 60:
                    raise RuntimeError("invalid worker hello")
                self.info.append(struct.unpack("<13I2f", payload))
            if not self.info:
                raise RuntimeError("no workers")
            first = self.info[0]
            for i, info in enumerate(self.info):
                if (info[0] != (self.info[i - 1][1] if i else 0)
                        or info[1] <= info[0]
                        or info[2] != (i == 0)
                        or info[3] != (i == len(self.info) - 1)
                        or info[4:12] != first[4:12]
                        or info[13:] != first[13:]):
                    raise RuntimeError("invalid or inconsistent worker layout")
            if self.info[-1][1] != first[6]:
                raise RuntimeError("worker layers are incomplete")
            self.vocab = first[10]
            self.layers = first[6]
            self.max_pos = min(first[11], max_pos)
            self.threads = first[12]
        except BaseException:
            self.close()
            raise

    def close(self):
        for sock in self.sockets:
            sock.close()
        self.sockets.clear()

    def wait_on(self, expected, kind, request):
        while True:
            ready, _, _ = select.select(self.sockets, [], [], 180)
            if not ready:
                raise TimeoutError("timed out waiting for workers")
            for sock in ready:
                msg, msg_id, _, payload = recv(sock)
                if msg == ERROR:
                    worker_error(payload)
                if sock is not expected or msg != kind or msg_id != request:
                    raise RuntimeError("unexpected worker response")
                return payload

    def reset(self):
        for sock in self.sockets:
            send(sock, RESET)
        for sock in self.sockets:
            # Reset replies may arrive in any worker order.
            kind, request, _, payload = recv(sock)
            if kind == ERROR:
                worker_error(payload)
            if kind != RESET_ACK or request != 0 or payload:
                raise RuntimeError("invalid reset acknowledgement")

    def forward(self, request, pos, tokens):
        payload = struct.pack("<II", pos, len(tokens))
        payload += struct.pack(f"<{len(tokens)}i", *tokens)
        send(self.sockets[0], FORWARD_TOKENS, request, payload, flags=1)

    def result(self, request, pos):
        payload = self.wait_on(self.sockets[-1], RESULT_TOKEN, request)
        if len(payload) != 8:
            raise RuntimeError("invalid result payload")
        result_pos, token = struct.unpack("<Ii", payload)
        if result_pos != pos or not 0 <= token < self.vocab:
            raise RuntimeError("invalid result position or token")
        return token

    def generate(self, prompt, limit, chunk):
        self.reset()
        started = time.monotonic()
        chunk = chunk or len(prompt)
        pending = deque()
        request = 0
        token = None
        for pos in range(0, len(prompt), chunk):
            batch = prompt[pos:pos + chunk]
            request += 1
            self.forward(request, pos, batch)
            pending.append((request, pos + len(batch) - 1))
            if len(pending) == 2:
                token = self.result(*pending.popleft())
        while pending:
            token = self.result(*pending.popleft())
        prefill_ms = (time.monotonic() - started) * 1000
        output = []
        decode_start = time.monotonic()
        while token not in STOP_TOKENS and len(output) < limit:
            output.append(token)
            print("CHUNK", token, flush=True)
            if len(output) == limit or len(prompt) + len(output) - 1 >= self.max_pos:
                break
            request += 1
            pos = len(prompt) + len(output) - 1
            self.forward(request, pos, [token])
            token = self.result(request, pos)
        decode_ms = (time.monotonic() - decode_start) * 1000
        decoded = max(0, len(output) - 1)
        return {"prompt_tokens": len(prompt), "completion_tokens": len(output),
                "prompt_eval_ms": prefill_ms,
                "decode_ms": decode_ms,
                "decode_tok_s": decoded * 1000 / decode_ms if decode_ms else 0}

    def shutdown(self):
        for sock in self.sockets:
            send(sock, SHUTDOWN)
        for sock in self.sockets:
            kind, request, _, payload = recv(sock)
            if kind == ERROR:
                worker_error(payload)
            if kind != BYE or request != 0 or payload:
                raise RuntimeError("invalid shutdown acknowledgement")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", required=True)
    parser.add_argument("--max-pos", type=int, default=512)
    parser.add_argument("--prefill-chunk", type=int, default=32)
    parser.add_argument("--serve", action="store_true", required=True)
    args = parser.parse_args()
    if args.max_pos <= 0 or args.prefill_chunk < 0 or args.prefill_chunk % 4:
        parser.error("max-pos must be positive; prefill-chunk must be zero or a multiple of four")
    cluster = Cluster(args.workers.split(","), args.max_pos)
    try:
        print("READY", json.dumps({"backend": "distributed", "mode": "greedy",
                                   "max_context": cluster.max_pos,
                                   "layers": cluster.layers, "vocab": cluster.vocab,
                                   "threads": cluster.threads}), flush=True)
        for line in sys.stdin:
            fields = line.split()
            if fields == ["QUIT"]:
                break
            try:
                if len(fields) < 3 or fields[0] != "GEN":
                    raise ValueError("expected GEN count tokens")
                count = int(fields[1])
                prompt = [int(value) for value in fields[2:]]
                if (not 1 <= count <= 2048 or len(prompt) >= cluster.max_pos
                        or any(token < 0 or token >= cluster.vocab for token in prompt)):
                    raise ValueError("invalid generation request")
            except ValueError as exc:
                print("ERROR", exc, flush=True)
                continue
            stats = cluster.generate(prompt, count, args.prefill_chunk)
            print("DONE", json.dumps(stats), flush=True)
        cluster.shutdown()
        print("BYE", flush=True)
    finally:
        cluster.close()


if __name__ == "__main__":
    main()
