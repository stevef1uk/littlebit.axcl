#!/usr/bin/env python3
"""Use one coordinator and target cluster for CPU and native NPU drafts."""

import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from tokenizers import Tokenizer

from cpu7b_npu_draft_proto_20261211 import SpecCluster, generate

ROOT = Path.home() / "dev/littlebit.axcl"
CPU_WORKER = (Path.home() / "dev/littlebit.axcl-cpu-build-20261211-1428/"
              "build-cpu-only/littlebit-worker")
NPU_DIR = ROOT / "models/qwen_coder_05b_s4_ctx1024_download_20261211"
NPU_BIN = ROOT / "results/npu05b_native_worker_20261211"
CPU_DIR = ROOT / "models/cpu_draft_05b_int4"


class NativeDraft:
    def __init__(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="littlebit-native-draft-")
        self.proc = None
        self._position = 0
        try:
            vocab = Tokenizer.from_file(str(NPU_DIR / "tokenizer/tokenizer.json")).get_vocab()
            ids = sorted({i for i in vocab.values() if 0 <= i < 151936})
            if not ids:
                raise RuntimeError("empty draft vocabulary")
            valid = Path(self.tmp.name) / "valid_ids.txt"
            valid.write_text("".join(f"{i}\n" for i in ids))
            self.proc = subprocess.Popen(
                [str(NPU_BIN), str(NPU_DIR), str(valid)],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                text=True, bufsize=1,
            )
            if self.proc.stdout.readline().strip() != "READY":
                raise RuntimeError("native NPU draft did not become ready")
        except BaseException:
            self.close()
            raise

    def request(self, text, expect):
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("native draft is not running")
        self.proc.stdin.write(text + "\n")
        self.proc.stdin.flush()
        line = self.proc.stdout.readline()
        fields = line.split()
        if len(fields) != expect or fields[0] not in {"OK", "TOKEN"}:
            raise RuntimeError(f"invalid native draft response: {line!r}")
        return fields

    @property
    def position(self):
        return self._position

    @position.setter
    def position(self, pos):
        fields = self.request(f"ROLLBACK {pos}", 2)
        if fields[0] != "OK" or int(fields[1]) != pos:
            raise RuntimeError("native rollback position mismatch")
        self._position = pos

    def reset(self):
        fields = self.request("RESET", 2)
        if fields != ["OK", "0"]:
            raise RuntimeError("native reset failed")
        self._position = 0

    def prefill(self, tokens):
        fields = self.request("PREFILL " + " ".join(map(str, tokens)), 3)
        if fields[0] != "TOKEN" or int(fields[2]) != len(tokens):
            raise RuntimeError("native prefill position mismatch")
        self._position = int(fields[2])
        return int(fields[1])

    def decode(self, token):
        fields = self.request(f"DECODE {token}", 3)
        if fields[0] != "TOKEN" or int(fields[2]) != self._position + 1:
            raise RuntimeError("native decode position mismatch")
        self._position += 1
        return int(fields[1])

    @staticmethod
    def select_token(token):
        return token

    def close(self):
        try:
            if self.proc is not None:
                if self.proc.poll() is None:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                if self.proc.wait(timeout=45):
                    raise RuntimeError("native NPU draft exited with error")
        finally:
            self.tmp.cleanup()


class CpuDraft:
    def __init__(self):
        self.cluster = None
        self._position = 0
        self.request_id = 0
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        self.proc = subprocess.Popen([
            str(CPU_WORKER), "--model-dir", str(CPU_DIR),
            "--model-config", "qwen2_5_coder_0_5b", "--layers", "0:24",
            "--embed", "--head", "--listen", "127.0.0.1:17975",
            "--threads", "2", "--max-pos", "512", "--name", "cpu-draft",
        ], env=env)
        try:
            deadline = time.monotonic() + 30
            while True:
                if self.proc.poll() is not None:
                    raise RuntimeError("CPU draft worker exited before ready")
                try:
                    self.cluster = SpecCluster(["127.0.0.1:17975"], 512)
                    break
                except ConnectionRefusedError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("CPU draft worker did not listen")
                    time.sleep(0.1)
        except BaseException:
            self.close()
            raise

    @property
    def position(self):
        return self._position

    @position.setter
    def position(self, pos):
        self.request_id += 1
        self.cluster.rollback(self.request_id, pos)
        self._position = pos

    def reset(self):
        self.cluster.reset()
        self._position = 0

    def prefill(self, tokens):
        self.request_id += 1
        self.cluster.forward(self.request_id, self._position, tokens)
        self._position += len(tokens)
        return self.cluster.result(self.request_id, self._position - 1)

    def decode(self, token):
        return self.prefill([token])

    @staticmethod
    def select_token(token):
        return token

    def close(self):
        try:
            if self.cluster is not None:
                self.cluster.shutdown()
                self.cluster.close()
                self.cluster = None
            elif self.proc.poll() is None:
                self.proc.terminate()
            if self.proc.wait(timeout=30):
                raise RuntimeError("CPU draft worker exited with error")
        finally:
            if self.cluster is not None:
                self.cluster.close()


def main():
    cpu = native = target = None
    try:
        native = NativeDraft()
        native.reset()
        first = native.prefill([9707, 1879, 374, 264, 10950, 17847, 13])
        second = native.decode(first)
        third = native.decode(second)
        native.position = 8
        repeated = native.decode(second)
        if (first, second, third, repeated) != (2, 2585, 646, 646):
            raise RuntimeError("native draft failed prefill/decode/rollback parity")
        print("DRAFT_PARITY_PASS", flush=True)
        cpu = CpuDraft()
        target = SpecCluster(["192.168.1.70:17970", "192.168.1.74:17971"], 512)
        print("READY", json.dumps({"mode": "matched_drafts", "max_context": 512}),
              flush=True)
        for line in sys.stdin:
            fields = line.split()
            if fields == ["QUIT"]:
                break
            if len(fields) < 4 or fields[0] != "GEN" or fields[1] not in {"cpu", "npu"}:
                raise ValueError("expected GEN cpu|npu count tokens")
            draft = cpu if fields[1] == "cpu" else native
            output, stats = generate(target, draft, [int(x) for x in fields[3:]],
                                     int(fields[2]))
            print("CHUNK", *output, flush=True)
            stats["completion_tokens"] = len(output)
            print("DONE", json.dumps(stats), flush=True)
        target.shutdown()
        print("BYE", flush=True)
    finally:
        try:
            if target is not None:
                target.close()
            if cpu is not None:
                cpu.close()
        finally:
            if native is not None:
                native.close()


if __name__ == "__main__":
    main()
