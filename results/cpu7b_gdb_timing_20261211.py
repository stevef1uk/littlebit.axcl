"""GDB-only timing probe for the existing CPU worker binary."""

import os
import time

import gdb


output = open(os.environ["LITTLEBIT_GDB_TIMING"], "x", buffering=1)


class ReturnTimer(gdb.FinishBreakpoint):
    def __init__(self, name, started):
        super().__init__(internal=True)
        self.name = name
        self.started = started

    def stop(self):
        elapsed_ms = (time.monotonic_ns() - self.started) / 1_000_000
        output.write(f"{self.name} {elapsed_ms:.6f}\n")
        return False


class EntryTimer(gdb.Breakpoint):
    def __init__(self, name):
        super().__init__(f"littlebit::cpu::CpuShard::{name}", internal=True)
        self.name = name

    def stop(self):
        ReturnTimer(self.name, time.monotonic_ns())
        return False


for function in ("forward_tokens", "forward_hidden", "head_logits", "head_tokens"):
    EntryTimer(function)
