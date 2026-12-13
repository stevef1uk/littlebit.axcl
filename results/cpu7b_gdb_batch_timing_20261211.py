"""GDB-only timing probe for the existing CPU worker binary."""

import os
import time

import gdb


output = open(os.environ["LITTLEBIT_GDB_TIMING"], "x", buffering=1)


class ReturnTimer(gdb.FinishBreakpoint):
    def __init__(self, name, batch, started):
        super().__init__(internal=True)
        self.name = name
        self.batch = batch
        self.started = started

    def stop(self):
        elapsed_ms = (time.monotonic_ns() - self.started) / 1_000_000
        output.write(f"{self.name} {self.batch} {elapsed_ms:.6f}\n")
        return False


class EntryTimer(gdb.Breakpoint):
    def __init__(self, name):
        super().__init__(f"littlebit::cpu::CpuShard::{name}", internal=True)
        self.name = name

    def stop(self):
        frame = gdb.selected_frame()
        if self.name == "forward_tokens":
            address = int(frame.read_register("x1"))
            memory = bytes(gdb.selected_inferior().read_memory(address, 16))
            begin = int.from_bytes(memory[:8], "little")
            end = int.from_bytes(memory[8:], "little")
            batch = (end - begin) // 4
        elif self.name in ("forward_hidden", "head_tokens"):
            batch = int(frame.read_register("x2"))
        else:
            batch = 1
        ReturnTimer(self.name, batch, time.monotonic_ns())
        return False


for function in ("forward_tokens", "forward_hidden", "head_logits", "head_tokens"):
    EntryTimer(function)
