"""GDB timing probe for the experimental rpi58 worker."""

import os
import time

import gdb


output = open(os.environ["LITTLEBIT_GDB_TIMING"], "x", buffering=1)
minimum_position = int(os.environ["LITTLEBIT_GDB_MIN_POS"])
attention_count = 0
attention_ns = 0


class AttentionReturn(gdb.FinishBreakpoint):
    def __init__(self):
        super().__init__(internal=True)
        self.started = time.monotonic_ns()

    def stop(self):
        global attention_count, attention_ns
        attention_count += 1
        attention_ns += time.monotonic_ns() - self.started
        return False


class AttentionEntry(gdb.Breakpoint):
    def __init__(self):
        super().__init__("littlebit::cpu::attention_single", internal=True)
        self.enabled = False

    def stop(self):
        AttentionReturn()
        return False


attention = AttentionEntry()


class ShardReturn(gdb.FinishBreakpoint):
    def __init__(self, pos, batch):
        super().__init__(internal=True)
        self.pos = pos
        self.batch = batch
        self.started = time.monotonic_ns()

    def stop(self):
        attention.enabled = False
        elapsed = time.monotonic_ns() - self.started
        output.write(f"forward_hidden {self.pos} {self.batch} {elapsed / 1e6:.6f} "
                     f"{attention_count} {attention_ns / 1e6:.6f}\n")
        return False


class ShardEntry(gdb.Breakpoint):
    def __init__(self):
        super().__init__("littlebit::cpu::CpuShard::forward_hidden", internal=True)

    def stop(self):
        global attention_count, attention_ns
        frame = gdb.selected_frame()
        pos = int(frame.read_register("x3"))
        if pos >= minimum_position:
            batch = int(frame.read_register("x2"))
            attention_count = 0
            attention_ns = 0
            ShardReturn(pos, batch)
            attention.enabled = True
        return False


ShardEntry()
