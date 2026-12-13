"""GDB-only timing probe for two speculative target verification batches."""

import os
import time

import gdb


output = open(os.environ["LITTLEBIT_GDB_TIMING"], "x", buffering=1)
minimum_position = int(os.environ["LITTLEBIT_GDB_MIN_POS"])
remaining = 2
records = []


class MatmulReturn(gdb.FinishBreakpoint):
    def __init__(self, in_features, out_features, batch):
        super().__init__(internal=True)
        self.shape = (in_features, out_features, batch)
        self.started = time.monotonic_ns()

    def stop(self):
        records.append((*self.shape, time.monotonic_ns() - self.started))
        return False


class MatmulEntry(gdb.Breakpoint):
    def __init__(self):
        super().__init__("littlebit::cpu::int4_matmul_neon", internal=True)
        self.enabled = False

    def stop(self):
        frame = gdb.selected_frame()
        MatmulReturn(int(frame.read_register("x3")),
                     int(frame.read_register("x4")),
                     int(frame.read_register("x5")))
        return False


matmul = MatmulEntry()


class ShardReturn(gdb.FinishBreakpoint):
    def __init__(self, pos, batch):
        super().__init__(internal=True)
        self.pos = pos
        self.batch = batch
        self.started = time.monotonic_ns()

    def stop(self):
        matmul.enabled = False
        elapsed = time.monotonic_ns() - self.started
        output.write(f"SHARD {self.pos} {self.batch} {elapsed / 1e6:.6f}\n")
        for in_features, out_features, batch, ns in records:
            output.write(f"MATMUL {self.pos} {in_features} {out_features} "
                         f"{batch} {ns / 1e6:.6f}\n")
        return False


class ShardEntry(gdb.Breakpoint):
    def __init__(self):
        super().__init__("littlebit::cpu::CpuShard::forward_hidden", internal=True)

    def stop(self):
        global remaining
        frame = gdb.selected_frame()
        pos = int(frame.read_register("x3"))
        if pos >= minimum_position and remaining:
            remaining -= 1
            records.clear()
            ShardReturn(pos, int(frame.read_register("x2")))
            matmul.enabled = True
        return False


ShardEntry()
