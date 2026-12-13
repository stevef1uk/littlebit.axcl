#!/usr/bin/env python3
"""Experimental comparison of speculative draft widths on the existing cluster."""

import json
import sys

from cpu7b_native_draft_compare_worker_20261211 import NativeDraft
from cpu7b_npu_draft_proto_20261211 import SpecCluster, generate
from cpu7b_parallel_prefill_20261211 import prefill


def main():
    draft = target = None
    try:
        draft = NativeDraft()
        target = SpecCluster(["192.168.1.70:17970", "192.168.1.74:17971"], 512)
        print("READY", json.dumps({"mode": "spec_width", "max_context": target.max_pos}),
              flush=True)
        for line in sys.stdin:
            fields = line.split()
            if fields == ["QUIT"]:
                break
            if len(fields) < 4 or fields[0] != "GEN":
                raise ValueError("expected GEN draft_width count tokens")

            def selected_prefill(cluster, model, prompt):
                return prefill(cluster, model, prompt, pipelined=True, concurrent=True)

            overlap = fields[1].startswith("overlap")
            width = fields[1][7:] if overlap else fields[1]
            output, stats = generate(target, draft, [int(x) for x in fields[3:]],
                                     int(fields[2]), prefill_fn=selected_prefill,
                                     draft_width=int(width), overlap_last_draft=overlap)
            print("CHUNK", *output, flush=True)
            stats["completion_tokens"] = len(output)
            print("DONE", json.dumps(stats), flush=True)
        target.shutdown()
        print("BYE", flush=True)
    finally:
        try:
            if target is not None:
                target.close()
        finally:
            if draft is not None:
                draft.close()


if __name__ == "__main__":
    main()
