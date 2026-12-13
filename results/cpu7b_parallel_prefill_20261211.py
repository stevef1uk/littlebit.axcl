#!/usr/bin/env python3
"""Experimental pipelined target and concurrent NPU draft prefill."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
import json
import sys
import time

from cpu7b_native_draft_compare_worker_20261211 import NativeDraft
from cpu7b_npu_draft_proto_20261211 import SpecCluster, generate


def target_prefill(cluster, prompt, *, pipelined):
    start = time.monotonic()
    pending = deque()
    request = 0
    token = None
    for pos in range(0, len(prompt), 32):
        chunk = prompt[pos:pos + 32]
        request += 1
        cluster.forward(request, pos, chunk)
        pending.append((request, pos + len(chunk) - 1))
        if len(pending) == (2 if pipelined else 1):
            token = cluster.result(*pending.popleft())
    while pending:
        token = cluster.result(*pending.popleft())
    return token, request, time.monotonic() - start


def draft_prefill(draft, prompt):
    start = time.monotonic()
    count = min(len(prompt), 128)
    draft.prefill(prompt[:count])
    for token in prompt[count:]:
        draft.decode(token)
    return time.monotonic() - start


def prefill(cluster, draft, prompt, *, pipelined, concurrent):
    if concurrent:
        with ThreadPoolExecutor(max_workers=2) as executor:
            target_future = executor.submit(target_prefill, cluster, prompt, pipelined=pipelined)
            draft_future = executor.submit(draft_prefill, draft, prompt)
            wait((target_future, draft_future))
            errors = [future.exception() for future in (target_future, draft_future)
                      if future.exception() is not None]
            if errors:
                raise ExceptionGroup("parallel prefill failed", errors)
            token, request, target_seconds = target_future.result()
            draft_seconds = draft_future.result()
    else:
        token, request, target_seconds = target_prefill(cluster, prompt, pipelined=pipelined)
        draft_seconds = draft_prefill(draft, prompt)
    return token, request, target_seconds, draft_seconds


def main():
    draft = target = None
    try:
        draft = NativeDraft()
        target = SpecCluster(["192.168.1.70:17970", "192.168.1.74:17971"], 512)
        print("READY", json.dumps({"mode": "matched_drafts", "max_context": target.max_pos}),
              flush=True)
        modes = {
            "baseline": (False, False),
            "pipeline": (True, False),
            "concurrent": (False, True),
            "npu": (True, True),
        }
        for line in sys.stdin:
            fields = line.split()
            if fields == ["QUIT"]:
                break
            if len(fields) < 4 or fields[0] != "GEN" or fields[1] not in modes:
                raise ValueError("expected GEN baseline|pipeline|concurrent|npu count tokens")
            pipelined, concurrent = modes[fields[1]]

            def selected_prefill(cluster, model, prompt):
                return prefill(cluster, model, prompt, pipelined=pipelined, concurrent=concurrent)

            output, stats = generate(target, draft, [int(x) for x in fields[3:]],
                                     int(fields[2]), prefill_fn=selected_prefill)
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
