#!/usr/bin/env python3
"""Isolated CPU-draft overlap experiment; not the production coordinator."""

import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
import json
import sys
import time

import cpu7b_native_draft_compare_worker_20261211 as draft_worker
from cpu7b_npu_draft_proto_20261211 import SpecCluster, generate


class AttachedCpuDraft(draft_worker.CpuDraft):
    def __init__(self, endpoint):
        self._position = 0
        self.request_id = 0
        deadline = time.monotonic() + 60
        while True:
            try:
                self.cluster = SpecCluster([endpoint], 512)
                break
            except ConnectionRefusedError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("CPU draft worker did not listen")
                time.sleep(0.1)

    def close(self):
        try:
            self.cluster.shutdown()
        finally:
            self.cluster.close()


def target_prefill(cluster, prompt):
    start = time.monotonic()
    pending = deque()
    request = 0
    token = None
    for pos in range(0, len(prompt), 16):
        chunk = prompt[pos:pos + 16]
        request += 1
        cluster.forward(request, pos, chunk)
        pending.append((request, pos + len(chunk) - 1))
        if len(pending) == 2:
            token = cluster.result(*pending.popleft())
    while pending:
        token = cluster.result(*pending.popleft())
    return token, request, time.monotonic() - start


def draft_prefill(draft, prompt):
    start = time.monotonic()
    draft.prefill(prompt)
    return time.monotonic() - start


def prefill(cluster, draft, prompt, *, concurrent):
    if concurrent:
        with ThreadPoolExecutor(max_workers=2) as executor:
            target_future = executor.submit(target_prefill, cluster, prompt)
            draft_future = executor.submit(draft_prefill, draft, prompt)
            wait((target_future, draft_future))
            errors = [future.exception() for future in (target_future, draft_future)
                      if future.exception() is not None]
            if errors:
                raise ExceptionGroup("concurrent prefill failed", errors)
            token, request, target_seconds = target_future.result()
            draft_seconds = draft_future.result()
    else:
        token, request, target_seconds = target_prefill(cluster, prompt)
        draft_seconds = draft_prefill(draft, prompt)
    return token, request, target_seconds, draft_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", required=True)
    parser.add_argument("--draft-endpoint", required=True)
    args = parser.parse_args()
    draft = target = None
    try:
        draft = AttachedCpuDraft(args.draft_endpoint)
        target = SpecCluster(args.workers.split(","), 512)
        print("READY", json.dumps({"max_context": target.max_pos}), flush=True)
        for line in sys.stdin:
            fields = line.split()
            if fields == ["QUIT"]:
                break
            if len(fields) < 4 or fields[0] != "GEN" or fields[1] not in ("serial", "overlap"):
                raise ValueError("expected GEN serial|overlap count tokens")
            concurrent = fields[1] == "overlap"

            def selected_prefill(cluster, model, prompt):
                return prefill(cluster, model, prompt, concurrent=concurrent)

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
