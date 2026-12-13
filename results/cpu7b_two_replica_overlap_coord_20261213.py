#!/usr/bin/env python3
"""Direct-protocol coordinator for the isolated two-replica overlap experiment."""

import argparse
import json
import sys

from cpu7b_cpu_prefill_overlap_20261212 import AttachedCpuDraft, prefill
from cpu7b_npu_draft_proto_20261211 import SpecCluster, generate
from cpu7b_prefill_pipeline_proto_20261211 import STOP_TOKENS


def generate_with_first_token(cluster, draft, prompt, limit, concurrent, emit):
    first = []

    def selected_prefill(target, model, tokens):
        result = prefill(target, model, tokens, concurrent=concurrent)
        if result[0] not in STOP_TOKENS:
            first.append(result[0])
            emit(first)
        return result

    output, stats = generate(cluster, draft, prompt, limit, prefill_fn=selected_prefill)
    if output[:1] != first:
        raise RuntimeError("first emitted token differs from generated output")
    if output[1:]:
        emit(output[1:])
    stats["completion_tokens"] = len(output)
    return stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", required=True)
    parser.add_argument("--draft-endpoint", required=True)
    parser.add_argument("--mode", required=True, choices=("serial", "overlap"))
    args = parser.parse_args()
    target = draft = None
    try:
        draft = AttachedCpuDraft(args.draft_endpoint)
        target = SpecCluster(args.workers.split(","), 512)
        print("READY", json.dumps({"max_context": target.max_pos}), flush=True)
        for line in sys.stdin:
            fields = line.split()
            if fields == ["QUIT"]:
                break
            if len(fields) < 3 or fields[0] != "GEN":
                raise ValueError("expected GEN count tokens")
            stats = generate_with_first_token(
                target, draft, [int(x) for x in fields[2:]], int(fields[1]),
                args.mode == "overlap",
                lambda tokens: print("CHUNK", *tokens, flush=True),
            )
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
