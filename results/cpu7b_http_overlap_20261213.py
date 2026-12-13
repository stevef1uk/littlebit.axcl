#!/usr/bin/env python3
"""Isolated continuously streaming two-replica HTTP experiment."""

import argparse
import json
from pathlib import Path
import sys
import time

from tokenizers import Tokenizer

from cpu7b_cpu_prefill_overlap_20261212 import AttachedCpuDraft, prefill
from cpu7b_npu_draft_proto_20261211 import DRAFT_CAPACITY, DRAFT_VOCAB, SpecCluster
from cpu7b_prefill_pipeline_proto_20261211 import STOP_TOKENS


ROOT = Path.home() / "dev/littlebit.axcl"
TOKENIZER = ROOT / "models/qwen_coder_05b_s4_ctx1024_download_20261211/tokenizer/tokenizer.json"


def generate_stream(cluster, draft, prompt, limit, concurrent, on_token):
    if (not prompt or not 1 <= limit <= 2048 or len(prompt) >= cluster.max_pos
            or len(prompt) >= DRAFT_CAPACITY
            or any(t < 0 or t >= min(cluster.vocab, DRAFT_VOCAB) for t in prompt)):
        raise ValueError("invalid prompt or generation limit")
    limit = min(limit, cluster.max_pos - len(prompt) + 1)
    cluster.reset()
    draft.reset()
    prefill_start = time.monotonic()
    pending, request, target_prefill, draft_prefill = prefill(
        cluster, draft, prompt, concurrent=concurrent
    )
    prefill_wall = time.monotonic() - prefill_start
    target_pos = len(prompt)
    output = []
    proposed = accepted_total = 0
    draft_seconds = verify_seconds = 0.0
    decode_start = time.monotonic()

    def emit(token):
        if token not in STOP_TOKENS:
            output.append(token)
            on_token(token)

    emit(pending)
    draft_usable = pending < DRAFT_VOCAB
    while output and len(output) < limit and pending not in STOP_TOKENS:
        remaining = limit - len(output)
        proposal_limit = min(
            3, remaining - 1, cluster.max_pos - target_pos - 1,
            DRAFT_CAPACITY - draft.position - 1,
        )
        if not draft_usable or proposal_limit <= 0:
            if target_pos >= cluster.max_pos:
                break
            request += 1
            start = time.monotonic()
            cluster.forward(request, target_pos, [pending])
            pending = cluster.result(request, target_pos)
            verify_seconds += time.monotonic() - start
            target_pos += 1
            emit(pending)
            continue

        proposals = []
        token = pending
        start = time.monotonic()
        for _ in range(proposal_limit):
            token = draft.select_token(draft.decode(token))
            if not 0 <= token < cluster.vocab:
                raise RuntimeError("draft token outside target vocabulary")
            proposals.append(token)
            if token in STOP_TOKENS:
                break
        draft_seconds += time.monotonic() - start
        proposed += len(proposals)
        request += 1
        start = time.monotonic()
        verified = cluster.batch(request, target_pos, [pending] + proposals)
        verify_seconds += time.monotonic() - start
        accepted = 0
        while accepted < len(proposals) and verified[accepted] == proposals[accepted]:
            accepted += 1
        accepted_total += accepted
        if accepted == len(proposals):
            target_pos += len(proposals) + 1
            if proposals[-1] not in STOP_TOKENS:
                start = time.monotonic()
                draft.decode(proposals[-1])
                draft_seconds += time.monotonic() - start
            for token in proposals:
                emit(token)
            if proposals[-1] in STOP_TOKENS:
                break
            pending = verified[-1]
        else:
            target_pos += 1 + accepted
            request += 1
            cluster.rollback(request, target_pos)
            draft.position = target_pos
            for token in proposals[:accepted]:
                emit(token)
            pending = verified[accepted]
        emit(pending)
        if pending >= DRAFT_VOCAB:
            draft_usable = False

    return output, {
        "target_prefill_seconds": target_prefill,
        "draft_prefill_seconds": draft_prefill,
        "prefill_wall_seconds": prefill_wall,
        "decode_seconds": time.monotonic() - decode_start,
        "draft_seconds": draft_seconds,
        "verify_seconds": verify_seconds,
        "proposed": proposed,
        "accepted": accepted_total,
    }


def coordinator(args):
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    special = {i for i, token in tokenizer.get_added_tokens_decoder().items() if token.special}
    target = draft = None
    try:
        draft = AttachedCpuDraft(args.draft_endpoint)
        target = SpecCluster(args.workers.split(","), 512)
        print("READY", json.dumps({
            "mode": "speculative", "max_context": target.max_pos,
            "vocab": target.vocab, "layers": target.layers,
        }), flush=True)
        for line in sys.stdin:
            fields = line.split()
            if fields == ["QUIT"]:
                break
            if len(fields) < 3 or fields[0] != "GEN":
                raise ValueError("expected GEN count tokens")
            prompt = [int(x) for x in fields[2:]]
            output, stats = generate_stream(
                target, draft, prompt, int(fields[1]), args.mode == "overlap",
                lambda token: print("CHUNK", token, flush=True),
            )
            stats.update({
                "prompt_tokens": len(prompt), "completion_tokens": len(output),
                "special_tokens": sum(token in special for token in output),
                "output_token_ids": output,
            })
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


def service(args):
    sys.path.insert(0, str(ROOT / "server"))
    from cpu_server import WorkerClient, serve
    from replica_pool import ReplicaPool

    workers = []
    try:
        for endpoints, draft in zip(args.replica, args.draft):
            command = [
                sys.executable, "-u", str(Path(__file__).resolve()), "coordinator",
                "--workers", endpoints, "--draft-endpoint", draft, "--mode", args.mode,
            ]
            worker = WorkerClient(None, None, str(TOKENIZER), None, None, command=command)
            workers.append(worker)
        pool = ReplicaPool(workers)
    except BaseException:
        for worker in workers:
            worker.shutdown()
        raise
    serve(pool, "127.0.0.1", args.port, "", "qwen2.5-coder-7b-experiment")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("service", "coordinator"))
    parser.add_argument("--mode", required=True, choices=("serial", "overlap"))
    parser.add_argument("--workers")
    parser.add_argument("--draft-endpoint")
    parser.add_argument("--replica", action="append")
    parser.add_argument("--draft", action="append")
    parser.add_argument("--port", type=int, default=18083)
    args = parser.parse_args()
    if args.role == "coordinator":
        if not args.workers or not args.draft_endpoint:
            parser.error("coordinator requires --workers and --draft-endpoint")
        coordinator(args)
    else:
        if len(args.replica or []) != 2 or len(args.draft or []) != 2:
            parser.error("service requires two --replica and two --draft arguments")
        service(args)


if __name__ == "__main__":
    main()
