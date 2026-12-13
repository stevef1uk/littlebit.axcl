#!/usr/bin/env python3
"""Experimental 7B CPU target with a 0.5B AXCL draft."""

import atexit
import gc
import json
import struct
import sys
import time
from concurrent.futures import ThreadPoolExecutor, wait

from cpu7b_prefill_pipeline_proto_20261211 import (
    Cluster,
    FORWARD_TOKENS,
    STOP_TOKENS,
    send,
    recv,
    worker_error,
    ERROR,
)

ROLLBACK, ROLLBACK_ACK, RESULT_TOKENS = 13, 14, 15
DRAFT_VOCAB = 151936
DRAFT_CAPACITY = 1023


class SpecCluster(Cluster):
    def batch(self, request, pos, tokens):
        payload = struct.pack("<II", pos, len(tokens))
        payload += struct.pack(f"<{len(tokens)}i", *tokens)
        send(self.sockets[0], FORWARD_TOKENS, request, payload, flags=2)
        payload = self.wait_on(self.sockets[-1], RESULT_TOKENS, request)
        if len(payload) < 8:
            raise RuntimeError("truncated batch result")
        start, count = struct.unpack_from("<II", payload)
        if start != pos or count != len(tokens) or len(payload) != 8 + count * 4:
            raise RuntimeError("invalid batch result")
        result = list(struct.unpack_from(f"<{count}i", payload, 8))
        if any(token < 0 or token >= self.vocab for token in result):
            raise RuntimeError("batch result token outside target vocabulary")
        return result

    def rollback(self, request, pos):
        for sock in self.sockets:
            send(sock, ROLLBACK, request, struct.pack("<I", pos))
        for sock in self.sockets:
            kind, msg_id, _, payload = recv(sock)
            if kind == ERROR:
                worker_error(payload)
            if kind != ROLLBACK_ACK or msg_id != request or payload:
                raise RuntimeError("invalid rollback acknowledgement")


def sequential_prefill(cluster, draft, prompt):
    start = time.monotonic()
    request = 0
    for pos in range(0, len(prompt), 32):
        chunk = prompt[pos:pos + 32]
        request += 1
        cluster.forward(request, pos, chunk)
        pending = cluster.result(request, pos + len(chunk) - 1)
    target_prefill = time.monotonic() - start

    start = time.monotonic()
    count = min(len(prompt), 128)
    draft.prefill(prompt[:count])
    for token in prompt[count:]:
        draft.decode(token)
    draft_prefill = time.monotonic() - start
    return pending, request, target_prefill, draft_prefill


def generate(cluster, draft, prompt, limit, *, prefill_fn=sequential_prefill, draft_width=3,
             overlap_last_draft=False):
    if draft_width not in (1, 2, 3):
        raise ValueError("draft width must be 1, 2, or 3")
    if (not prompt or not 1 <= limit <= 2048 or len(prompt) >= cluster.max_pos
            or len(prompt) >= DRAFT_CAPACITY
            or any(t < 0 or t >= min(cluster.vocab, DRAFT_VOCAB) for t in prompt)):
        raise ValueError("invalid prompt or generation limit")
    limit = min(limit, cluster.max_pos - len(prompt) + 1)
    cluster.reset()
    draft.reset()
    prefill_start = time.monotonic()
    pending, request, target_prefill, draft_prefill = prefill_fn(cluster, draft, prompt)
    prefill_wall = time.monotonic() - prefill_start
    target_pos = len(prompt)
    output = []
    proposed = accepted_total = 0
    draft_seconds = verify_seconds = 0.0
    decode_start = time.monotonic()

    def emit(token):
        if token not in STOP_TOKENS:
            output.append(token)

    emit(pending)
    draft_usable = pending < DRAFT_VOCAB
    while output and len(output) < limit and pending not in STOP_TOKENS:
        remaining = limit - len(output)
        proposal_limit = min(
            draft_width, remaining - 1, cluster.max_pos - target_pos - 1,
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
        advanced_draft = overlap_last_draft and proposals[-1] not in STOP_TOKENS
        if advanced_draft:
            def advance_draft():
                draft_start = time.monotonic()
                draft.decode(proposals[-1])
                return time.monotonic() - draft_start

            with ThreadPoolExecutor(max_workers=2) as executor:
                target_future = executor.submit(cluster.batch, request, target_pos,
                                                [pending] + proposals)
                draft_future = executor.submit(advance_draft)
                wait((target_future, draft_future))
                errors = [future.exception() for future in (target_future, draft_future)
                          if future.exception() is not None]
                if errors:
                    raise ExceptionGroup("overlapped verification failed", errors)
                verified = target_future.result()
                draft_seconds += draft_future.result()
        else:
            verified = cluster.batch(request, target_pos, [pending] + proposals)
        verify_seconds += time.monotonic() - start
        accepted = 0
        while accepted < len(proposals) and verified[accepted] == proposals[accepted]:
            accepted += 1
        accepted_total += accepted
        if accepted == len(proposals):
            target_pos += len(proposals) + 1
            if proposals[-1] not in STOP_TOKENS and not advanced_draft:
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


def main():
    import runtime.littlebit_llm as runtime
    from axengine import _axclrt

    model = None
    cluster = None
    try:
        runtime.MODEL = runtime.ROOT / "models/qwen_coder_05b_s4_ctx1024_download_20261211"
        model = runtime.AxeraLLM()
        cluster = SpecCluster(["192.168.1.70:17970", "192.168.1.74:17971"], 512)
        print("READY", json.dumps({"mode": "npu_draft", "max_context": cluster.max_pos}),
              flush=True)
        for line in sys.stdin:
            fields = line.split()
            if fields == ["QUIT"]:
                break
            if len(fields) < 3 or fields[0] != "GEN":
                raise ValueError("expected GEN count tokens")
            output, stats = generate(cluster, model, [int(x) for x in fields[2:]],
                                     int(fields[1]))
            print("CHUNK", *output, flush=True)
            stats["completion_tokens"] = len(output)
            print("DONE", json.dumps(stats), flush=True)
        cluster.shutdown()
        print("BYE", flush=True)
    finally:
        if cluster is not None:
            cluster.close()
        if model is not None:
            model.post = None
            model.layers.clear()
            del model
        _axclrt._finalize_axclrt()
        atexit.unregister(_axclrt._finalize_axclrt)
        _axclrt.AXCLRTSession.__del__ = lambda self: None
        _axclrt._all_model_instances.clear()
        gc.collect()
        print("AXCL_FINALIZED", flush=True)


if __name__ == "__main__":
    main()
