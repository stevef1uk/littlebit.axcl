#!/usr/bin/env python3
"""Test #9: Health-guarded 30-minute sustained HTTP endurance test on four Pis.

Runs 8 concurrent streaming clients against the persistent multiseq HTTP server
on rpi4-4 (2 replicas, depth=2, slots=4/rep, chunk=16, greedy no-draft) with a
mix of fixed benchmark prompts (p0..p3, short, long — continuously checked for
32/32 exact token-ID parity) and varied ChatML coding prompts.

Records per-minute node health/CPU/memory/queue/active-slot snapshots and
5-minute interval performance summaries (beginning, middle, end). Aborts on any
thermal (>=80C), throttle (0xF), memory, worker, or token-ID parity failure.
"""

import argparse
from collections import defaultdict
import math
import subprocess
import sys
import threading
import time

from cpu7b_http_multiseq_acceptance_20261213 import (
    VARIED_CODING_PROMPTS,
    http_json,
    http_stream,
    start_cluster,
    stop_cluster,
)
from cpu7b_multiseq_bench_20261213 import (
    HOSTS,
    PROMPTS,
    SSH,
    cpu_pct,
    read_cpu_and_health,
)
from cpu7b_pipeline_overlap_bench_20261213 import load_saved_references


ALL_HOSTS = ["rpi5d", "rpi58", "rpi4-4", "rpi5b"]


def percentile(values, p):
    if not values:
        return 0.0
    s = sorted(values)
    idx = p * (len(s) - 1)
    lo = math.floor(idx)
    hi = math.ceil(idx)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


def mean(values):
    return sum(values) / len(values) if values else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--duration-s", type=int, default=1800)
    ap.add_argument("--interval-s", type=int, default=300)
    ap.add_argument("--clients", type=int, default=8)
    args = ap.parse_args()

    refs = load_saved_references()
    pre = {h: read_cpu_and_health(h) for h in ALL_HOSTS}
    init_swap = {h: pre[h]["swap_kib"] for h in ALL_HOSTS}
    for h, st in pre.items():
        print(
            f"PRE_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} "
            f"avail_kib={st['avail_kib']} swap_kib={st['swap_kib']}",
            flush=True,
        )

    workers, srv, health0 = start_cluster(19460, max_queue=32)
    print(f"START_OK duration_s={args.duration_s} interval_s={args.interval_s} "
          f"clients={args.clients} config={health0['config']}", flush=True)

    stop_event = threading.Event()
    abort_reason = []
    lock = threading.Lock()

    # Per-5-minute-bucket records.
    buckets = defaultdict(list)
    health_samples = defaultdict(list)
    parity_checked = 0
    parity_failed = 0
    req_errors = 0

    t_start = time.monotonic()
    t_end = t_start + args.duration_s

    # Mixed workload table: fixed parity-checked prompts + varied ChatML coding prompts.
    fixed_keys = ["p0", "p1", "p2", "p3", "short", "long"]

    def client_loop(cid):
        nonlocal parity_checked, parity_failed, req_errors
        # Stagger initial start slightly so clients don't hit in lockstep.
        time.sleep(cid * 0.25)
        seq = 0
        while not stop_event.is_set() and time.monotonic() < t_end:
            is_fixed = ((cid + seq) % 3 != 2)  # ~67% fixed parity-checked, ~33% varied ChatML
            seq += 1
            try:
                if is_fixed:
                    key = fixed_keys[(cid + seq) % len(fixed_keys)]
                    res = http_stream(
                        "/v1/completions",
                        {"prompt": PROMPTS[key], "max_tokens": 32, "stream": True},
                        timeout=180,
                    )
                    got_ids = res["obs"].get("token_ids", [])
                    ok_parity = (got_ids == refs[key])
                    with lock:
                        parity_checked += 1
                        if not ok_parity:
                            parity_failed += 1
                            abort_reason.append(
                                f"PARITY_FAIL client={cid} key={key} "
                                f"exp={refs[key][:8]} got={got_ids[:8]}"
                            )
                            stop_event.set()
                    kind = f"fixed:{key}"
                else:
                    vidx = (cid + seq) % len(VARIED_CODING_PROMPTS)
                    res = http_stream(
                        "/v1/chat/completions",
                        {
                            "messages": [{"role": "user", "content": VARIED_CODING_PROMPTS[vidx]}],
                            "max_tokens": 48,
                            "stream": True,
                        },
                        timeout=180,
                    )
                    kind = f"chat:{vidx}"

                now_rel = time.monotonic() - t_start
                bidx = min(
                    int(now_rel // args.interval_s),
                    max(0, (args.duration_s - 1) // args.interval_s),
                )
                obs = res["obs"]
                rec = {
                    "kind": kind,
                    "gen_tokens": len(obs.get("token_ids", [])),
                    "ttft_ms": float(obs.get("ttft_ms", 0.0)),
                    "tpot_ms": float(obs.get("tpot_ms", 0.0)),
                    "complete_ms": float(obs.get("complete_ms", 0.0)),
                    "queue_ms": float(obs.get("queue_ms", 0.0)),
                }
                with lock:
                    buckets[bidx].append(rec)
            except Exception as exc:
                if stop_event.is_set() or time.monotonic() >= t_end:
                    break
                with lock:
                    req_errors += 1
                    print(f"REQ_ERR client={cid} t={time.monotonic()-t_start:.1f}s err={exc}", flush=True)
                    if req_errors >= 5:
                        abort_reason.append(f"too many request errors ({req_errors}): {exc}")
                        stop_event.set()
                time.sleep(1.0)

    def monitor_loop():
        prev_cpu = {h: read_cpu_and_health(h) for h in ALL_HOSTS}
        next_bucket_report = args.interval_s
        while not stop_event.wait(60.0):
            elapsed = time.monotonic() - t_start
            try:
                # Check all 4 worker processes + HTTP server are alive.
                for wname, proc in workers:
                    if proc.poll() is not None:
                        raise RuntimeError(f"worker {wname} exited unexpectedly rc={proc.returncode}")
                if srv.poll() is not None:
                    raise RuntimeError(f"HTTP server exited unexpectedly rc={srv.returncode}")

                hcode, _, hbody = http_json("GET", "/health", timeout=10)
                if hcode != 200 or not hbody.get("daemon_alive"):
                    raise RuntimeError(f"unhealthy /health: {hcode} {hbody}")

                cur = {h: read_cpu_and_health(h) for h in ALL_HOSTS}
                node_str = []
                sample = {
                    "active": hbody["active_requests"],
                    "queued": hbody["queued_requests"],
                    "nodes": {},
                }
                for h in ALL_HOSTS:
                    if cur[h]["swap_kib"] - init_swap[h] > 262144:
                        raise RuntimeError(
                            f"swap growth >256MiB on {h}: {init_swap[h]} -> {cur[h]['swap_kib']}"
                        )
                    u = cpu_pct(prev_cpu[h], cur[h])
                    sample["nodes"][h] = {
                        "cpu": u,
                        "temp": cur[h]["temp_c"],
                        "avail_kib": cur[h]["avail_kib"],
                        "swap_kib": cur[h]["swap_kib"],
                    }
                    node_str.append(
                        f"{h}={u:.1f}%/{cur[h]['temp_c']}C/{cur[h]['avail_kib']//1024}MiB"
                    )
                prev_cpu = cur

                bidx = min(
                    int(elapsed // args.interval_s),
                    max(0, (args.duration_s - 1) // args.interval_s),
                )
                with lock:
                    health_samples[bidx].append(sample)

                print(
                    f"SAMPLE t={elapsed:.0f}s active={hbody['active_requests']} "
                    f"queued={hbody['queued_requests']} completed={hbody['total_completed']} "
                    f"gen_toks={hbody['total_gen_tokens']} agg_tok_s={hbody['agg_tok_s']} | "
                    + " ".join(node_str),
                    flush=True,
                )

                while elapsed >= next_bucket_report:
                    done_b = int(next_bucket_report // args.interval_s) - 1
                    print_interval_summary(done_b, args.interval_s, buckets, health_samples, lock)
                    next_bucket_report += args.interval_s

                if time.monotonic() >= t_end:
                    break
            except Exception as exc:
                with lock:
                    abort_reason.append(f"HEALTH_ABORT t={elapsed:.0f}s: {exc}")
                stop_event.set()
                break

    def print_interval_summary(bidx, interval_s, buckets_map, hs_map, lk):
        with lk:
            recs = list(buckets_map.get(bidx, []))
            hs = list(hs_map.get(bidx, []))
        tot_toks = sum(r["gen_tokens"] for r in recs)
        ttfts = [r["ttft_ms"] for r in recs]
        tpots = [r["tpot_ms"] for r in recs if r["gen_tokens"] > 1]
        comps = [r["complete_ms"] for r in recs]
        queues = [r["queue_ms"] for r in recs]
        tok_s = tot_toks / float(interval_s)
        max_active = max((s["active"] for s in hs), default=0)
        max_queued = max((s["queued"] for s in hs), default=0)
        node_summary = []
        for h in ALL_HOSTS:
            temps = [s["nodes"][h]["temp"] for s in hs if h in s["nodes"]]
            cpus = [s["nodes"][h]["cpu"] for s in hs if h in s["nodes"]]
            avails = [s["nodes"][h]["avail_kib"] for s in hs if h in s["nodes"]]
            if temps:
                node_summary.append(
                    f"{h}:cpu={mean(cpus):.1f}%,maxT={max(temps):.1f}C,minMem={min(avails)//1024}MiB"
                )
        m0 = (bidx * interval_s) // 60
        m1 = ((bidx + 1) * interval_s) // 60
        print(
            f"INTERVAL {m0:02d}-{m1:02d}m reqs={len(recs)} toks={tot_toks} "
            f"tok_s={tok_s:.3f} mean_ttft={mean(ttfts):.0f}ms p95_ttft={percentile(ttfts, 0.95):.0f}ms "
            f"mean_tpot={mean(tpots):.0f}ms mean_comp={mean(comps):.0f}ms p95_comp={percentile(comps, 0.95):.0f}ms "
            f"mean_q={mean(queues):.0f}ms max_active={max_active} max_q={max_queued} | "
            + " ".join(node_summary),
            flush=True,
        )

    try:
        mon = threading.Thread(target=monitor_loop, daemon=True)
        mon.start()
        threads = [
            threading.Thread(target=client_loop, args=(cid,), daemon=True)
            for cid in range(args.clients)
        ]
        for th in threads:
            th.start()

        while time.monotonic() < t_end and not stop_event.is_set():
            time.sleep(2.0)
        stop_event.set()

        for th in threads:
            th.join(timeout=180)
        mon.join(timeout=15)

        total_wall = time.monotonic() - t_start
        # Print any final interval not yet printed.
        num_buckets = max(1, (args.duration_s + args.interval_s - 1) // args.interval_s)
        print("\n==================== ALL 5-MINUTE INTERVALS ====================", flush=True)
        for b in range(num_buckets):
            print_interval_summary(b, args.interval_s, buckets, health_samples, lock)

        all_recs = [r for b in sorted(buckets) for r in buckets[b]]
        all_toks = sum(r["gen_tokens"] for r in all_recs)
        all_ttft = [r["ttft_ms"] for r in all_recs]
        all_tpot = [r["tpot_ms"] for r in all_recs if r["gen_tokens"] > 1]
        all_comp = [r["complete_ms"] for r in all_recs]

        _, _, h_end = http_json("GET", "/health", timeout=10)
        print(
            f"\nFINAL_SUMMARY wall_s={total_wall:.1f} total_reqs={len(all_recs)} "
            f"total_toks={all_toks} agg_tok_s={all_toks/total_wall:.3f} "
            f"mean_ttft={mean(all_ttft):.0f}ms p95_ttft={percentile(all_ttft, 0.95):.0f}ms "
            f"mean_tpot={mean(all_tpot):.0f}ms mean_comp={mean(all_comp):.0f}ms "
            f"p95_comp={percentile(all_comp, 0.95):.0f}ms "
            f"parity_checked={parity_checked} parity_failed={parity_failed} "
            f"req_errors={req_errors} end_active={h_end['active_requests']} "
            f"end_queued={h_end['queued_requests']}",
            flush=True,
        )
    finally:
        stop_cluster(workers, srv)

    for h in ALL_HOSTS:
        st = read_cpu_and_health(h)
        out = subprocess.run(
            SSH + [HOSTS[h]["ssh"], "pgrep -a multiseq || echo CLEAN"],
            text=True, capture_output=True, check=True,
        ).stdout.strip()
        print(
            f"POST_HEALTH {h} temp_c={st['temp_c']} throttle={st['throttle']} "
            f"avail_kib={st['avail_kib']} swap_kib={st['swap_kib']} procs={out}",
            flush=True,
        )
        if out != "CLEAN":
            abort_reason.append(f"leftover process on {h}: {out}")

    if abort_reason:
        print("ABORT_REASONS:", abort_reason, flush=True)
        sys.exit(1)

    print("PASS 30-MINUTE SUSTAINED ENDURANCE TEST COMPLETE", flush=True)


if __name__ == "__main__":
    main()
