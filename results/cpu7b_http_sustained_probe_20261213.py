#!/usr/bin/env python3
"""Compare serial and relocated-overlap HTTP service under sustained load."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import subprocess
import threading
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

from tokenizers import Tokenizer

import cpu7b_batch_compare_20261211 as common
from cpu7b_25gbe_rebaseline_20261212 import GuardedProbe
from cpu7b_long_coding_probe_20261211 import PROMPTS
from cpu7b_replica_service_benchmark_20261211_2335 import TAIL
from cpu7b_replica_sustained_20261212 import signal_owned
from cpu7b_two_replica_overlap_probe_20261213 import ADDRESSES, WORKERS, percentile95
from cpu7b_two_replica_wired_20261212 import DRAFT, MODEL, ROOT, boot_id


EXPERIMENT = f"{ROOT}/cpu7b-http-overlap-exp-20261213"
SERVICE = f"{EXPERIMENT}/cpu7b_http_overlap_20261213.py"
BASE = "http://127.0.0.1:18883"
SERIAL_LOG = Path("results/cpu7b_http_sustained_serial_20261213.txt")
DIRECT_LOG = Path("results/cpu7b_two_replica_overlap_serial_20261213.txt")


def previous_direct():
    for line in DIRECT_LOG.read_text().splitlines():
        if line.startswith("BATCH "):
            batch = json.loads(line[6:])
            return [row["tokens"] for row in batch["requests"]]
    raise RuntimeError("missing prior direct-protocol reference")


def serial_references():
    refs = {}
    for line in SERIAL_LOG.read_text().splitlines():
        if line.startswith("BATCH "):
            batch = json.loads(line[6:])
            for row in batch["requests"]:
                refs[(batch["kind"], row["prompt_index"])] = (
                    row["stats"]["output_token_ids"], row["text"]
                )
    if len(refs) != 4:
        raise RuntimeError("missing serial HTTP references")
    return refs


def request(kind, index, tokenizer, barrier):
    payload = {"max_tokens": 96, "stream": True}
    if kind == "raw":
        payload["prompt"] = PROMPTS[index]
    else:
        payload["messages"] = [{"role": "user", "content": PROMPTS[index]}]
    barrier.wait(timeout=30)
    started = time.monotonic()
    req = Request(
        BASE + "/v1/chat/completions", data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    first = last = stats = usage = None
    done = False
    with urlopen(req, timeout=180) as response:
        for raw in response:
            line = raw.decode("utf-8").strip()
            if not line.startswith("data: "):
                continue
            data = line[6:]
            if data == "[DONE]":
                done = True
                break
            event = json.loads(data)
            if "error" in event:
                raise RuntimeError(f"server error: {event['error']}")
            delta = event["choices"][0]["delta"].get("content", "")
            if delta:
                now = time.monotonic()
                if first is None:
                    first = now
                last = now
                chunks.append(delta)
            if "performance" in event:
                stats, usage = event["performance"], event["usage"]
    finished = time.monotonic()
    if not done or stats is None or usage is None:
        raise RuntimeError("incomplete streaming response")
    ids = stats["output_token_ids"]
    if len(ids) != usage["completion_tokens"] or len(ids) != stats["completion_tokens"]:
        raise RuntimeError("inconsistent completion count")
    text = "".join(chunks)
    if text != tokenizer.decode(ids, skip_special_tokens=True):
        raise RuntimeError("streamed text differs from decoded output tokens")
    return {
        "prompt_index": index, "text": text, "start": started, "first": first,
        "end": finished, "ttft_s": None if first is None else first - started,
        "latency_s": finished - started, "visible_chunks": len(chunks),
        "visible_stream_span_s": None if first is None else last - first,
        "stats": stats, "usage": usage,
    }


def run_batch(probe, kind, tokenizer, refs, label):
    barrier = threading.Barrier(3)
    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [executor.submit(request, kind, i, tokenizer, barrier) for i in range(2)]
        barrier.wait(timeout=30)
        rows = [future.result() for future in futures]
    if probe.abort.is_set():
        raise RuntimeError(f"health monitor: {probe.failure}")
    for row in rows:
        key = (kind, row["prompt_index"])
        actual = (row["stats"]["output_token_ids"], row["text"])
        if key in refs and refs[key] != actual:
            raise RuntimeError(f"output mismatch for {key}")
        refs[key] = actual
    first = min(row["start"] for row in rows)
    last = max(row["end"] for row in rows)
    result = {"label": label, "kind": kind, "first_start": first, "last_end": last,
              "wall_s": last - first, "requests": rows}
    common.emit("BATCH", json.dumps(result))
    return result


def summarize(batches):
    rows = [row for batch in batches for row in batch["requests"]]
    first = batches[0]["first_start"]
    last = batches[-1]["last_end"]
    duration = last - first
    total = sum(row["usage"]["completion_tokens"] for row in rows)
    non_special = sum(row["usage"]["completion_tokens"] - row["stats"]["special_tokens"]
                      for row in rows)
    ttfts = [row["ttft_s"] for row in rows if row["ttft_s"] is not None]
    raw = [batch for batch in batches if batch["kind"] == "raw"]
    return {
        "batches": len(batches), "requests": len(rows), "elapsed_s": duration,
        "generated_tok_s": total / duration,
        "non_special_tok_s": non_special / duration,
        "visible_chars_s": sum(len(row["text"]) for row in rows) / duration,
        "special_tokens": total - non_special, "completion_tokens": total,
        "raw_batch_tok_s": sum(
            sum(row["usage"]["completion_tokens"] for row in batch["requests"])
            for batch in raw) / sum(batch["wall_s"] for batch in raw),
        "raw_batches": len(raw), "mean_ttft_s": statistics.mean(ttfts) if ttfts else None,
        "missing_visible_first": len(rows) - len(ttfts),
        "mean_completion_s": statistics.mean(row["latency_s"] for row in rows),
        "p95_completion_s": percentile95([row["latency_s"] for row in rows]),
        "mean_decode_tok_s": statistics.mean(
            max(0, row["usage"]["completion_tokens"] - 1) / row["stats"]["decode_seconds"]
            for row in rows if row["stats"]["decode_seconds"] > 0),
        "mean_visible_chunks": statistics.mean(row["visible_chunks"] for row in rows),
        "prompt_token_counts": sorted({row["usage"]["prompt_tokens"] for row in rows}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=("serial", "relocated"))
    args = parser.parse_args()
    refs = serial_references() if args.mode == "relocated" else {}
    direct = previous_direct()
    tokenizer = Tokenizer.from_file("models/7b_original/tokenizer.json")
    probe = GuardedProbe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    processes = []
    tunnel = None
    stopped = False

    def start(host, marker, command):
        process = probe.run_ssh(
            host, "echo $$; exec timeout --signal=TERM --kill-after=30 1800 " + command
        )
        pid = int(probe.line(process))
        processes.append((host, pid, marker, process))
        probe.owned_processes.append((host, pid, marker))
        probe.active_processes.append((f"{host}:{pid}", process))
        return process

    try:
        common.emit("CONFIG", json.dumps({
            "mode": args.mode, "chunk": 16, "target_threads": 4, "draft_threads": 2,
            "context": 512, "completion_limit": 96, "measured_seconds_min": 600,
            "workload": "alternating matched raw and ChatML versions of two coding prompts",
        }))
        stages = [
            ("rpi58", common.TAIL, "14:28", "--head", "192.168.10.3:17971",
             "--data-listen 192.168.10.3:17972"),
            ("rpi5d", common.MODEL, "0:14", "--embed", "192.168.10.6:17970",
             "--next 192.168.10.3:17972"),
            ("rpi5b", TAIL, "14:28", "--head", "192.168.10.2:18071",
             "--data-listen 192.168.10.2:18072"),
            ("rpi4-4", MODEL, "0:14", "--embed", "192.168.10.4:18070",
             "--next 192.168.10.2:18072"),
        ]
        for host, model, layers, ownership, address, extra in stages:
            worker = WORKERS[host]
            start(host, worker, (
                f"env OMP_NUM_THREADS=4 {worker} --model-dir {model} "
                f"--model-config qwen2_5_coder_7b --layers {layers} {ownership} "
                f"--listen {address} --threads 4 --max-pos 512 --name {host} {extra}"
            ))
        hosts = ["rpi4-4", "rpi4-4"] if args.mode == "serial" else ["rpi5d", "rpi5b"]
        draft_endpoints = []
        for index, host in enumerate(hosts):
            address = "127.0.0.1" if host == "rpi4-4" else ADDRESSES[host]
            endpoint = f"{address}:{17975 + index}"
            draft_endpoints.append(endpoint)
            worker = WORKERS[host]
            model = common.DRAFT if host == "rpi5d" else DRAFT
            start(host, worker, (
                f"env OMP_NUM_THREADS=2 {worker} --model-dir {model} "
                f"--model-config qwen2_5_coder_0_5b --layers 0:24 --embed --head "
                f"--listen {endpoint} --threads 2 --max-pos 512 --name draft{index}"
            ))
        mode = "serial" if args.mode == "serial" else "overlap"
        server = start("rpi4-4", SERVICE, (
            f"env PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=2 "
            f"{ROOT}/.venv-cpu-service-20261212/bin/python -u {SERVICE} service "
            f"--mode {mode} --port 18083 "
            "--replica 192.168.10.6:17970,192.168.10.3:17971 "
            "--replica 192.168.10.4:18070,192.168.10.2:18071 "
            f"--draft {draft_endpoints[0]} --draft {draft_endpoints[1]}"
        ))
        tunnel = subprocess.Popen(
            common.SSH + ["-N", "-o", "ExitOnForwardFailure=yes",
                          "-L", "127.0.0.1:18883:127.0.0.1:18083",
                          common.HOSTS["rpi4-4"]], stderr=subprocess.STDOUT,
        )
        probe.active_processes.append(("tunnel", tunnel))
        deadline = time.monotonic() + 180
        while True:
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")
            if server.poll() is not None or tunnel.poll() is not None:
                raise RuntimeError("server or tunnel exited during startup")
            try:
                with urlopen(BASE + "/health", timeout=3) as response:
                    health = json.load(response)
                if health["worker"]["replicas"] != 2 or health["worker"]["max_context"] != 512:
                    raise RuntimeError(f"unexpected health response: {health}")
                common.emit("READY", json.dumps(health))
                break
            except (URLError, ConnectionResetError) as exc:
                if time.monotonic() >= deadline:
                    raise TimeoutError("service startup timed out") from exc
                time.sleep(1)

        probe.phase = f"{args.mode}-warmup"
        raw_warmup = run_batch(probe, "raw", tokenizer, refs, "warmup")
        if any(row["stats"]["output_token_ids"] != direct[i]
               for i, row in enumerate(raw_warmup["requests"])):
            raise RuntimeError("raw HTTP output differs from previous direct token IDs")
        run_batch(probe, "chat", tokenizer, refs, "warmup")
        probe.phase = f"{args.mode}-measured"
        batches = []
        while not batches or batches[-1]["last_end"] - batches[0]["first_start"] < 600:
            kind = "raw" if len(batches) % 2 == 0 else "chat"
            batches.append(run_batch(probe, kind, tokenizer, refs, str(len(batches) + 1)))
        summary = summarize(batches)
        if summary["elapsed_s"] < 600:
            raise RuntimeError("measured window was shorter than ten minutes")
        common.emit("SUMMARY", json.dumps(summary))
        probe.phase = f"{args.mode}-shutdown"
        probe.active_processes.clear()
        with urlopen(Request(BASE + "/shutdown", data=b"", method="POST"), timeout=90) as response:
            common.emit("SHUTDOWN", response.read().decode())
        if server.wait(timeout=90):
            raise RuntimeError("HTTP service did not exit cleanly")
        for host, pid, _, process in processes[:-1]:
            rc = process.wait(timeout=60)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc:
                raise RuntimeError(f"worker {host}:{pid} exited {rc}")
        stopped = True
        common.emit("PASS", args.mode, "measured_seconds", summary["elapsed_s"])
    finally:
        probe.phase = None
        probe.active_processes.clear()
        errors = []
        if not stopped:
            for host, pid, marker, process in reversed(processes):
                if process.poll() is None:
                    try:
                        if boot_id(host) != probe.boot_ids[host]:
                            raise RuntimeError(f"boot ID changed on {host}; not signalling {pid}")
                        signal_owned(host, pid, marker)
                    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
                        errors.append(str(exc))
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()
            tunnel.wait(timeout=20)
        for host, pid, _, process in reversed(processes):
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                process.terminate()
                process.wait(timeout=10)
                errors.append(f"{host}:{pid} SSH did not exit after cleanup")
        probe.owned_processes.clear()
        probe.stop_monitor.set()
        monitor.join(timeout=120)
        if monitor.is_alive():
            errors.append("health monitor did not stop")
        probe.check_health()
        if probe.abort.is_set():
            errors.append(f"health monitor: {probe.failure}")
        if errors:
            raise RuntimeError("; ".join(errors))


if __name__ == "__main__":
    main()
