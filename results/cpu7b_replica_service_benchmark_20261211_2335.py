#!/usr/bin/env python3
"""Health-monitored HTTP load test of two independent two-Pi CPU replicas."""

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from urllib.error import URLError
from urllib.request import Request, urlopen

import cpu7b_batch_compare_20261211 as common
from cpu7b_npu_draft_compare_20261211 import check_idle
from cpu7b_scaling_3_4_20261211_2234 import PI5B_WORKER, PI8C_MODEL, PI8C_WORKER, Probe


ROOT = "/home/stevef/dev/littlebit.axcl-replica-api-20261211-2335"
TAIL = "/home/pi/dev/littlebit.axcl/cpu7b-replica-tail-20261211-2335"
BASE = "http://127.0.0.1:18882"
PROMPTS = ["Write Python code: def add(a, b):",
           "Write Python code: def square(x):"]
LIMIT = 24


def request(prompt, barrier=None):
    if barrier is not None:
        barrier.wait(timeout=30)
    started = time.monotonic()
    payload = json.dumps({"prompt": prompt, "max_tokens": LIMIT, "stream": True}).encode()
    req = Request(BASE + "/v1/chat/completions", data=payload,
                  headers={"Content-Type": "application/json"})
    first = None
    content = []
    stats = None
    usage = None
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
                if first is None:
                    first = time.monotonic()
                content.append(delta)
            if "performance" in event:
                stats = event["performance"]
                usage = event["usage"]
    finished = time.monotonic()
    if not done or first is None or stats is None or usage is None:
        raise RuntimeError("incomplete streaming response")
    if usage["completion_tokens"] != stats["completion_tokens"]:
        raise RuntimeError("inconsistent completion count")
    return {"prompt": prompt, "text": "".join(content), "start": started,
            "first": first, "end": finished, "ttft_s": first - started,
            "latency_s": finished - started, "stats": stats, "usage": usage}


def batch(count, references):
    barrier = threading.Barrier(count + 1)
    with ThreadPoolExecutor(max_workers=count) as executor:
        futures = [executor.submit(request, PROMPTS[i % len(PROMPTS)], barrier)
                   for i in range(count)]
        barrier.wait(timeout=30)
        rows = [future.result() for future in futures]
    for row in rows:
        if row["text"] != references[row["prompt"]]:
            raise RuntimeError("replica output differs from warmed reference")
    started = min(row["start"] for row in rows)
    first = min(row["first"] for row in rows)
    ended = max(row["end"] for row in rows)
    output = sum(row["usage"]["completion_tokens"] for row in rows)
    decoded = sum(max(0, row["usage"]["completion_tokens"] - 1) for row in rows)
    common.emit("BATCH", count, json.dumps({
        "requests": rows,
        "wall_s": ended - started,
        "generation_window_s": ended - first,
        "output_tokens": output,
        "post_first_tokens": decoded,
        "output_tok_s_including_prefill": output / (ended - started),
        "post_first_tok_s_generation_window": decoded / (ended - first),
    }))


def main():
    check_idle()
    probe = Probe()
    probe.check_health()
    monitor = threading.Thread(target=probe.monitor, daemon=True)
    monitor.start()
    server_pid = None
    server = None
    tunnel = None
    stopped = False
    try:
        stages = [
            ("rpi58", common.PROTO_TAIL_WORKER, common.TAIL, "14:28", "--head",
             "192.168.1.74:17971", "192.168.10.3:17972", ""),
            ("rpi5d", common.PROTO_WORKER, common.MODEL, "0:14", "--embed",
             "192.168.1.70:17970", "", "192.168.10.3:17972"),
            ("rpi5b", PI5B_WORKER, TAIL, "14:28", "--head",
             "192.168.1.63:18071", "192.168.1.63:18072", ""),
            ("rpi8c", PI8C_WORKER, PI8C_MODEL, "0:14", "--embed",
             "192.168.1.60:18070", "", "192.168.1.63:18072"),
        ]
        for host, worker, model, layers, ownership, control, data, downstream in stages:
            cmd = (f"env OMP_NUM_THREADS=4 {worker} --model-dir {model} "
                   f"--model-config qwen2_5_coder_7b --layers {layers} {ownership} "
                   f"--listen {control} --threads 4 --max-pos 128 --name {host}")
            if data:
                cmd += f" --data-listen {data}"
            if downstream:
                cmd += f" --next {downstream}"
            process = probe.run_ssh(
                host, "echo $$; exec timeout --signal=TERM --kill-after=5 900 " + cmd)
            pid = int(probe.line(process))
            probe.workers.append((host, pid, process))

        coordinator = common.COORD
        server = probe.run_ssh(
            "rpi8c", "echo $$; exec timeout --signal=TERM --kill-after=30 900 "
            f"env OMP_NUM_THREADS=2 /usr/bin/python3 -u {ROOT}/server/distributed_replicas_server.py "
            "--host 127.0.0.1 --port 18082 --max-pos 128 "
            f"--coordinator {coordinator} --draft-model-dir {common.DRAFT} --draft-threads 2 "
            "--replica 192.168.1.70:17970,192.168.1.74:17971 "
            "--replica 192.168.1.60:18070,192.168.1.63:18071")
        server_pid = int(probe.line(server))
        tunnel = subprocess.Popen(
            common.SSH + ["-N", "-o", "ExitOnForwardFailure=yes",
                          "-L", "127.0.0.1:18882:127.0.0.1:18082",
                          common.HOSTS["rpi8c"]], stderr=sys.stderr)
        deadline = time.monotonic() + 180
        while True:
            if probe.abort.is_set():
                raise RuntimeError(f"health monitor: {probe.failure}")
            if server.poll() is not None or tunnel.poll() is not None:
                raise RuntimeError("server or SSH tunnel exited during startup")
            try:
                with urlopen(BASE + "/health", timeout=3) as response:
                    health = json.load(response)
                if health["worker"]["replicas"] != 2:
                    raise RuntimeError(f"unexpected health response: {health}")
                common.emit("READY", json.dumps(health))
                break
            except URLError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("service startup timed out")
                time.sleep(1)

        references = {}
        for prompt in PROMPTS:
            result = request(prompt)
            references[prompt] = result["text"]
            common.emit("WARMUP", json.dumps(result))
        for count in range(1, 5):
            batch(count, references)

        with urlopen(Request(BASE + "/shutdown", data=b"", method="POST"), timeout=60) as response:
            common.emit("SHUTDOWN", response.read().decode())
        if server.wait(timeout=60) != 0:
            raise RuntimeError("server did not exit cleanly")
        stopped = True
        for host, pid, worker in probe.workers:
            rc = worker.wait(timeout=30)
            common.emit("WORKER_EXIT", host, pid, rc)
            if rc:
                raise RuntimeError(f"{host} worker exit {rc}")
        common.emit("PASS", "two replicas", "concurrency", "1,2,3,4")
    finally:
        if server_pid is not None and not stopped:
            result = subprocess.run(
                common.SSH + [common.HOSTS["rpi8c"],
                              f"if test -r /proc/{server_pid}/cmdline && "
                              f"grep -zFq 'distributed_replicas_server.py' /proc/{server_pid}/cmdline; "
                              f"then kill -TERM {server_pid}; fi"],
                text=True, capture_output=True, timeout=20)
            common.emit("SERVER_CLEANUP", server_pid, result.returncode, result.stderr.strip())
            if result.returncode:
                raise RuntimeError("failed to signal benchmark server")
        if tunnel is not None and tunnel.poll() is None:
            tunnel.terminate()
            tunnel.wait(timeout=20)
        probe.cleanup()
        monitor.join(timeout=60)
        if monitor.is_alive():
            raise RuntimeError("health monitor did not stop")
        probe.check_health()
        check_idle()


if __name__ == "__main__":
    main()
