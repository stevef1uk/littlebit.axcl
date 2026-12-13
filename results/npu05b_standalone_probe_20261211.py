#!/usr/bin/env python3
"""Compare 0.5B NPU prefill with sequential decode on one short prompt."""

import _thread
import atexit
import gc
import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path.home() / "dev/littlebit.axcl"
PROMPT = [9707, 1879, 374, 264, 10950, 17847, 13]


def health():
    temp = subprocess.run(
        ["vcgencmd", "measure_temp"], capture_output=True, text=True, check=True
    ).stdout.strip()
    throttle = subprocess.run(
        ["vcgencmd", "get_throttled"], capture_output=True, text=True, check=True
    ).stdout.strip()
    mem = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, _, value = line.partition(":")
        if name in {"MemAvailable", "SwapTotal", "SwapFree"}:
            mem[name] = int(value.split()[0])
    reading = {
        "temp_c": float(temp.split("=")[1].split("'")[0]),
        "throttle": int(throttle.split("=")[1], 16),
        "available_kib": mem["MemAvailable"],
        "swap_used_kib": mem["SwapTotal"] - mem["SwapFree"],
    }
    print("HEALTH", json.dumps(reading), flush=True)
    return reading


def monitor(stop, initial, failures):
    while not stop.wait(5):
        try:
            state = health()
            if (state["temp_c"] >= 80 or state["throttle"] & 0xF
                    or state["available_kib"] < 524288
                    or state["swap_used_kib"] - initial["swap_used_kib"] > 262144):
                raise RuntimeError(f"unsafe host health: {state}")
        except Exception as exc:
            failures.append(str(exc))
            _thread.interrupt_main()
            return


def cmm(expect_idle=False):
    result = subprocess.run(
        ["/usr/bin/axcl/axcl-smi"], capture_output=True, text=True, check=True
    )
    if result.stderr:
        raise RuntimeError(f"AXCL status error: {result.stderr.strip()}")
    print("AXCL_STATUS\n" + result.stdout, flush=True)
    match = re.search(r"(\d+)\s+MiB\s*/\s*7040\s+MiB", result.stdout)
    if not match:
        raise RuntimeError("CMM reading not found")
    if expect_idle and (int(match.group(1)) != 18
                        or re.search(r"\|\s*0\s+\d+\s+\S+", result.stdout)):
        raise RuntimeError("AXCL device not idle")


def run(model, prefill):
    model.reset()
    started = time.monotonic()
    if prefill:
        logits = model.prefill(PROMPT)
    else:
        for token in PROMPT:
            logits = model.decode(token)
    prefill_seconds = time.monotonic() - started
    output = []
    started = time.monotonic()
    for i in range(8):
        token = model.select_token(logits)
        output.append(token)
        if i < 7:
            logits = model.decode(token)
    return {
        "prefill": prefill,
        "prefill_seconds": prefill_seconds,
        "seven_decode_seconds": time.monotonic() - started,
        "tokens": output,
    }


def main():
    initial = health()
    if (initial["temp_c"] >= 80 or initial["throttle"] & 0xF
            or initial["available_kib"] < 524288):
        raise RuntimeError("unsafe initial host health")
    cmm(expect_idle=True)
    stop = threading.Event()
    failures = []
    monitor_thread = threading.Thread(target=monitor, args=(stop, initial, failures))
    monitor_thread.start()
    model = None
    try:
        import runtime.littlebit_llm as runtime
        runtime.MODEL = ROOT / "models/qwen_coder_05b_s4_ctx1024_download_20261211"
        model = runtime.AxeraLLM()
        cmm()
        prefill = run(model, True)
        print("PREFILL_RUN", json.dumps(prefill), flush=True)
        sequential = run(model, False)
        print("SEQUENTIAL_RUN", json.dumps(sequential), flush=True)
        if prefill["tokens"] != sequential["tokens"]:
            raise RuntimeError("prefill and sequential output tokens differ")
        print("PASS eight matching generated token IDs", flush=True)
    finally:
        if model is not None:
            model.post = None
            model.layers.clear()
            del model
        if "axengine._axclrt" in sys.modules:
            from axengine import _axclrt

            _axclrt._finalize_axclrt()
            atexit.unregister(_axclrt._finalize_axclrt)
            _axclrt.AXCLRTSession.__del__ = lambda self: None
            _axclrt._all_model_instances.clear()
            gc.collect()
            print("AXCL_FINALIZED", flush=True)
        stop.set()
        monitor_thread.join(timeout=15)
        if monitor_thread.is_alive():
            raise RuntimeError("health monitor did not stop")
        health()
        cmm(expect_idle=True)
        if failures:
            raise RuntimeError("health monitor: " + failures[0])


if __name__ == "__main__":
    main()
