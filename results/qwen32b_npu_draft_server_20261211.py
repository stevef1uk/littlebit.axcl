#!/usr/bin/env python3
"""Line protocol for an isolated 0.5B AXCL speculative draft."""

import atexit
import gc
import json
import signal
import sys
from pathlib import Path


ROOT = Path.home() / "dev/littlebit.axcl"
VOCAB_SIZE = 151936


def stop(_signum, _frame):
    raise SystemExit("draft interrupted")


def token_id(value):
    token = int(value)
    if not 0 <= token < VOCAB_SIZE:
        raise ValueError("draft token out of range")
    return token


def request(model, parts):
    if parts == ["RESET"]:
        model.reset()
        token = None
    elif parts and parts[0] == "PREFILL" and len(parts) > 1:
        token = model.select_token(model.prefill([token_id(x) for x in parts[1:]]))
    elif parts and parts[0] == "DECODE" and len(parts) == 2:
        token = model.select_token(model.decode(token_id(parts[1])))
    elif parts and parts[0] == "POSITION" and len(parts) == 2:
        position = int(parts[1])
        if not 0 <= position <= model.position:
            raise ValueError("invalid draft rollback position")
        model.position = position
        token = None
    else:
        raise ValueError("invalid draft request")
    return {"token": token, "position": model.position}


def main():
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    model = None
    try:
        import runtime.littlebit_llm as runtime

        runtime.MODEL = ROOT / "models/qwen_coder_05b_s4_ctx1024_download_20261211"
        model = runtime.AxeraLLM()
        print("DRAFT_READY", flush=True)
        for line in sys.stdin:
            parts = line.split()
            if not parts:
                raise ValueError("empty draft request")
            if parts == ["QUIT"]:
                break
            print("DRAFT_OK", json.dumps(request(model, parts)), flush=True)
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
    print("DRAFT_BYE", flush=True)


if __name__ == "__main__":
    main()
