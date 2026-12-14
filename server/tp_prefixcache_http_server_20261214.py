#!/usr/bin/env python3
"""Thin isolated wrapper around tp14b_http_server_20261213.py for the TP-4 KV
prefix-caching experiment.

Leaves multiseq_http_server_20261213.py and tp14b_http_server_20261213.py
completely untouched while forwarding prefix-cache telemetry fields from the
daemon's `done` event into `x_littlebit` (streaming & non-streaming) and
`/health`.
"""

import argparse
from http.server import ThreadingHTTPServer
import json
import pathlib
import signal
import sys
import threading

HERE = pathlib.Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from multiseq_http_server_20261213 import NodeHealthMonitor, make_handler  # noqa: E402
from tp14b_http_server_20261213 import TpDaemonBridge, build_ssh_rank_cmd  # noqa: E402

PREFIX_EXTRA_KEYS = (
    "prompt_tokens",
    "cached_tokens",
    "cache_lookup_ms",
    "cache_restore_ms",
    "prefix_hit",
    "prefix_cache_hits",
    "prefix_cache_misses",
    "prefix_reused_tokens",
    "prefix_evictions",
    "prefix_active_protected",
    "prefix_entries",
    "prefix_cache_mib",
)


class PrefixCacheTpBridge(TpDaemonBridge):
    def get_done_extras(self, req_id: str) -> dict:
        with self._state_lock:
            for ev in reversed(self._recent_records):
                if ev.get("event") == "done" and ev.get("req_id") == req_id:
                    return {k: ev[k] for k in PREFIX_EXTRA_KEYS if k in ev}
        return {}

    def stats(self):
        st = super().stats()
        with self._state_lock:
            for ev in reversed(self._recent_records):
                if ev.get("event") == "done" and "prefix_cache_mib" in ev:
                    st["prefix_cache"] = {
                        "hits": ev.get("prefix_cache_hits", 0),
                        "misses": ev.get("prefix_cache_misses", 0),
                        "reused_tokens": ev.get("prefix_reused_tokens", 0),
                        "evictions": ev.get("prefix_evictions", 0),
                        "entries": ev.get("prefix_entries", 0),
                        "cache_mib": ev.get("prefix_cache_mib", 0.0),
                    }
                    break
        return st


class _EnrichingSSEWFile:
    """Forwards writes to underlying wfile; enriches final SSE `x_littlebit`
    chunk with prefix-cache telemetry from the daemon `done` event."""

    def __init__(self, inner, bridge: PrefixCacheTpBridge):
        self._inner = inner
        self._bridge = bridge

    def write(self, data: bytes):
        if b'"x_littlebit"' in data and data.startswith(b"data: "):
            try:
                nl_idx = data.find(b"\n")
                payload_bytes = data[6:nl_idx] if nl_idx != -1 else data[6:]
                obj = json.loads(payload_bytes.decode("utf-8"))
                rid = obj.get("id", "")
                extras = self._bridge.get_done_extras(rid)
                if extras and isinstance(obj.get("x_littlebit"), dict):
                    obj["x_littlebit"].update(extras)
                    suffix = data[nl_idx:] if nl_idx != -1 else b"\n\n"
                    data = b"data: " + json.dumps(obj).encode("utf-8") + suffix
            except Exception:
                pass
        return self._inner.write(data)

    def __getattr__(self, name):
        return getattr(self._inner, name)


def make_prefixcache_handler(bridge: PrefixCacheTpBridge, monitor: NodeHealthMonitor):
    BaseHandler = make_handler(bridge, monitor)

    class PrefixCacheHandler(BaseHandler):
        def do_POST(self):
            orig_wfile = self.wfile
            self.wfile = _EnrichingSSEWFile(orig_wfile, bridge)
            try:
                return super().do_POST()
            finally:
                self.wfile = orig_wfile

        def _send_non_streaming(self, is_chat, req_id, created, text, finish_reason,
                                prompt_tokens, completion_tokens, obs):
            extras = bridge.get_done_extras(req_id)
            if extras and isinstance(obs, dict):
                obs = dict(obs)
                obs.update(extras)
            return super()._send_non_streaming(
                is_chat, req_id, created, text, finish_reason,
                prompt_tokens, completion_tokens, obs,
            )

    return PrefixCacheHandler


def main():
    ap = argparse.ArgumentParser(
        description="TP-4 prefix-cache HTTP server (isolated wrapper around tp14b_http_server_20261213)"
    )
    ap.add_argument("--rank-spec", action="append", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--model-config", default="qwen2_5_coder_32b")
    ap.add_argument("--model-id", default="qwen2.5-coder-32b-int4-tp4")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18931)
    ap.add_argument("--base-port", type=int, default=21640)
    ap.add_argument("--max-pos", type=int, default=1024)
    ap.add_argument("--max-slots", type=int, default=4)
    ap.add_argument("--prefill-chunk", type=int, default=8)
    ap.add_argument("--max-batch-tokens", type=int, default=8)
    ap.add_argument("--max-queue", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--node-health", action="append", default=[])
    args = ap.parse_args()

    specs = [s.split("|", 3) for s in args.rank_spec]
    world = len(specs)
    peers_csv = ",".join(s[1] for s in specs)
    cmds = [
        build_ssh_rank_cmd(
            s[0], s[2], r, world, peers_csv, args.base_port, s[3],
            args.model_config, args.max_pos, args.max_slots,
            args.prefill_chunk, args.max_batch_tokens, args.max_queue,
            args.threads,
        )
        for r, s in enumerate(specs)
    ]
    node_hosts = [tuple(spec.split("=", 1)) for spec in args.node_health if "=" in spec]

    bridge = PrefixCacheTpBridge(cmds[0], cmds[1:], args.tokenizer, model_id=args.model_id)
    monitor = NodeHealthMonitor(node_hosts)
    monitor.start()

    class LargeBacklogHTTPServer(ThreadingHTTPServer):
        request_queue_size = 128
        allow_reuse_address = True

    server = LargeBacklogHTTPServer(
        (args.host, args.port), make_prefixcache_handler(bridge, monitor)
    )
    server.daemon_threads = True

    def handle_sig(signum, frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, handle_sig)
    signal.signal(signal.SIGTERM, handle_sig)

    sys.stderr.write(
        f"[tp-prefixcache-http] listening on http://{args.host}:{args.port} "
        f"model={args.model_id} world={world} slots={args.max_slots} chunk={args.prefill_chunk}\n"
    )
    sys.stderr.flush()

    try:
        server.serve_forever()
    finally:
        server.server_close()
        monitor.stop()
        bridge.shutdown()
        sys.stderr.write("[tp-prefixcache-http] stopped cleanly\n")
        sys.stderr.flush()


if __name__ == "__main__":
    main()
