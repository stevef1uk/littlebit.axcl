#!/usr/bin/env python3
"""Zero-handshake live top-style cluster monitor for the 5x Raspberry Pi 5 cluster.

Uses ONE persistent SSH connection per Pi (no per-tick SSH handshakes or sshd
forks) so live monitoring does not disturb synchronous TP all-reduce barriers.
Routes 192.168.10.x cluster nodes via JumpHost stevef@192.168.1.60 (rpi8c).

Usage:
  ~/dev/littlebit.axcl/scripts/cluster_top.py            # refresh every 2s
  ~/dev/littlebit.axcl/scripts/cluster_top.py -i 1       # refresh every 1s
  ~/dev/littlebit.axcl/scripts/cluster_top.py --once     # single snapshot
"""

import argparse
import signal
import subprocess
import sys
import threading
import time

JUMP_HOST = "stevef@192.168.1.60"

# (name, target, role, use_jump)
NODES = [
    ("rpi5d",  "stevef@192.168.10.6", "rank 0", True),
    ("rpi58",  "pi@192.168.10.3",     "rank 1", True),
    ("rpi4-4", "pi@192.168.10.4",     "rank 2", True),
    ("rpi5b",  "pi@192.168.10.2",     "rank 3", True),
    ("rpi8c",  "stevef@192.168.1.60", "rank 4", False),
]

SSH_OPTS = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=4", "-o", "ServerAliveInterval=10"]


def build_remote_loop(interval: float) -> str:
    return (
        f"while true; do "
        "echo BEGIN; "
        "head -n1 /proc/stat; "
        "awk '/^(MemTotal|MemFree|MemAvailable|SwapTotal|SwapFree):/{print $1, $2}' /proc/meminfo; "
        "cat /proc/loadavg; "
        "vcgencmd measure_temp 2>/dev/null || echo temp=0.0C; "
        "vcgencmd get_throttled 2>/dev/null || echo throttled=0x0; "
        "cat /sys/class/net/eth1/speed 2>/dev/null || echo up; "
        "pid=$(pgrep -f '/[t]p-(daemon|engine)' | head -n1); "
        "if [ -n \"$pid\" ] && [ -r \"/proc/$pid/stat\" ]; then "
        "  rss=$(awk '/^VmRSS:/{print $2}' /proc/$pid/status 2>/dev/null || echo 0); "
        "  rfile=$(awk '/^RssFile:/{print $2}' /proc/$pid/status 2>/dev/null || echo 0); "
        "  comm=$(cat /proc/$pid/comm 2>/dev/null || echo tp-daemon); "
        "  awk -v p=\"$pid\" -v r=\"$rss\" -v rf=\"$rfile\" -v c=\"$comm\" '{print \"PROC\", p, $14+$15, r, rf, c}' /proc/$pid/stat; "
        "else echo 'PROC - 0 0 0 idle'; fi; "
        "echo END; "
        f"sleep {interval}; "
        "done"
    )


def parse_block(name: str, role: str, lines: list[str]) -> dict:
    try:
        cpu_parts = [int(x) for x in lines[0].split()[1:9]]
        idle = cpu_parts[3] + cpu_parts[4]
        total = sum(cpu_parts)
        mem = {}
        idx = 1
        while idx < len(lines) and ":" in lines[idx] and lines[idx].split(":", 1)[1].strip().isdigit():
            k, v = lines[idx].split(":", 1)
            mem[k] = int(v.strip())
            idx += 1
        load1 = lines[idx].split()[0] if idx < len(lines) else "?"
        temp_c = (lines[idx + 1] if idx + 1 < len(lines) else "temp=?").split("=")[-1].replace("'C", "C")
        throt = (lines[idx + 2] if idx + 2 < len(lines) else "throttled=?").split("=")[-1]
        spd = lines[idx + 3].strip() if idx + 3 < len(lines) else "?"
        if spd.isdigit():
            spd += "M"
        proc_line = lines[idx + 4].split() if idx + 4 < len(lines) else ["PROC", "-", "0", "0", "0", "idle"]
        proc_pid = proc_line[1]
        proc_jiffies = int(proc_line[2])
        proc_rss_mib = int(proc_line[3]) / 1024.0
        proc_rfile_mib = int(proc_line[4]) / 1024.0
        proc_name = proc_line[5]

        mtot = mem.get("MemTotal", 0) / 1024.0
        mfree = mem.get("MemFree", 0) / 1024.0
        mavail = mem.get("MemAvailable", 0) / 1024.0
        mused = min(mtot - mfree, max(0.0, mtot - mavail) + proc_rfile_mib)
        stot = mem.get("SwapTotal", 0) / 1024.0
        sused = max(0.0, stot - mem.get("SwapFree", 0) / 1024.0)
        return {
            "ok": True, "name": name, "role": role, "ts": time.monotonic(),
            "idle": idle, "total": total, "load1": load1,
            "mem_used": mused, "mem_tot": mtot, "mem_avail": mavail,
            "swap_used": sused, "temp": temp_c, "throt": throt, "eth1": spd,
            "proc_pid": proc_pid, "proc_jiffies": proc_jiffies,
            "proc_rss": proc_rss_mib, "proc_name": proc_name,
        }
    except Exception as e:
        return {"ok": False, "name": name, "role": role, "err": str(e)[:40]}


class PersistentNodeStream:
    def __init__(self, name: str, target: str, role: str, interval: float, use_jump: bool = False):
        self.name = name
        self.role = role
        self.lock = threading.Lock()
        self.latest: dict = {"ok": False, "name": name, "role": role, "err": "connecting..."}
        self.prev: dict | None = None
        self.samples = 0
        cmd = list(SSH_OPTS)
        if use_jump:
            cmd += ["-J", JUMP_HOST]
        cmd += [target, build_remote_loop(interval)]
        self.proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
        )
        self.thread = threading.Thread(target=self._reader, daemon=True)
        self.thread.start()

    def _reader(self):
        buf: list[str] = []
        in_block = False
        assert self.proc.stdout is not None
        for raw in self.proc.stdout:
            line = raw.strip()
            if line == "BEGIN":
                buf = []
                in_block = True
            elif line == "END" and in_block:
                in_block = False
                snap = parse_block(self.name, self.role, buf)
                with self.lock:
                    if self.latest.get("ok"):
                        self.prev = self.latest
                    self.latest = snap
                    self.samples += 1
            elif in_block:
                buf.append(line)
        with self.lock:
            self.latest = {"ok": False, "name": self.name, "role": self.role, "err": "disconnected"}

    def get(self) -> tuple[dict, dict | None, int]:
        with self.lock:
            return self.latest, self.prev, self.samples

    def stop(self):
        try:
            self.proc.terminate()
            self.proc.wait(timeout=2)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass


def bar(pct: float, width: int = 12) -> str:
    pct = max(0.0, min(100.0, pct))
    filled = int(round(pct / 100.0 * width))
    return "[" + "#" * filled + "-" * (width - filled) + "]"


def render(streams: list[PersistentNodeStream], interval: float, clear: bool):
    if clear:
        sys.stdout.write("\033[H\033[J")
    now = time.strftime("%H:%M:%S")
    print(f"LittleBit 5x Pi 5 Cluster Top (persistent SSH)  |  {now}  |  refresh {interval:.1f}s  (Ctrl-C to quit)")
    print("=" * 120)
    print(
        f"{'NODE':<7} {'ROLE':<6} {'CPU%':>6} {'CPU BAR':<14} {'LOAD':>5} "
        f"{'RAM USED/TOT (MiB)':>19} {'RAM BAR':<14} {'SWAP':>7} {'TEMP':>6} {'THROT':>6} {'ETH1':>5}  {'DAEMON (RSS / LIVE %CPU)'}"
    )
    print("-" * 120)

    tot_cpu, n_cpu = 0.0, 0
    tot_ram_u, tot_ram_t, tot_swap, tot_daemon_rss = 0.0, 0.0, 0.0, 0.0
    for st in streams:
        s, prev, _ = st.get()
        if not s["ok"]:
            print(f"{s['name']:<7} {s['role']:<6}  {s['err']}")
            continue
        cpu_pct = 0.0
        proc_cpu = 0.0
        if prev and prev.get("ok"):
            dt = s["total"] - prev["total"]
            di = s["idle"] - prev["idle"]
            if dt > 0:
                cpu_pct = 100.0 * (1.0 - di / dt)
            wall_dt = s["ts"] - prev["ts"]
            if s["proc_pid"] != "-" and s["proc_pid"] == prev["proc_pid"] and wall_dt > 0.05:
                proc_cpu = max(0.0, (s["proc_jiffies"] - prev["proc_jiffies"]) / wall_dt)

        ram_pct = (100.0 * s["mem_used"] / s["mem_tot"]) if s["mem_tot"] > 0 else 0.0
        tot_cpu += cpu_pct
        n_cpu += 1
        tot_ram_u += s["mem_used"]
        tot_ram_t += s["mem_tot"]
        tot_swap += s["swap_used"]
        tot_daemon_rss += s["proc_rss"]

        dstr = (
            f"{s['proc_name']} ({s['proc_rss']:.0f}M / {proc_cpu:5.1f}%)"
            if s["proc_pid"] != "-" else "idle"
        )
        print(
            f"{s['name']:<7} {s['role']:<6} {cpu_pct:5.1f}% {bar(cpu_pct):<14} {s['load1']:>5} "
            f"{s['mem_used']:6.0f}/{s['mem_tot']:<6.0f} ({ram_pct:4.1f}%) {bar(ram_pct):<14} "
            f"{s['swap_used']:5.0f}M {s['temp']:>6} {s['throt']:>6} {s['eth1']:>5}  {dstr}"
        )

    print("-" * 120)
    avg_cpu = (tot_cpu / n_cpu) if n_cpu else 0.0
    tot_ram_pct = (100.0 * tot_ram_u / tot_ram_t) if tot_ram_t > 0 else 0.0
    print(
        f"{'CLUSTER':<14} {avg_cpu:5.1f}% {bar(avg_cpu):<14} {'':>5} "
        f"{tot_ram_u:6.0f}/{tot_ram_t:<6.0f} ({tot_ram_pct:4.1f}%) {bar(tot_ram_pct):<14} "
        f"{tot_swap:5.0f}M {'':>6} {'':>6} {'':>5}  daemon_sum={tot_daemon_rss:.0f} MiB"
    )
    sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description="Persistent-SSH live CPU & RAM monitor for the 5-Pi cluster")
    ap.add_argument("-i", "--interval", type=float, default=2.0, help="Refresh interval in seconds (default: 2.0)")
    ap.add_argument("--once", action="store_true", help="Wait for 2 samples (1 delta) and exit")
    args = ap.parse_args()

    sample_interval = 0.5 if args.once else max(0.5, args.interval)
    streams = [PersistentNodeStream(n, t, r, sample_interval, j) for n, t, r, j in NODES]

    def cleanup(*_):
        for st in streams:
            st.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    try:
        # Wait up to 4s for 2 samples per node so the very first frame has a real delta
        deadline = time.monotonic() + max(4.0, sample_interval * 3.0)
        while time.monotonic() < deadline:
            if all(st.get()[2] >= 2 for st in streams):
                break
            time.sleep(0.1)
        while True:
            render(streams, args.interval, clear=not args.once)
            if args.once:
                break
            time.sleep(sample_interval)
    finally:
        for st in streams:
            st.stop()


if __name__ == "__main__":
    main()
