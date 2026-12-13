#!/usr/bin/env python3
"""Reproducible 1-Pi vs 2-Pi vs 4-Pi Tensor Parallelism layer benchmark runner."""

import subprocess
from cpu7b_multiseq_bench_20261213 import SSH, cpu_pct, read_cpu_and_health

NODES = [
    ("rpi5d", "stevef@192.168.10.6", "192.168.10.6", "/home/stevef/dev/littlebit.axcl/multiseq-bin-20261213/bench_tp_layer_20261213"),
    ("rpi58", "pi@192.168.10.3", "192.168.10.3", "/home/pi/dev/littlebit.axcl/multiseq-build-20261213/bench_tp_layer_20261213"),
    ("rpi4-4", "pi@192.168.10.4", "192.168.10.4", "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/bench_tp_layer_20261213"),
    ("rpi5b", "pi@192.168.10.2", "192.168.10.2", "/home/pi/dev/littlebit.axcl/multiseq-bin-20261213/bench_tp_layer_20261213"),
]


def run_w(world, base_port):
    print(f"\n==================== TP WORLD={world} ====================", flush=True)
    peers = ",".join(n[2] for n in NODES[:world])
    names = [n[0] for n in NODES[:world]]
    pre = {n: read_cpu_and_health(n) for n in names}
    procs = []
    for r in range(world):
        name, target, ip, bpath = NODES[r]
        cmd = (
            f"OMP_NUM_THREADS=4 {bpath} --rank {r} --world {world} "
            f"--peers {peers} --base-port {base_port} --kv-pos 128 --reps 15 --threads 4"
        )
        procs.append((
            name,
            subprocess.Popen(SSH + [target, cmd], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True),
        ))
    for r, (name, p) in enumerate(procs):
        out, err = p.communicate(timeout=180)
        if p.returncode != 0:
            raise RuntimeError(f"rank {r} ({name}) rc={p.returncode}: {err}")
        if r == 0:
            print(out.strip(), flush=True)
    post = {n: read_cpu_and_health(n) for n in names}
    for n in names:
        st = post[n]
        print(
            f"NODE_HEALTH {n} cpu_pct={cpu_pct(pre[n], st):.1f}% temp_c={st['temp_c']} "
            f"throttle={st['throttle']} avail_mib={st['avail_kib']//1024} swap_kib={st['swap_kib']}",
            flush=True,
        )


def main():
    for w, port in [(1, 19600), (2, 19640), (4, 19680)]:
        run_w(w, port)
    print("\nDONE_ALL_TP_BENCHMARKS", flush=True)


if __name__ == "__main__":
    main()
