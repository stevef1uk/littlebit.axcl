#!/usr/bin/env python3
"""Compare the experimental four-rank layer against an existing CPU layer."""

import argparse
import os
from pathlib import Path
import select
import subprocess
import time

import numpy as np


H = 5120
BATCHES = (4, 1, 1, 1) * 2
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
       "-o", "ConnectTimeout=8"]
HOSTS = ["pi@192.168.10.2", "pi@192.168.10.3", "stevef@192.168.10.6"]


def read_exact(stream, size):
    data = bytearray()
    deadline = time.monotonic() + 180
    while len(data) < size:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not select.select([stream], [], [], remaining)[0]:
            raise TimeoutError("timed out waiting for layer output")
        part = os.read(stream.fileno(), size - len(data))
        if not part:
            raise RuntimeError("layer process closed its output")
        data.extend(part)
    return data


def write_exact(stream, data):
    remaining = memoryview(data)
    while remaining:
        count = os.write(stream.fileno(), remaining)
        if count <= 0:
            raise RuntimeError("failed to send reduction")
        remaining = remaining[count:]


def activation_codes(values):
    blocks = values.reshape(-1, 32)
    scales = np.maximum(np.max(np.abs(blocks), axis=1) / np.float32(127),
                        np.float32(1e-12))
    return np.clip(np.rint(blocks / scales[:, None]), -127, 127).astype(np.int8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binary", required=True, type=Path)
    parser.add_argument("--shards", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--wired", action="store_true")
    parser.add_argument("--diagnose", action="store_true")
    parser.add_argument("--force-reference-attention", action="store_true")
    parser.add_argument("--pi-reference", action="store_true")
    parser.add_argument("--central-attention", action="store_true")
    rank_zero = parser.add_mutually_exclusive_group()
    rank_zero.add_argument("--rank-zero-pi", action="store_true")
    rank_zero.add_argument("--rank-zero-pi4", action="store_true")
    rank_zero.add_argument("--rank-zero-rpi8c", action="store_true")
    parser.add_argument("--pi4-dir", default="/home/pi/dev/littlebit-tp-rpi4-20261211-2041")
    parser.add_argument("--rpi8c-dir", default="/home/stevef/dev/littlebit-tp-rpi8c-20261211-2046")
    parser.add_argument("--omp-threads", type=int)
    parser.add_argument("--remote-binary", default="qwen32b-tp-layer")
    parser.add_argument("--remote-dir", default="/home/pi/dev/littlebit-tp-layer-20261211-2027")
    parser.add_argument("--remote-stevef-dir", default="/home/stevef/dev/littlebit-tp-layer-20261211-2027")
    args = parser.parse_args()
    if args.force_reference_attention and not args.diagnose:
        parser.error("--force-reference-attention requires --diagnose")
    if args.pi_reference and not args.wired:
        parser.error("--pi-reference requires --wired")
    if (args.rank_zero_pi or args.rank_zero_pi4 or args.rank_zero_rpi8c) and not args.wired:
        parser.error("remote rank zero requires --wired")
    if args.central_attention and args.force_reference_attention:
        parser.error("--central-attention cannot use reference attention")
    if args.omp_threads is not None and args.omp_threads <= 0:
        parser.error("--omp-threads must be positive")

    omp_env = (["env", f"OMP_NUM_THREADS={args.omp_threads}", "OMP_DYNAMIC=FALSE"]
               if args.omp_threads is not None else [])
    local_env = os.environ.copy()
    if args.omp_threads is not None:
        local_env["OMP_NUM_THREADS"] = str(args.omp_threads)
        local_env["OMP_DYNAMIC"] = "FALSE"
    reference_mode = "reference-debug" if args.diagnose else "reference"
    reference_command = ([str(args.binary), reference_mode, str(args.reference)]
                         if not args.pi_reference else
                         SSH + [HOSTS[1], "timeout", "120"] + omp_env + [
                                f"{args.remote_dir}/{args.remote_binary}", reference_mode,
                                "/home/pi/dev/littlebit-qwen32b-shard-20261211-1940/layer_32"])
    reference = subprocess.run(
        reference_command,
        capture_output=True, timeout=120, check=True, env=local_env,
    )
    expected_size = sum(BATCHES) * H * 4 * (4 if args.diagnose else 1)
    if len(reference.stdout) != expected_size:
        raise RuntimeError(f"invalid reference byte count: {len(reference.stdout)}")
    print(reference.stderr.decode(), end="", flush=True)
    expected = memoryview(reference.stdout)
    offset = 0
    workers = []
    mismatches = 0
    try:
        for rank in range(4):
            mode = "partition-debug" if args.diagnose else "partition"
            if args.central_attention:
                mode = "partition-central-debug" if args.diagnose else "partition-central"
            if args.rank_zero_rpi8c and rank == 0:
                command = SSH + ["stevef@192.168.1.60", "timeout", "180"] + omp_env + [
                                 f"{args.rpi8c_dir}/qwen32b-tp-layer-a76", mode,
                                 f"{args.rpi8c_dir}/rank_0"]
            elif args.rank_zero_pi4 and rank == 0:
                command = SSH + ["pi@192.168.10.4", "timeout", "180"] + omp_env + [
                                 f"{args.pi4_dir}/qwen32b-tp-layer-a72", mode,
                                 f"{args.pi4_dir}/rank_0"]
            elif args.rank_zero_pi and rank == 0:
                command = SSH + [HOSTS[1], "timeout", "180"] + omp_env + [
                                 f"{args.remote_dir}/{args.remote_binary}", mode,
                                 f"{args.remote_dir}/rank_0"]
            elif args.wired and rank:
                root = args.remote_stevef_dir if rank == 3 else args.remote_dir
                command = SSH + [HOSTS[rank - 1], "timeout", "180"] + omp_env + [
                                 f"{root}/{args.remote_binary}", mode,
                                 f"{root}/rank_{rank}"]
            else:
                command = [str(args.binary), mode, str(args.shards / f"rank_{rank}")]
            if args.central_attention and rank == 2:
                projection = ("/home/pi/dev/littlebit-qwen32b-shard-20261211-1940/"
                              "layer_32/o_proj.bin" if args.wired else
                              str(args.reference / "o_proj.bin"))
                command.append(projection)
            workers.append(subprocess.Popen(
                command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, bufsize=0, env=local_env,
            ))
        for step, batch in enumerate(BATCHES):
            started = time.monotonic()
            size = batch * H * 4
            for phase in range(2):
                if phase == 0 and args.central_attention:
                    slices = [np.frombuffer(read_exact(p.stdout, size // 4),
                                            dtype="<f4").reshape(batch, H // 4)
                              for p in workers]
                    attention = np.concatenate(slices, axis=1)
                    write_exact(workers[2].stdin, attention.astype("<f4").tobytes())
                    total = np.frombuffer(read_exact(workers[2].stdout, size),
                                          dtype="<f4").copy()
                else:
                    partials = [np.frombuffer(read_exact(p.stdout, size), dtype="<f4")
                                for p in workers]
                    total = partials[0].copy()
                    for part in partials[1:]:
                        np.add(total, part, out=total)
                if not np.all(np.isfinite(total)):
                    raise RuntimeError(f"non-finite reduction in step {step}")
                if args.diagnose:
                    phase_target = np.frombuffer(expected[offset:offset + size], dtype="<f4")
                    offset += size
                    phase_diff = np.abs(total - phase_target)
                    print(f"PHASE index={step} phase={phase} "
                          f"max_abs={float(np.max(phase_diff)):.9g}", flush=True)
                    if phase == 0 and args.force_reference_attention:
                        total = phase_target.copy()
                payload = total.astype("<f4").tobytes()
                for proc in workers:
                    write_exact(proc.stdin, payload)
                if args.diagnose and phase == 0:
                    norm_target = np.frombuffer(expected[offset:offset + size], dtype="<f4")
                    offset += size
                    norms = [np.frombuffer(read_exact(p.stdout, size), dtype="<f4")
                             for p in workers]
                    target_codes = activation_codes(norm_target)
                    for rank, norm in enumerate(norms):
                        print(f"NORM index={step} rank={rank} "
                              f"max_abs={float(np.max(np.abs(norm - norm_target))):.9g} "
                              f"changed_codes={int(np.count_nonzero(activation_codes(norm) != target_codes))}",
                              flush=True)
            outputs = [np.frombuffer(read_exact(p.stdout, size), dtype="<f4")
                       for p in workers]
            duration = time.monotonic() - started
            target = np.frombuffer(expected[offset:offset + size], dtype="<f4")
            offset += size
            if any(not np.array_equal(outputs[0], output) for output in outputs[1:]):
                raise RuntimeError(f"rank output mismatch at step {step}")
            difference = np.abs(outputs[0] - target)
            max_abs = float(np.max(difference))
            rel_rms = float(np.linalg.norm(difference) / max(np.linalg.norm(target), 1e-30))
            print(f"STEP index={step} batch={batch} seconds={duration:.6f} "
                  f"max_abs={max_abs:.9g} relative_rms={rel_rms:.9g}", flush=True)
            if not np.allclose(outputs[0], target, rtol=2e-3, atol=2e-3):
                mismatches += 1
        for rank, proc in enumerate(workers):
            proc.stdin.close()
            rc = proc.wait(timeout=30)
            error = proc.stderr.read().decode()
            print(f"WORKER_EXIT rank={rank} code={rc}", flush=True)
            if rc or error:
                raise RuntimeError(f"rank {rank} failed: {error}")
        if mismatches:
            raise RuntimeError(f"layer reference mismatch in {mismatches} steps")
        print("PASS all ranks match the one-layer reference within tolerance", flush=True)
    finally:
        for proc in workers:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=30)


if __name__ == "__main__":
    main()
