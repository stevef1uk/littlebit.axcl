# CPU-only distributed runtime fork

**Status:** Historical initial design. Subsequent CPU-only 7B and four-Pi
experiments are documented in [VALIDATION.md](./VALIDATION.md) and
[the four-Pi baseline](../four-pi-baseline.md). The initial implementation
boundary and topology described below are not the current project status.

## Purpose

Run the project's own inference runtime across Raspberry Pis without using an NPU,
Ollama, or Kubernetes:

- `rpi8c`: CPU 0.5B draft model and coordinator.
- `rpi5d` and `rpi58`: CPU workers holding contiguous shards of the 7B target.

The initial target is one distributed 7B model. Layer placement, activation transport,
KV-cache ownership, and speculative verification remain part of LittleBit.AXCL's own
runtime; external model-serving processes are not in the request path.

## Current implementation boundary

The repository already has a hardware-independent CPU backend and a custom TCP
layer-pipeline worker/coordinator. The worker currently selects only the 0.5B model
configuration, and the coordinator performs ordinary greedy decode. The existing
distributed integration test compares a three-stage CPU pipeline with the single-node
CPU backend.

Separately, M63 is a custom 7B speculative runtime, but its target uses AXCL on one
AX8850. It is not the CPU-only, multi-Pi target described here. The following
capabilities are therefore **requirements, not current claims**:

- Load the selected 7B target from CPU-compatible, validated model shards.
- Run its layer shards on `rpi5d` and `rpi58`.
- Keep the 0.5B draft and coordinator on the CPU of `rpi8c`.
- Verify draft proposals against the distributed 7B target and commit or roll back
  each worker's KV cache consistently.

The root `to-do.md` records an older `rpi5c` draft / `rpi5b` coordinator layout and now
includes launch commands. Those commands were not executed: a read-only preflight on
2026-12-11 found that the M63 model directory named in the commands is absent on both
target Pis; `models/7b_original` contains the original safetensors checkpoint instead.
The listed `build-dist/littlebit-worker` is absent on `rpi8c`, and the rpi5b
coordinator's `--help` does not accept the documented `--max-pos` option. The source
also confirms that the distributed worker is fixed to 0.5B and the coordinator does
not implement draft/target speculative decoding.

This design set follows the later topology specified by the user, not those
contradictory commands. No prior 7B result is accepted as evidence for this CPU-only
topology.

## Documents

- [ARCHITECTURE.md](./ARCHITECTURE.md) — process roles, data flow, protocol and model
  ownership.
- [ROADMAP.md](./ROADMAP.md) — implementation sequence and gates.
- [VALIDATION.md](./VALIDATION.md) — correctness, performance and deployment evidence.

## Existing source references

- [CPU distributed worker](../../distributed/worker/worker_main.cpp)
- [CPU coordinator](../../distributed/coordinator/coordinator_main.cpp)
- [ARM CPU model configuration](../../backends/arm_cpu/model.cpp)
- [Distributed integration test](../../tests/integration/test_distributed.py)
- [CPU model format](../model-format.md)
- [Existing CPU architecture overview](../architecture.md)
- [M63 AXCL report](../../benchmarks/m63/M63_REPORT.md)
