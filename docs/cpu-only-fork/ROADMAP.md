# CPU-only fork implementation roadmap

**Status:** Historical roadmap and 2026-12-11 evidence snapshot. Subsequent
four-Pi and sustained HTTP experiments are recorded in
[VALIDATION.md](./VALIDATION.md) and the
[four-Pi baseline](../four-pi-baseline.md); representative coding quality
and production reliability remain unverified.

## New 7B CPU evidence (2026-12-11)

- The AXCL-disabled ARM build on `rpi8c` passed 6/6 CTest cases and the existing
  0.5B line-protocol/distributed integration checks.
- The exported full CPU bundle on `rpi5d` contains all 28 layers, embeddings and
  head. Its manifest identifies 339 outputs; the 197 INT4 matrices have mean
  relative weight RMSE 0.09644 and maximum 0.11246. These are weight errors,
  not generation-quality evidence.
- The single-process 7B CPU reference produced 152064 finite logits and repeatable
  greedy tokens for a fixed prompt.
- A two-stage 7B pipeline on one `rpi5d`, split at layers 14/14, matched the
  single-process target on three prompts. This does not establish parity across
  the intended two-Pi target topology.
- Short decode samples measured 1.409 tokens/s at one thread and means of 2.331,
  2.390 and 2.362 tokens/s at two, three and four threads, respectively. These
  two-token samples do not establish sustained performance or a meaningful
  advantage for three threads.
- SSH to `rpi58` works and its tail shard matches the `rpi5d` source by a
  transfer fingerprint. The `rpi8c` binary is incompatible with its older
  runtime; the owner-approved native rpi58 CPU build passed 6/6 CTest cases.
- With `rpi8c` as coordinator/draft and target layers split 14/14 over
  `rpi5d`/`rpi58`, greedy and speculative generation each matched the
  single-node CPU target on five short cases. Three 24-token requests also
  matched in greedy and speculative mode at two threads, and in greedy mode
  at three threads. These tests are not exhaustive.
- For the longer requests, two-thread greedy decode was 2.244-2.267 tokens/s;
  speculative decode was 2.060-2.534 tokens/s depending on the prompt.
  Three target threads did not improve the greedy result. The sample is too
  small and repetitive to establish a general speedup.

Detailed commands, outputs and limitations are in
[phase3_7b_cpu_runtime_20261211.txt](../../results/phase3_7b_cpu_runtime_20261211.txt)
and [phase3_7b_rpi58_preflight_20261211.txt](../../results/phase3_7b_rpi58_preflight_20261211.txt).
The latter's build-approval blocker is historical. Network results are linked
from [VALIDATION.md](VALIDATION.md).

## Completed evidence (0.5B scope only)

The following prior gates have already been reported as passed and are not being
restarted here:

- The standalone CPU draft parity/build report records `ctest` 6/6 and greedy
  token equality on its tested realistic prompts and token budgets.
- The three-Pi5 distributed report records exact token equality against the
  single-node CPU baseline; the four-Pi report records exact equality for its
  one-shot and serve-mode requests.

These are 0.5B results on their recorded topologies. They do not validate the
7B CPU checkpoint conversion, the current 7B worker configuration, the
`rpi8c` coordinator plus `rpi5d`/`rpi58` target layout, or speculative decoding
on their own; the bounded 7B results above provide separate evidence.
The three-Pi5 report also measured lower single-request throughput than its
single-node baseline; it did not demonstrate a speedup.

## Phase 0 — Freeze the test contract

- Confirm the target checkpoint, tokenizer files, CPU weight format, context limit and
  draft/target valid-token ranges.
- Record checksums and manifest metadata for the exact target and draft artifacts.
- Inventory available RAM, CPU model, thermal/throttling state, network link and
  existing model/binary paths on the three assigned Pis.
- Define the output file for new evidence; never overwrite existing benchmark results.
- Reconcile the current `to-do.md` launch commands with the selected host roles,
  binary CLI and on-disk model format before starting any process.

**Gate:** every artifact is identified and each worker's planned layer range and memory
budget are explicit. If the target files are AXCL-only, stop: they are not CPU worker
shards. If the named binary or model path is absent, or its CLI/configuration does not
match the command, do not launch the command.

## Phase 1 — Prove the CPU-only build boundary

- Build only the CPU targets with AXCL disabled.
- Verify `littlebit-cpu`, `littlebit-worker` and `littlebit-coordinator` have no
  `libaxcl` dependency.
- Run existing CPU unit and distributed integration tests without modifying the
  existing Python environment or AXCL deployments.
- Preserve the current scalar reference path and NEON optimization path.

**Gate:** clean CPU build, tests pass, and the binary dependency check confirms no
AXCL runtime dependency.

## Phase 2 — Generalize CPU model loading

- Replace the worker's fixed 0.5B model selection with validated manifest-driven model
  configuration.
- Add the 7B model configuration, including its vocabulary, attention dimensions,
  tensor shapes, positional settings and tokenizer identity.
- Add or validate a CPU-compatible exporter for each required 7B layer shard,
  embeddings, final norm and head. Keep format versioning and exact-size checks.
- Ensure a worker maps only its assigned layers and required boundary tensors.

**Gate:** single-process CPU reference inference loads the exact 7B bundle and produces
finite logits and repeatable greedy token IDs for fixed prompts. This gate requires
target-compatible artifacts; an M63 `.axmodel` directory does not satisfy it.

## Phase 3 — Distributed 7B greedy inference

- Assign contiguous target layer ranges to `rpi5d` and `rpi58`.
- Add manifest/protocol compatibility checks and explicit worker readiness metadata.
- Verify stage-to-stage hidden-state positions and final target logits/token results.
- Compare distributed target outputs against a single-process reference using the same
  quantized weights and tokenizer.

**Gate:** exact greedy token-ID equality across prompts, reset cycles and context
boundaries; no shard-position mismatch, worker error or memory pressure.

## Phase 4 — Draft/target speculative verification

- Extend the coordinator to load and run the 0.5B CPU draft on `rpi8c`.
- Add batched target verification results and per-worker KV commit/rollback.
- Start with width four; preserve a target-only greedy fallback for edge cases such as
  invalid draft IDs or unavailable rollback state.
- Test acceptance and rejection at each proposal position, EOS, no acceptance,
  context exhaustion and repeated reset.

**Gate:** every emitted token sequence matches target-only greedy decoding exactly on
the same prompts, including all rollback and boundary cases.

## Phase 5 — Measure and optimize

- Measure target-only and speculative runs with the same model artifacts, prompts,
  context lengths, thread counts and thermal conditions.
- Record draft time, target verification time, network transfer time, accepted
  proposals, emitted tokens per cycle, prompt throughput, decode throughput, RSS,
  temperature and throttling.
- Optimize shard balance, CPU threading and serialization only after correctness is
  stable. Re-run the full correctness gate after each optimization.

**Gate:** publish a new, reproducible result file with raw measurements and explicit
limitations. Keep estimates separate from measured results; do not claim speedup unless
the matched end-to-end measurement supports it.

## Deployment boundary

Deployment to the Pis requires verified binaries, model manifests and explicit
shutdown/cleanup instructions. No k3s workflow, service installation, privileged
operation, NPU action or destructive file replacement is part of this design.
