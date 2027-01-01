# Four-worker MoE experiment

This standalone research prototype does not modify model files or the
production protocol, or contact the Pis. Its own CMake project compiles the
existing MoE router and socket RAII helper directly. `socketpair` connects four
forked local workers; nonblocking I/O and coordinator-observed deadlines are
used instead of the socket helper's blocking transfer functions. This is not
a production service or a network benchmark.

## Run only after compilation and tests are explicitly authorized

From the repository root, using a fresh build directory:

```sh
build_dir="$(mktemp -d /tmp/littlebit-moe-four-worker.XXXXXX)"
cmake -S research/moe_four_worker -B "$build_dir"
cmake --build "$build_dir" --parallel 2
ctest --test-dir "$build_dir" --output-on-failure
```

No dependency installation is required by the project definition. This
milestone supports Linux with GCC or Clang, CMake, and C++17; both the
experiment and the linked socket helper depend on Linux `MSG_NOSIGNAL`. The
build disables fast-math and floating-point contraction for the experiment
and tests.

## Invariants and limits

The existing router selects and groups routes. An expert has exactly one owner
among four workers. Every expert, including one with no routes, is sent once;
there is at most one outstanding expert batch per worker. Per batch, limits are
64 tokens, 128 experts, top-k 8 and 64 records per expert. Tensor mode supports
hidden dimensions up to 2048 and intermediate dimensions up to 768, with
bounded FP32 activation payloads. The gated expert calculation is
`down(silu(gate(x)) * up(x))`. Weights and inputs are supplied by the caller.
The tensor demonstration uses generated weights; the checkpoint demonstration
reads the actual router and selected expert matrices without modifying them.
The synthetic integer expert function is `2 * input + 17 * expert + token`.
The coordinator multiplies by the router's float weight and sums in the
router's expert-grouped route order, independent of response arrival order.
The in-process reference shares the router and arithmetic with the distributed
path. Hand-calculated top-one, unequal-weight, and order-sensitive top-three
vectors provide additional independent checks. The order-sensitive test
requires IEEE binary32 round-to-nearest. Exact equality is not asserted across
different floating-point environments.

Worker responses are checked against the experiment, request, worker, expert,
route and token identities and expected batch count. Scalar results are also
checked against the synthetic value; tensor numerical correctness requires a
separate reference comparison. Workers
validate incoming routes and inputs against the original plan before modifying
their state. Duplicate, missing or unexpected results fail the entire run.

The coordinator polls all active worker sockets concurrently, including during
shutdown, and drains ready data before declaring a deadline expired. These are
coordinator-observed deadlines: Unix stream sockets do not provide the time
that a complete frame arrived. If polling is delayed, including if the
coordinator is suspended, a response received after its nominal deadline may
still be accepted, potentially well after that deadline. Timeout checks are
therefore not a strict guarantee of arrival time or wall-clock completion.
Total duration also depends on the number of expert batches. Aggregation
remains in fixed route order.

Children close every descriptor except their own socket, using Linux
`close_range` when available and otherwise enumerating `/proc/self/fd` or
`/dev/fd`. If neither safe mechanism is available, a worker fails closed.
Workers request `PR_SET_PDEATHSIG` and check for the parent-death race. On
ordinary failure the coordinator closes sockets, gives each child a short
grace period, then sends `SIGKILL` and waits up to two seconds per child. It
reports PIDs that remain alive or whose ownership cannot be verified; an
uninterruptible process cannot be guaranteed to exit within that period. PID
ownership is checked with `waitpid` before signalling. The fork-based entry
point is only for a single-threaded standalone process with default `SIGCHLD`
handling; no retries or partial successes are supported.

## Experimental wire format

All header fields are little-endian unsigned 32-bit integers. The 44-byte
header contains, in order: magic `MOE1`, version 3, type (work 1, result 2,
stop 3, stopped 4, test-only deferred 5, test-only resume 6, tensor work 7,
tensor result 8), experiment ID,
request ID, worker ID, expert ID, record count, payload length, and response
status, followed by tensor width (zero for scalar and control frames).
Only status zero is accepted; a worker
failure is signalled by connection closure and a nonzero process exit. Work
and result request ID is expert ID plus one. Stop and stopped have request zero,
expert `0xffffffff`, and an empty payload. The coordinator requires each
worker's stopped acknowledgement and rejects trailing data before success.

Each scalar record contains route ID, token ID and the bit representation of
a signed 32-bit synthetic input or result. Tensor records instead contain route
ID, token ID and `width` FP32 values. Frame lengths, identities, duplicate
route IDs, ownership and bounds are validated before use. Malformed input
causes the worker to exit rather than accept another message; the coordinator
fails the experiment and cleans up the remaining workers.

The prepared tests cover balanced and uneven ownership, empty input and empty
experts, malformed frames, altered routes and values, deterministic reordered
responses, inherited descriptors, worker exit, timeout and repeatability.
The parent-death and notification-failure tests use a test subreaper,
incrementally track worker PIDs, and inspect `/proc` for unreported adopted
children, including a deliberately interrupted partial startup. They require a
standalone test process without pre-existing children and a mounted `/proc`.

## Local validation, 2027-01-01

On Linux x86-64, GCC 14.2.0 and CMake 3.31.6, the standalone project
configured and built with Unix Makefiles, two build jobs, and an unset CMake
build type. The single registered CTest test, which contains the cases
described above, passed in ten consecutive full-suite repetitions: 10 passed,
0 failed, 0 skipped. The failure-injection cases check for remaining children
after each rejected experiment. No experiment processes were found after any
repetition. An initial run before the additional cleanup checks also passed.

After adding tensor transport, the Release build and complete test passed on
the same host. A one-token, generated-weight 2048-by-768 top-8 demonstration
matched the sequential reference exactly. One local run measured 0.0236 s
for the reference and 0.0186 s for four workers, with 71,408 bytes in each
direction including framing. These are not Qwen3 inference measurements.

The checkpoint demonstration reads the pinned layer-0 BF16 router and eight
selected BF16 experts, converts them to FP32 in memory, and executes the MoE
on one **synthetic** activation. NumPy independently computes router logits
and expert outputs; the experiment uses the existing router for top-8
selection and normalized weights. The metadata hashes and tensor shapes are
checked; this does not re-hash all checkpoint shards. Run with an existing
Python interpreter that provides NumPy:

```sh
env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 research/moe_four_worker/qwen3_checkpoint_demo.py \
  models/qwen3-coder-30b-a3b-instruct-bf16-b2cff646 \
  "$build_dir/moe_checkpoint_demo"
env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m unittest discover -s research/moe_four_worker \
  -p 'test_checkpoint_demo.py' -v
```

In one 2027-01-01 x86-64 Release run, selected experts were
16, 18, 58, 60, 80, 99, 100 and 112, with owner counts 5/0/2/1. The
four-worker result matched the sequential C++ result exactly and the NumPy
reference within `rtol=1e-4, atol=1e-6` (maximum absolute error
5.59e-9). Sequential C++ execution took 0.0240 s and four-worker execution
took 0.0407 s; NumPy reference execution including tensor reads took 0.0418 s.
Socket traffic was 71,408 bytes in each direction. Sampled process-tree RSS
peaked at 826,844 KiB; the accounting limitations described below apply.
These are measurements of one local MoE layer, not end-to-end inference or
Pi performance. The reference does not emulate BF16 arithmetic rounding.
The Release CTest suite, six checkpoint-loader unit tests, and a separate
Debug ASan/UBSan CTest run passed locally.

## Checkpoint-backed transformer layer

The experimental layer loads token embeddings, layer-0 normalization,
attention, router and selected expert weights from the pinned checkpoint.
It performs grouped-query causal attention, Q/K normalization, default RoPE,
both residuals and four-worker MoE execution in FP32. BF16 weights are
converted in memory; BF16 intermediate rounding and KV caching are not
implemented. It is not end-to-end model generation.

The standalone execution path requires NumPy but not Transformers or PyTorch:

```sh
env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 research/moe_four_worker/qwen3_layer_demo.py \
  models/qwen3-coder-30b-a3b-instruct-bf16-b2cff646 \
  "$build_dir/moe_checkpoint_demo" --mode worker
```

The independent reference is the installed Hugging Face Transformers 4.55.0
`Qwen3MoeDecoderLayer` and PyTorch 2.8.0 on CPU. Validation compares every
selected worker expert and intermediate tensor with `rtol=1e-4, atol=1e-5`.
It covers three actual token embeddings at positions 0/1/2 and a second case
at 17/18/19 with the last key masked. Expert selections match per token.
For example, using an existing environment containing NumPy, PyTorch,
Transformers and safetensors:

```sh
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 \
  HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  "$reference_python" research/moe_four_worker/qwen3_layer_validation.py \
  models/qwen3-coder-30b-a3b-instruct-bf16-b2cff646 \
  "$build_dir/moe_checkpoint_demo"
env PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python3 -m unittest discover -s research/moe_four_worker -p 'test_*.py' -v
```

In one 2027-01-01 x86-64 Release run, the maximum absolute errors across the
two cases were: embeddings/input norm 0; Q/K/V projections
8.20e-8/5.96e-8/3.36e-8; Q/K normalization and RoPE 1.05e-5/9.54e-6;
attention probabilities/context/output 5.37e-7/6.80e-8/5.37e-7; post-attention
norm 2.63e-6; router logits 4.77e-6; individual experts 3.10e-6; and final
residual output 8.35e-7. Same-input diagnostics measured Q/K normalization
differences of 1.91e-6/3.82e-6 and RoPE differences up to 6.56e-6.

For the first case, the resident-weight Transformers layer took 25.9 ms.
The experimental sequential and four-worker pipelines took 258.1 ms and
303.0 ms, including embedding reads, selected-expert reads, subprocess
startup and IPC but excluding attention-weight preloading. The sequential
pipeline uses Python plus a C++ subprocess; it is not one OS process.
Worker MoE execution alone took 105.8 ms versus 68.2 ms sequentially.
The four workers handled 8/7/7/2 routes and exchanged 202,608 bytes in each
direction. Work-frame encoding and sends took 0.634 ms; collection took 56.4 ms
and includes worker computation, not just communication. Sampled process-tree
RSS peaked at 3,292,256 KiB, counting shared pages repeatedly and potentially
missing brief peaks. These are local measurements, not Pi performance.
In a separate final run, sampled process-tree PSS peaked at 1,652,291 KiB
and RSS at 3,293,512 KiB. These include the independent reference and can
miss brief peaks; PSS apportions shared pages. That run measured 235.4 ms
for the sequential pipeline and 300.9 ms for the worker pipeline, under
the same timing scope as above.
The Release CTest suite, 13 Python regressions and Debug ASan/UBSan CTest
passed. The validation initially exposed a reference-capture shape error and
then a diagnostic name-shadowing error; both were corrected before this run.

The initial build took 1.214 seconds; each repeated test run took 0.578-0.587
seconds including the measurement wrapper. Sampled process-tree RSS peaked at
218,380 KiB for the build and 29,124 KiB across the repeated tests. RSS was
summed across processes every approximately 20 ms, so shared pages may be
counted more than once and short-lived peaks may be missed. The build directory
occupied 2,744 KiB after testing, including logs; this is not a measured peak
disk usage. These figures describe local validation, not inference performance.

Resource estimates, not measurements: allow approximately 512 MiB RAM and
50 MiB free build storage for a two-job build, and 64 MiB RAM for the
four-worker synthetic run. Actual toolchain and operating-system use may
exceed these estimates; `/tmp` may be memory-backed.
