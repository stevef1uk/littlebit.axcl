# Four-worker synthetic MoE experiment

This standalone research prototype does not load model files, modify the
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
64 scalar tokens, 128 experts, top-k 8, 64 records per expert and 768 payload
bytes. These are deliberately small synthetic inputs, not model activations.
The synthetic integer expert function is `2 * input + 17 * expert + token`.
The coordinator multiplies by the router's float weight and sums in the
router's expert-grouped route order, independent of response arrival order.
The in-process reference shares the router and arithmetic with the distributed
path. Hand-calculated top-one, unequal-weight, and order-sensitive top-three
vectors provide additional independent checks. The order-sensitive test
requires IEEE binary32 round-to-nearest. Exact equality is not asserted across
different floating-point environments.

Worker responses are checked against the experiment, request, worker, expert,
route and token identities, expected batch count, and synthetic value. Workers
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

All header fields are little-endian unsigned 32-bit integers. The 40-byte
header contains, in order: magic `MOE1`, version 2, type (work 1, result 2,
stop 3, stopped 4, test-only deferred 5, test-only resume 6), experiment ID,
request ID, worker ID, expert ID, record count, payload length, and response
status. Only status zero is accepted; a worker
failure is signalled by connection closure and a nonzero process exit. Work
and result request ID is expert ID plus one. Stop and stopped have request zero,
expert `0xffffffff`, and an empty payload. The coordinator requires each
worker's stopped acknowledgement and rejects trailing data before success.

Each 12-byte record contains route ID, token ID and the bit representation of
a signed 32-bit synthetic input or result. Frame lengths, identities, duplicate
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
