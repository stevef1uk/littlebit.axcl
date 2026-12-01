# Paging-free Qwen2.5-Coder-14B hybrid result — 2026-12-01

## Configuration

The deployed runtime uses 42 resident AX8850 NPU S4 layers (`0..41`), six
resident CPU INT4 transformer layers (`42..47`), and the CPU INT4 output head.
The CPU layers use independent FP32 KV caches, sequential causal prefill,
split-half RoPE (`theta=1,000,000`), GQA, stable softmax, and the exported
blockwise INT4 matrices. The runtime does not page NPU layers.

Testing used the existing Pi Python environment, two native CPU threads,
`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, direct stable mains USB-C power,
and the existing addition prompt. No model rebuild, training, GPU benchmark,
dependency upgrade, service change, or privileged command was used.

## Measured results

### Residency

| Measurement | Result |
|---|---:|
| Initial CMM | 66 MiB |
| CMM after 42 NPU layers | 6,701 MiB |
| AX8850 CMM capacity | 7,040 MiB |
| Remaining CMM | 339 MiB |
| NPU layers resident | 42 |
| CPU INT4 layers resident | 6 |
| CMM after cleanup | 66 MiB |

### Two-run addition test

Prompt: `Write a Python function add_numbers(a, b) that returns their sum. Output only code.`

Both runs generated the same 17 visible tokens and the correct response:

```python
def add_numbers(a, b):
    return a + b
```

| Run | Prefill | Decode mean | Decode P95 | Total |
|---|---:|---:|---:|---:|
| 1 | 5.763 s | 1.093 s/token | 1.115 s/token | 24.347 s |
| 2 | 5.631 s | 1.092 s/token | 1.115 s/token | 24.195 s |

The measured warm decode throughput is approximately `0.915 tok/s`, below the
1 tok/s target and well below the 2 tok/s stretch goal. End-to-end visible
throughput including prompt prefill and generation was approximately
`0.70 tok/s` for each run. Reset reproducibility passed.

The Pi remained at 47 C with throttling `0x0` during the completed test.

## Implementation validation

- All six CPU layer metadata/assets loaded successfully.
- A real layer-42 INT4 step returned a finite `(5120,)` output.
- CPU KV-cache reset returned position zero and cleared both caches.
- A prefill cache-interface mismatch and one attention-axis error were found
  by smoke tests and fixed before the successful run.
- The nonfatal AXCL warning about `/tmp/axcl/axcl_logs.txt` permission remains;
  no privileged change was made.

The telemetry-enabled repeat smoke recorded 42 NPU load events before
generation and 42 afterward, with zero unload events in both snapshots. The
two runs produced token IDs `[73594, 12669, 198, 750]` identically. Measured
time-to-first-token was 9.595 s on the cold first run and 6.711 s on the warm
repeat; decode means were 1.112 and 1.092 s/token. CMM stayed at 6,701 MiB.
Host RAM used was 1,310–1,355 MiB, swap 736–778 MiB, CPU temperature rose from
45.2–50.7 C to 51.3–54.6 C, NPU temperature was 46–47 C, and throttling
remained `0x0`.

## Limitations and next optimization

The result demonstrates paging-free execution and correct short coding output,
but not broad coding quality or equivalence to the original BF16/S4 model.
CPU INT4 quantization is conventional blockwise INT4, not LittleBit binary
arithmetic. The remaining performance gap is small enough to investigate with
thread-count and component-timing measurements; the default runtime remains
two-threaded to preserve the validated baseline.

## Five-prompt sustained pass

The five historical coding categories were rerun in one process with all 42
NPU sessions retained. The non-addition prompts used a 64-token bound, so their
outputs are a bounded smoke evaluation rather than an EOS-quality assessment.
The addition prompt completed with the same correct 17-token response and EOS
behavior established above.

| Prompt category | Visible tokens | Decode mean | Decode P95 | Sustained |
|---|---:|---:|---:|---:|
| Addition | 17 | 1.097 s | 1.123 s | 0.912 tok/s |
| Binary search | 64 | 1.099 s | 1.126 s | 0.910 tok/s |
| Palindrome | 64 | 1.096 s | 1.126 s | 0.912 tok/s |
| Factorial debugging | 53 | 1.096 s | 1.124 s | 0.912 tok/s |
| LRU cache | 64 | 1.099 s | 1.126 s | 0.910 tok/s |

Every prompt retained `42` NPU load events before and after generation and
zero unload events in both snapshots. CMM remained 6,701 MiB for all prompts.
Across the pass, host RAM was approximately 1,329–1,358 MiB used, CPU
temperature rose from 45.2–50.7 C to 51.3–52.4 C, NPU temperature was 46–49 C,
and throttling remained `0x0`. The process cleaned up to 66 MiB CMM.

Raw logs and unique JSON results are retained in:

- `benchmarks/raw_qwen14b_hybrid_20261201_telemetry2.log`
- `benchmarks/raw_qwen14b_hybrid_20261201_five_prompts.log`
- `benchmarks/qwen14b_hybrid_cpu_run20261201_*.json`

## Persistent-device-KV validation — 2026-12-01

The optimized runtime is now the preferred validated runtime. The conventional
`runtime/qwen14b_hybrid_cpu.py` remains available as the full-cache regression
reference. No driver, installed library, service, Python environment, or model
asset was modified. `docs/DESIGN.md` remains unchanged.

### Numerical equivalence, context limits, and cache reset

The conventional and persistent runtimes were run in separate processes with
42 NPU layers resident. Complete vocabulary logits were saved for each case.
At lengths 8, 20, and 39, the two runs had max and mean absolute logit
difference `0.0` and identical greedy token IDs over prefill plus three
decode steps. The additional context test used prompt lengths 8, 127, 128,
and 129, then a 1,023-token context formed by cycling valid formatted-prompt
token IDs. It captured full-vocabulary logits at prefill and decode positions
128, 255, 639, and 1022.

All ten selected logit vectors (each `[152064]`) matched bit-for-bit between
the runtimes. After reaching position 1023, both runtimes reset to an
8-token prompt and reproduced the fresh short-prompt logits exactly. The
prefill boundary and maximum supported decode position completed without
buffer-bound errors. The 895 decode updates to the maximum context took
1,018.3 seconds conventionally and 539.7 seconds with persistent K/V.
CMM remained 6,701 MiB; after explicit AXCL cleanup it returned to 66 MiB.
Throttling was `0x0`; post-run CPU/NPU temperatures were 52.35/45 C
(conventional) and 56.2/50 C (persistent).

Artifacts:

- `benchmarks/kv_compare_conventional_20261201_124658.{json,npz}`
- `benchmarks/kv_compare_persistent_20261201_124952.{json,npz}`
- `benchmarks/hybrid_kv_edge_conventional_20261201_130223.{json,npz}`
- `benchmarks/hybrid_kv_edge_persistent_20261201_132243.{json,npz}`
- `benchmarks/raw_hybrid_kv_edge_conventional_20261201_130218.log`
- `benchmarks/raw_hybrid_kv_edge_persistent_20261201_132238.log`

### Five coding prompts, 256-token generation cap

Both runs used identical greedy decoding, the same system/user prompts, and
the same 256-token maximum. The five results generated 363 visible tokens in
each runtime; all five terminated through EOS, so none were cut off by the
token limit. Complete token sequences, terminators, and response text are
preserved in the JSON artifacts. All five sequences and responses were
identical between runtimes.

| Prompt | Tokens | Completion/quality assessment |
|---|---:|---|
| Addition | 17 | Correct and complete |
| Binary search | 88 | Correct and complete for a sorted input array |
| Palindrome | 69 | Correct for ASCII alphanumeric input; regex is ASCII-only, so Unicode alphanumeric characters are an unhandled edge case |
| Factorial | 53 | Correct and complete; rejects negatives and returns 1 for zero |
| LRU cache | 136 | Correct and complete; `OrderedDict` provides expected O(1) operations |

| Runtime | Decode mean | Median | P95 | Decode throughput | End-to-end visible throughput |
|---|---:|---:|---:|---:|---:|
| Conventional | 1.091 s | 1.085 s | 1.120 s | 0.917 tok/s | 0.846 tok/s |
| Persistent K/V | 0.558 s | 0.556 s | 0.581 s | 1.791 tok/s | 1.514 tok/s |

Mean TTFT across the five prompts was 6.54 s conventional and 7.39 s
persistent; load and prefill setup are excluded from decode throughput but
included in end-to-end visible throughput. CMM stayed at 6,701 MiB through
all prompts and returned to 66 MiB after cleanup.

Artifacts:

- `benchmarks/hybrid_kv_five_conventional_20261201_133944.json`
- `benchmarks/hybrid_kv_five_persistent_20261201_134932.json`
- `benchmarks/raw_hybrid_kv_five_conventional_20261201_133938_verified.log`
- `benchmarks/raw_hybrid_kv_five_persistent_20261201_134926_verified.log`

### 30-minute sustained hardware run

Persistent-KV inference ran for 1,816.2 seconds (30 min 16 s), completing 100
full addition generations and 1,700 decode steps. The measured decode latency
mean/median/P95 was 0.557/0.555/0.579 s, or 1.795 decode tokens/s. End-to-end
visible throughput, counting each short prompt prefill, was 0.936 tokens/s.
First-token latency averaged 6.51 s (median 6.49 s, P95 6.56 s).

- CMM was exactly 6,701 MiB at every pre/post-generation reading; it returned
  to 66 MiB after cleanup. All 42 session identities remained unchanged for
  every generation; no layer load/unload path runs inside generation.
- Throttling remained `0x0`. CPU temperature ranged 46.85–58.95 C and NPU
  temperature 42–47 C.
- Host RAM used ranged 1,221–1,323 MiB; minimum available RAM was 6,740 MiB.
  Swap used stayed 794–795 MiB (pre-existing allocation, not increasing).
- First-quarter versus last-quarter mean decode latency was 0.558 versus
  0.557 s, with no measurable degradation. No inference errors were logged.
- After cleanup, Pi uptime was 3 h 56 min, throttling `0x0`, CPU temperature
  50.5 C, CMM 66 MiB, and available RAM 7,552 MiB.

Artifacts:

- `benchmarks/hybrid_kv_sustained_persistent_20261201_135549.json`
- `benchmarks/raw_hybrid_kv_sustained_persistent_20261201_135544_30min.log`

### Baseline decision and limitations

The persistent-KV runtime passes the numerical, five-prompt, maximum-context,
cache-reset, residency, and 30-minute stability gates and is the preferred
runtime. The conventional runtime remains the regression reference. The
1.795 tok/s result is warm decode throughput; end-to-end short-prompt
throughput including prefill was 0.936 tok/s in the sustained run. The
remaining quality caveat from this prompt set is ASCII-only palindrome
filtering. Model quality equivalence to the original BF16 model was not
established. Existing application services were left active and unchanged.
AXCL still emits a nonfatal permission warning for `/tmp/axcl/axcl_logs.txt`.
