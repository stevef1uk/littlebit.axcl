# Native C++ / PyTorch BF16 parity

## Recommendation: NO-GO for now

The observed routing tie matches, but scalar native expert arithmetic is not
bit-exact: expert 95 and the final aggregate differ. There is no independently
approved numerical tolerance. Review these discrepancies and the
backend/version dependency before deciding whether to authorize a broader
controlled corpus. This is not authorization for a BF16 runtime.

## Measured result

One local CPU case, one thread: tokens `[151644, 872, 198]`, positions
`[17, 18, 19]`, layer 2 token 0, pinned Qwen3 checkpoint. The prior JSON
contained metrics rather than captured tensor data, so the exact test path was
regenerated through reference layers 0 and 1; the observed tie and full
reference route were checked against the prior result. The new JSON records
hashes of the regenerated input, post-normalization input and router logits.
Identical operands and checkpoint tensors were used for each isolated
comparison. This is not a full-model generation or a Pi measurement.

| Comparison | Different elements | Max absolute | RMS |
| --- | ---: | ---: | ---: |
| FP32 to BF16, 195,836 finite representable and midpoint-neighbor values | 0 | 0 | 0 |
| Input / post-attention RMSNorm, BF16 `[1,2048]` each | 0 / 0 | 0 / 0 | 0 / 0 |
| Router logits, BF16 `[128]` | 0 | 0 | 0 |
| Router softmax, FP32 `[128]` | 128 | 3.7252903e-8 | 5.0363639e-9 |
| Router normalized weights, BF16 `[8]` | 0 | 0 | 0 |
| Expert 95 up projection, BF16 `[1,768]` | 1 | 0.0009765625 | 0.0000352387 |
| Expert 95 down projection, BF16 `[1,2048]`, identical product input | 2 | 0.0000305176 | 0.00000067435 |
| Expert 95 full weighted pipeline, BF16 `[1,2048]` | 33 | 0.0001220703 | 0.00000356149 |
| Isolated BF16 aggregate, identical weighted expert inputs `[1,2048]` | 0 | 0 | 0 |
| Full native expert aggregate, BF16 `[1,2048]` | 1 | 0.00048828125 | 0.0000107896 |

All isolated gate projections, SiLU, products and route-weight
multiplications matched bit-for-bit for all eight experts. All other
isolated up/down projections matched exactly. The other seven full weighted
expert pipelines matched exactly. Gate/up inputs are BF16 `[1,2048]` with
BF16 `[768,2048]` weights; down uses BF16 `[1,768]` and BF16 `[2048,768]`.
RMSNorm uses BF16 input and BF16 `[2048]` checkpoint weight, FP32 variance
and normalization, then BF16 rounding before BF16 weight multiplication.
The native isolated aggregate adds the reference weighted outputs in ascending
expert order, rounding each BF16 addition; the manual reference aggregate
also matched the Transformers MoE output exactly. Full native aggregation
instead uses native expert outputs, with the same reference BF16 route weights.

Exact BF16 agreement includes bit-pattern comparison, including signed zero.
The conversion corpus excludes non-finite values. Individual operation input
and output dtypes, shapes, counts, errors and agreement flags are in the
[machine-readable results](bf16_native_parity_v2_20270101.json). There is no
claimed acceptance threshold for the measured differences.

## Routing and dependencies

Both reference and native router logits for experts 16 and 42 were `-5.75`.
Reference and native both selected, in order,
`[113, 77, 78, 40, 95, 45, 93, 16]`; expert 42 was not selected. This held
for native routing with either the reference or native logits. Despite
different FP32 softmax values, the selected BF16 route weights matched.

The native test uses the value-only `nth_element`/`sort` algorithm used by
the inspected PyTorch CPU top-k for 128 elements and k=8. It does **not**
break ties by expert ID. Its tied result is contingent on the selection
algorithm, comparator, standard library and actual softmax values; matching
this case does not guarantee another tie or platform. The existing FP32
runtime's expert-ID tie policy was not modified or used as evidence.

Reference: PyTorch `2.8.0+cu128`, Transformers `4.55.0`, CPU AVX512,
MKLDNN enabled, oneDNN 3.7.1, MKL 2024.2, CPU execution on AMD Ryzen 7
8700G. Native: scalar C++ BF16 storage and explicit rounding boundaries,
FP32 accumulation, GCC 14.2.0, libstdc++ `6.0.33`, glibc/libm 2.41, with
`-O2 -ffp-contract=off`. The reference wheel reports GCC 13.3. The native
code does not call PyTorch or claim native BF16 hardware arithmetic. The
exact source of projection differences is not established; reference
`F.linear` and `matmul` are not independent backend evidence.

## Reproduction

The isolated [C++ harness](research/moe_four_worker/bf16_native_parity_20270101.cpp)
and [Python reference driver](research/moe_four_worker/bf16_native_parity_20270101.py)
are separate from the persistent runtime. The first
[result](bf16_native_parity_20270101.json) is retained; the v2 result adds
isolated aggregation, a Transformers MoE cross-check and input hashes.
Use fresh paths; the driver refuses to overwrite results:

```sh
g++ -std=c++17 -O2 -ffp-contract=off -fPIC -shared \
  research/moe_four_worker/bf16_native_parity_20270101.cpp -o /tmp/bf16_native_new.so
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 \
  HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/stevef/dev/macko_spmv/.venv/bin/python \
  research/moe_four_worker/bf16_native_parity_20270101.py \
  models/qwen3-coder-30b-a3b-instruct-bf16-b2cff646 \
  /tmp/bf16_native_new.so /tmp/bf16_native_new.json
```

Compiler jobs require project approval; the specific experiment above was
authorized. No existing runtime, protocol, checkpoint fingerprinting,
environment, Pi, or production code was changed.
