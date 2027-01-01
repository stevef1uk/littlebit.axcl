# BF16 projection discrepancy investigation

## Recommendation: not worth pursuing portable bit-exact parity yet

No tested independent scalar variant matched every BF16 expert intermediate.
Some matched the final aggregate for this one token while still differing
inside expert 95. Continue to treat the BF16 runtime as NO-GO. Exact parity
might be possible with a pinned reference backend and its reduction behavior,
but that dependency and cross-platform behavior have not been established.
No general error bound or tolerance is justified by this single case.

## What changed the result

The original input, post-norm activation and logits were regenerated with
the same SHA-256 values as the earlier experiment. The same checkpoint BF16
weights and reference inputs were used. The prior baseline was reproduced
for every expert and stage, including the tie and exact selected set
`[16, 40, 45, 77, 78, 93, 95, 113]`. The native top-k code was not changed.

Expert 95's first differing output elements were:

| Projection / index | Original native BF16 | PyTorch BF16 | FP64 `math.fsum` dot | BF16 midpoint |
| --- | ---: | ---: | ---: | ---: |
| Up / 709 | -0.2119140625 | -0.212890625 | -0.212402352162826 | -0.21240234375 |
| Down / 243 | -0.000002548098564 | -0.000002562999725 | -0.000002547880285 | -0.000002555549145 |
| Down / 405 | -0.007781982422 | -0.007751464844 | -0.007766720653 | -0.007766723633 |

These are different BF16 bit patterns, not a tolerance comparison. The up
dot is only about `8.41e-9` from its BF16 midpoint; down 405 is about
`2.98e-9` from its midpoint. FP32 reduction changes can cross these
boundaries. On down 243, the accurately summed FP64 dot lies on the original
native side of the midpoint, not the PyTorch side: greater precision alone
cannot be assumed to reproduce the reference's reduction.

Changing the native FP32 reduction order changed the affected BF16 outputs.
Reverse and eight-lane reductions corrected the isolated up discrepancy,
but each left two isolated down discrepancies. FP64 accumulation followed
by FP32 and BF16 rounding left three down discrepancies. Explicit `std::fma`
and the tested compiler contraction setting retained the original mismatch
counts. These observations support **accumulation/reduction order and
rounding near BF16 boundaries** as the likely cause; they do not prove the
internal accumulation order or instruction sequence used by PyTorch.

With MKLDNN disabled, PyTorch's isolated up result was unchanged, while two
down elements changed relative to its default result. This demonstrates
configuration sensitivity in this case, not which individual kernel was
used or a portable recipe for matching it. `F.linear` and `matmul` are not
treated as independent backend evidence.

## Before/after: all eight experts

Numbers below are **total different BF16 elements across all eight experts**,
using identical reference operands for isolated stages. Full weighted
pipelines use each variant's own preceding stages. Aggregate is the final
`[1,2048]` BF16 output. No differences were accepted as passes.

| C++ projection reduction | Gate | Up | SiLU | Product | Down | Weight | Full weighted | Aggregate |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original forward FP32 | 0 | 1 | 0 | 0 | 2 | 0 | 33 | 1 |
| Reverse FP32 | 0 | 0 | 0 | 0 | 2 | 0 | 2 | 0 |
| Two FP32 lanes | 0 | 1 | 0 | 0 | 4 | 0 | 77 | 1 |
| Four FP32 lanes | 0 | 1 | 0 | 0 | 3 | 0 | 33 | 1 |
| Eight FP32 lanes | 0 | 0 | 0 | 0 | 2 | 0 | 2 | 0 |
| FP64, then FP32, then BF16 | 0 | 0 | 0 | 0 | 3 | 0 | 3 | 0 |
| Forward FP32 with explicit FMA | 0 | 1 | 0 | 0 | 2 | 0 | 33 | 1 |
| `-march=native`, contraction off | 0 | 1 | 0 | 0 | 2 | 0 | 33 | 1 |
| `-march=native`, contraction fast | 0 | 1 | 0 | 0 | 2 | 0 | 33 | 1 |

For the original, reverse, eight-lane and FP64 variants, the only non-exact
expert was 95; two lanes also introduced discrepancies for expert 16. The
final aggregate's exact match in some rows does not erase the intermediate
failures. For example, eight lanes had two differing expert-95 weighted
outputs, maximum absolute difference `2.384185791015625e-7`; their aggregate
nevertheless matched exactly.

BF16 conversion, both RMSNorms, router logits, and normalized route weights
also matched exactly in the recheck. The FP32 router softmax still differed
in 128 elements (maximum `3.7252903e-8`), without changing the route or
BF16 weights. Isolated aggregation and the manual Transformers reference
aggregation matched exactly. The
[JSON results](bf16_projection_diagnosis_v2_20270101.json) contain per-expert,
per-variant shapes, dtypes, exact bit counts, max absolute and RMS errors,
the affected values, accumulator observations and input/weight hashes.
The [first diagnosis result](bf16_projection_diagnosis_20270101.json) is
also preserved.

## Scope, backend and verification

The native variants are independent scalar C++, not native hardware BF16.
They use BF16 operands and output, FP32 accumulation unless otherwise
specified, and BF16 rounding at the same observed boundaries. Two/four/eight
lanes accumulate interleaved terms in FP32, then add lanes in ascending order.
The FP64 variant explicitly rounds to FP32 before BF16. The contraction
comparison changed only `-ffp-contract=off` versus `fast` with `-march=native`;
disassembly showed an additional fused instruction in the fast build. This
does not establish the compiler behavior for other source, compilers or CPUs.

Measured host: AMD Ryzen 7 8700G, x86-64, PyTorch `2.8.0+cu128`,
Transformers `4.55.0`, CPU AVX512, one thread, oneDNN 3.7.1 enabled by
default, MKL 2024.2, reference wheel built with GCC 13.3. Native builds used
GCC 14.2.0, libstdc++ 6.0.33 and glibc/libm 2.41. Build flags and the
complete PyTorch configuration are recorded in the JSON or its linked
baseline. No Pi, full-model generation, persistent runtime or Python
environment was changed.

The original forward result was reproduced across the eight checkpoint
experts. An additional synthetic check compared the original and new forward
implementation on five vector sizes and checked all seven explicit reduction
variants against exact integer dot products. The new source is the
[C++ experiment](research/moe_four_worker/bf16_projection_diagnosis_20270101.cpp)
and [Python driver](research/moe_four_worker/bf16_projection_diagnosis_20270101.py);
the [original sources](research/moe_four_worker/bf16_native_parity_20270101.cpp)
and [previous results](bf16_native_parity_v2_20270101.json) remain intact.
This result does not authorize implementation or further corpus testing.

To reproduce, with separate approval for compiler jobs, use fresh paths:

```sh
build_dir=$(mktemp -d)
g++ -std=c++17 -O2 -ffp-contract=off -fPIC -shared \
  research/moe_four_worker/bf16_native_parity_20270101.cpp -o "$build_dir/base.so"
g++ -std=c++17 -O2 -ffp-contract=off -fPIC -shared \
  research/moe_four_worker/bf16_projection_diagnosis_20270101.cpp -o "$build_dir/variants.so"
g++ -std=c++17 -O2 -march=native -ffp-contract=off -fPIC -shared \
  research/moe_four_worker/bf16_projection_diagnosis_20270101.cpp -o "$build_dir/off.so"
g++ -std=c++17 -O2 -march=native -ffp-contract=fast -fPIC -shared \
  research/moe_four_worker/bf16_projection_diagnosis_20270101.cpp -o "$build_dir/fast.so"
env PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' TRANSFORMERS_OFFLINE=1 \
  HF_HUB_OFFLINE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /home/stevef/dev/macko_spmv/.venv/bin/python \
  research/moe_four_worker/bf16_projection_diagnosis_20270101.py \
  models/qwen3-coder-30b-a3b-instruct-bf16-b2cff646 \
  "$build_dir/base.so" "$build_dir/variants.so" "$build_dir/off.so" "$build_dir/fast.so" \
  bf16_native_parity_v2_20270101.json /tmp/bf16_projection_diagnosis_new.json
```

The output is opened exclusively and will not overwrite an existing result.
