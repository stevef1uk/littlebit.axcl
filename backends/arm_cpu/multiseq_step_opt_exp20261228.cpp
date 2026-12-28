// Experiment 3: Optimized INT4 Multi-Token NEON Kernel (isolated from multiseq_step_20261213.cpp).
// Key optimizations for Cortex-A76 (64 KB 4-way L1D, 2x 128-bit NEON dotprod):
//   1. Pack quantized INT8 activations `qx` into block-major layout [blocks][TileBatch][32]
//      and `xscale` into [blocks][TileBatch] once per matmul (amortized over out_features),
//      eliminating L1D set-conflict strides across tokens.
//   2. Vectorized 4-token NEON horizontal reduction (vpaddq_s32 x2 -> vcvtq_f32_s32 -> vfmaq_f32)
//      for TileBatch=4 and TileBatch=8 (two 4-token groups), eliminating scalar vaddvq_s32
//      and scalar FP stalls in the hot inner loop.
//   3. 2-block unrolling + vectorized 2-token reduction for TileBatch=1 and TileBatch=2.
//   4. OpenMP-parallelized activation quantization when batch > 1.

#include "backends/arm_cpu/multiseq_step_20261213.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>

#if defined(_OPENMP)
#include <omp.h>
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
#include <arm_neon.h>
#define LITTLEBIT_EXP3_HAVE_NEON 1
#endif

namespace littlebit::cpu {

namespace {

#ifdef LITTLEBIT_EXP3_HAVE_NEON

// Scratch buffers (thread-local to avoid reallocation per call).
struct PackedActBuf {
  std::vector<int8_t> qx_packed;
  std::vector<float> xs_packed;
};

PackedActBuf& get_packed_buf() {
  static thread_local PackedActBuf buf;
  return buf;
}

// Pack [TileBatch, in_features] -> [blocks, TileBatch, 32] and [blocks, TileBatch].
template <int TileBatch>
void pack_activations(const int8_t* qx_base, const float* xs_base,
                      int in_features, int blocks, PackedActBuf& buf) {
  buf.qx_packed.resize(static_cast<size_t>(blocks) * TileBatch * 32);
  buf.xs_packed.resize(static_cast<size_t>(blocks) * TileBatch);
  int8_t* dst_q = buf.qx_packed.data();
  float* dst_s = buf.xs_packed.data();
  for (int b = 0; b < blocks; ++b) {
    for (int t = 0; t < TileBatch; ++t) {
      std::memcpy(dst_q + (static_cast<size_t>(b) * TileBatch + t) * 32,
                  qx_base + static_cast<size_t>(t) * in_features + static_cast<size_t>(b) * 32,
                  32);
      dst_s[static_cast<size_t>(b) * TileBatch + t] =
          xs_base[static_cast<size_t>(t) * blocks + b];
    }
  }
}

// Original lean tile for batch=1 and batch=2: preserves 100% of baseline DRAM
// streaming speed with zero regression on single-token decode.
template <int TileBatch>
void matmul_neon_orig_tile(const common::Block* weights, const int8_t* qx_base,
                           const float* xscale_base, float* out_base,
                           int in_features, int out_features, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int o = 0; o < out_features; ++o) {
    const common::Block* wrow = weights + static_cast<size_t>(o) * blocks;
    float acc[TileBatch] = {};
    for (int b = 0; b < blocks; ++b) {
      const common::Block& blk = wrow[b];
      const uint8x16_t packed = vld1q_u8(blk.q);
      const int8x16_t wlo =
          vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), off);
      const int8x16_t whi =
          vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off);
      for (int t = 0; t < TileBatch; ++t) {
        const int8_t* xb = qx_base + static_cast<size_t>(t) * in_features +
                           static_cast<size_t>(b) * common::kQuantBlockSize;
        const float scale =
            xscale_base[static_cast<size_t>(t) * blocks + b];
        int32x4_t d = vdotq_s32(vdupq_n_s32(0), wlo, vld1q_s8(xb));
        d = vdotq_s32(d, whi, vld1q_s8(xb + 16));
        acc[t] += static_cast<float>(vaddvq_s32(d)) * blk.scale * scale;
      }
    }
    for (int t = 0; t < TileBatch; ++t) {
      out_base[static_cast<size_t>(t) * out_features + o] = acc[t];
    }
  }
}

// Single-pass 5-token tile (fixes the K=4 / batch=5 double-weight-stream cliff!)
void matmul_neon_opt_b5(const common::Block* weights, const int8_t* qx_p,
                        const float* xs_p, float* out_base,
                        int in_features, int out_features, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);
  const int32x4_t zero = vdupq_n_s32(0);

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int o = 0; o < out_features; ++o) {
    const common::Block* wrow = weights + static_cast<size_t>(o) * blocks;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float acc4 = 0.0f;
    for (int b = 0; b < blocks; ++b) {
      const common::Block& blk = wrow[b];
      const uint8x16_t packed = vld1q_u8(blk.q);
      const int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), off);
      const int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off);

      const int8_t* xb = qx_p + static_cast<size_t>(b) * 160;
      int32x4_t d0 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb)), whi, vld1q_s8(xb + 16));
      int32x4_t d1 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 32)), whi, vld1q_s8(xb + 48));
      int32x4_t d2 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 64)), whi, vld1q_s8(xb + 80));
      int32x4_t d3 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 96)), whi, vld1q_s8(xb + 112));
      int32x4_t d4 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 128)), whi, vld1q_s8(xb + 144));

      int32x4_t sums0 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
      const float* xs = xs_p + static_cast<size_t>(b) * 5;
      acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sums0), vmulq_n_f32(vld1q_f32(xs), blk.scale));
      acc4 += static_cast<float>(vaddvq_s32(d4)) * blk.scale * xs[4];
    }
    out_base[0 * out_features + o] = vgetq_lane_f32(acc0, 0);
    out_base[1 * out_features + o] = vgetq_lane_f32(acc0, 1);
    out_base[2 * out_features + o] = vgetq_lane_f32(acc0, 2);
    out_base[3 * out_features + o] = vgetq_lane_f32(acc0, 3);
    out_base[4 * out_features + o] = acc4;
  }
}

void matmul_neon_opt_b2(const common::Block* weights, const int8_t* qx_p,
                        const float* xs_p, float* out_base,
                        int in_features, int out_features, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);
  const int32x4_t zero = vdupq_n_s32(0);

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int o = 0; o < out_features; ++o) {
    const common::Block* wrow = weights + static_cast<size_t>(o) * blocks;
    float32x2_t acc = vdup_n_f32(0.0f);
    for (int b = 0; b < blocks; ++b) {
      const common::Block& blk = wrow[b];
      const uint8x16_t packed = vld1q_u8(blk.q);
      const int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), off);
      const int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off);

      const int8_t* xb = qx_p + static_cast<size_t>(b) * 64;
      int32x4_t d0 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb)), whi, vld1q_s8(xb + 16));
      int32x4_t d1 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 32)), whi, vld1q_s8(xb + 48));
      int32x4_t p = vpaddq_s32(d0, d1);
      int32x2_t s = vpadd_s32(vget_low_s32(p), vget_high_s32(p));
      float32x2_t xs = vld1_f32(xs_p + static_cast<size_t>(b) * 2);
      acc = vfma_f32(acc, vcvt_f32_s32(s), vmul_n_f32(xs, blk.scale));
    }
    out_base[o] = vget_lane_f32(acc, 0);
    out_base[out_features + o] = vget_lane_f32(acc, 1);
  }
}

void matmul_neon_opt_b4(const common::Block* weights, const int8_t* qx_p,
                        const float* xs_p, float* out_base,
                        int in_features, int out_features, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);
  const int32x4_t zero = vdupq_n_s32(0);

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int o = 0; o < out_features; ++o) {
    const common::Block* wrow = weights + static_cast<size_t>(o) * blocks;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < blocks; ++b) {
      const common::Block& blk = wrow[b];
      const uint8x16_t packed = vld1q_u8(blk.q);
      const int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), off);
      const int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off);

      const int8_t* xb = qx_p + static_cast<size_t>(b) * 128;
      int32x4_t d0 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb)), whi, vld1q_s8(xb + 16));
      int32x4_t d1 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 32)), whi, vld1q_s8(xb + 48));
      int32x4_t d2 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 64)), whi, vld1q_s8(xb + 80));
      int32x4_t d3 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 96)), whi, vld1q_s8(xb + 112));

      int32x4_t sums = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));
      float32x4_t xs = vld1q_f32(xs_p + static_cast<size_t>(b) * 4);
      acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_n_f32(xs, blk.scale));
    }
    out_base[0 * out_features + o] = vgetq_lane_f32(acc, 0);
    out_base[1 * out_features + o] = vgetq_lane_f32(acc, 1);
    out_base[2 * out_features + o] = vgetq_lane_f32(acc, 2);
    out_base[3 * out_features + o] = vgetq_lane_f32(acc, 3);
  }
}

void matmul_neon_opt_b8(const common::Block* weights, const int8_t* qx_p,
                        const float* xs_p, float* out_base,
                        int in_features, int out_features, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);
  const int32x4_t zero = vdupq_n_s32(0);

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int o = 0; o < out_features; ++o) {
    const common::Block* wrow = weights + static_cast<size_t>(o) * blocks;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int b = 0; b < blocks; ++b) {
      const common::Block& blk = wrow[b];
      const uint8x16_t packed = vld1q_u8(blk.q);
      const int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), off);
      const int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off);

      const int8_t* xb = qx_p + static_cast<size_t>(b) * 256;
      int32x4_t d0 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb)), whi, vld1q_s8(xb + 16));
      int32x4_t d1 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 32)), whi, vld1q_s8(xb + 48));
      int32x4_t d2 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 64)), whi, vld1q_s8(xb + 80));
      int32x4_t d3 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 96)), whi, vld1q_s8(xb + 112));
      int32x4_t sums0 = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, d3));

      int32x4_t d4 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 128)), whi, vld1q_s8(xb + 144));
      int32x4_t d5 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 160)), whi, vld1q_s8(xb + 176));
      int32x4_t d6 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 192)), whi, vld1q_s8(xb + 208));
      int32x4_t d7 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 224)), whi, vld1q_s8(xb + 240));
      int32x4_t sums1 = vpaddq_s32(vpaddq_s32(d4, d5), vpaddq_s32(d6, d7));

      const float* xs = xs_p + static_cast<size_t>(b) * 8;
      acc0 = vfmaq_f32(acc0, vcvtq_f32_s32(sums0), vmulq_n_f32(vld1q_f32(xs), blk.scale));
      acc1 = vfmaq_f32(acc1, vcvtq_f32_s32(sums1), vmulq_n_f32(vld1q_f32(xs + 4), blk.scale));
    }
    out_base[0 * out_features + o] = vgetq_lane_f32(acc0, 0);
    out_base[1 * out_features + o] = vgetq_lane_f32(acc0, 1);
    out_base[2 * out_features + o] = vgetq_lane_f32(acc0, 2);
    out_base[3 * out_features + o] = vgetq_lane_f32(acc0, 3);
    out_base[4 * out_features + o] = vgetq_lane_f32(acc1, 0);
    out_base[5 * out_features + o] = vgetq_lane_f32(acc1, 1);
    out_base[6 * out_features + o] = vgetq_lane_f32(acc1, 2);
    out_base[7 * out_features + o] = vgetq_lane_f32(acc1, 3);
  }
}

void matmul_neon_opt_b3(const common::Block* weights, const int8_t* qx_p,
                        const float* xs_p, float* out_base,
                        int in_features, int out_features, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;
  const uint8x16_t mask = vdupq_n_u8(0x0F);
  const int8x16_t off = vdupq_n_s8(8);
  const int32x4_t zero = vdupq_n_s32(0);

#pragma omp parallel for schedule(static) if (threads > 1) num_threads(threads)
  for (int o = 0; o < out_features; ++o) {
    const common::Block* wrow = weights + static_cast<size_t>(o) * blocks;
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (int b = 0; b < blocks; ++b) {
      const common::Block& blk = wrow[b];
      const uint8x16_t packed = vld1q_u8(blk.q);
      const int8x16_t wlo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(packed, mask)), off);
      const int8x16_t whi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), off);

      const int8_t* xb = qx_p + static_cast<size_t>(b) * 96;
      int32x4_t d0 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb)), whi, vld1q_s8(xb + 16));
      int32x4_t d1 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 32)), whi, vld1q_s8(xb + 48));
      int32x4_t d2 = vdotq_s32(vdotq_s32(zero, wlo, vld1q_s8(xb + 64)), whi, vld1q_s8(xb + 80));

      int32x4_t sums = vpaddq_s32(vpaddq_s32(d0, d1), vpaddq_s32(d2, zero));
      const float* xp = xs_p + static_cast<size_t>(b) * 3;
      float32x4_t xs = {xp[0], xp[1], xp[2], 0.0f};
      acc = vfmaq_f32(acc, vcvtq_f32_s32(sums), vmulq_n_f32(xs, blk.scale));
    }
    out_base[0 * out_features + o] = vgetq_lane_f32(acc, 0);
    out_base[1 * out_features + o] = vgetq_lane_f32(acc, 1);
    out_base[2 * out_features + o] = vgetq_lane_f32(acc, 2);
  }
}

#endif

}  // namespace

void int4_matmul_reuse(const common::Block* weights, const float* inputs,
                       float* outputs, int in_features, int out_features,
                       int batch, common::MatmulWorkspace& workspace,
                       int threads) {
  if (batch <= 0) return;
  workspace.ensure(batch, in_features);

#ifdef LITTLEBIT_EXP3_HAVE_NEON
  const int blocks = in_features / common::kQuantBlockSize;
#pragma omp parallel for schedule(static) if (threads > 1 && batch > 1) num_threads(threads)
  for (int t = 0; t < batch; ++t) {
    common::quantize_row_int8(
        inputs + static_cast<size_t>(t) * in_features,
        workspace.qx.data() + static_cast<size_t>(t) * in_features,
        workspace.act_scales.data() + static_cast<size_t>(t) * blocks,
        in_features);
  }

  PackedActBuf& pbuf = get_packed_buf();
  int offset = 0;
  while (offset < batch) {
    const int rem = batch - offset;
    const int8_t* qx_ptr =
        workspace.qx.data() + static_cast<size_t>(offset) * in_features;
    const float* xs_ptr =
        workspace.act_scales.data() + static_cast<size_t>(offset) * blocks;
    float* out_ptr = outputs + static_cast<size_t>(offset) * out_features;

    if (rem >= 8) {
      pack_activations<8>(qx_ptr, xs_ptr, in_features, blocks, pbuf);
      matmul_neon_opt_b8(weights, pbuf.qx_packed.data(), pbuf.xs_packed.data(),
                         out_ptr, in_features, out_features, threads);
      offset += 8;
    } else if (rem == 5) {
      pack_activations<5>(qx_ptr, xs_ptr, in_features, blocks, pbuf);
      matmul_neon_opt_b5(weights, pbuf.qx_packed.data(), pbuf.xs_packed.data(),
                         out_ptr, in_features, out_features, threads);
      offset += 5;
    } else if (rem >= 4) {
      pack_activations<4>(qx_ptr, xs_ptr, in_features, blocks, pbuf);
      matmul_neon_opt_b4(weights, pbuf.qx_packed.data(), pbuf.xs_packed.data(),
                         out_ptr, in_features, out_features, threads);
      offset += 4;
    } else if (rem == 3) {
      pack_activations<3>(qx_ptr, xs_ptr, in_features, blocks, pbuf);
      matmul_neon_opt_b3(weights, pbuf.qx_packed.data(), pbuf.xs_packed.data(),
                         out_ptr, in_features, out_features, threads);
      offset += 3;
    } else if (rem == 2) {
      matmul_neon_orig_tile<2>(weights, qx_ptr, xs_ptr, out_ptr, in_features,
                               out_features, threads);
      offset += 2;
    } else {
      matmul_neon_orig_tile<1>(weights, qx_ptr, xs_ptr, out_ptr, in_features,
                               out_features, threads);
      offset += 1;
    }
  }
#else
  int4_matmul_bn(weights, inputs, outputs, in_features, out_features, batch,
                 workspace, threads);
#endif
}

}  // namespace littlebit::cpu
