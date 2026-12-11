#include <cstddef>

#include "matmul.h"

#if defined(__AVX2__) && (defined(__x86_64__) || defined(__i386__)) && \
    !defined(LITTLEBIT_FORCE_SCALAR)
#include <immintrin.h>
#define LITTLEBIT_HAVE_AVX2_KERNEL 1
#endif

#ifdef LITTLEBIT_HAVE_AVX2_KERNEL

namespace littlebit::cpu {

namespace {
inline int32_t hsum_epi32(__m256i v) {
  __m128i lo = _mm256_castsi256_si128(v);
  __m128i hi = _mm256_extracti128_si256(v, 1);
  __m128i s = _mm_add_epi32(lo, hi);
  s = _mm_hadd_epi32(s, s);
  s = _mm_hadd_epi32(s, s);
  return _mm_cvtsi128_si32(s);
}
} // namespace

void int4_matmul_avx2(const Block* weights, const float* inputs, float* outputs,
                      int in_features, int out_features, int batch,
                      MatmulWorkspace& workspace, int threads) {
  const int blocks = in_features / common::kQuantBlockSize;

  for (int t = 0; t < batch; ++t) {
    common::quantize_row_int8(inputs + static_cast<size_t>(t) * in_features,
                              workspace.qx.data() + static_cast<size_t>(t) * in_features,
                              workspace.act_scales.data() + static_cast<size_t>(t) * blocks,
                              in_features);
  }

  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m128i off = _mm_set1_epi8(8);

#pragma omp parallel for schedule(static) if (threads > 1)
  for (int o = 0; o < out_features; ++o) {
    const Block* wrow = weights + static_cast<size_t>(o) * blocks;
    for (int t = 0; t < batch; ++t) {
      const int8_t* xq = workspace.qx.data() + static_cast<size_t>(t) * in_features;
      const float* xscale = workspace.act_scales.data() + static_cast<size_t>(t) * blocks;
      float acc = 0.0f;
      for (int b = 0; b < blocks; ++b) {
        const Block& blk = wrow[b];
        const int8_t* xb = xq + static_cast<size_t>(b) * common::kQuantBlockSize;

        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk.q));
        const __m128i wlo = _mm_sub_epi8(_mm_and_si128(packed, mask), off);
        const __m128i whi = _mm_sub_epi8(
            _mm_and_si128(_mm_srli_epi16(packed, 4), mask), off);

        const __m128i xlo = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb));
        const __m128i xhi = _mm_loadu_si128(reinterpret_cast<const __m128i*>(xb + 16));

        const __m256i plo = _mm256_madd_epi16(_mm256_cvtepi8_epi16(wlo),
                                              _mm256_cvtepi8_epi16(xlo));
        const __m256i phi = _mm256_madd_epi16(_mm256_cvtepi8_epi16(whi),
                                              _mm256_cvtepi8_epi16(xhi));
        const int32_t sum = hsum_epi32(_mm256_add_epi32(plo, phi));

        acc += static_cast<float>(sum) * blk.scale * xscale[b];
      }
      outputs[static_cast<size_t>(t) * out_features + o] = acc;
    }
  }
}

} // namespace littlebit::cpu

#endif
