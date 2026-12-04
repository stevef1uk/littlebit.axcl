#include <arm_neon.h>
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <cmath>

namespace {

constexpr int WORD_BITS = 32;

inline void unpack_word(uint32_t word, int8_t* output) {
    for (int bit = 0; bit < WORD_BITS; ++bit) {
        output[bit] = (word & (uint32_t(1) << bit)) ? -1 : 1;
    }
}

}  // namespace

// Packed factors use the project convention: bit 0 means +1 and bit 1 -1.
// Only one 32-value working tile is unpacked at a time; no dense factor is
// materialized.
extern "C" void binary_matvec_int8(
    const uint32_t* packed_weights,
    const int8_t* input,
    const float* input_scales,
    float* output,
    int in_features,
    int out_features,
    float output_scale,
    int threads
) {
    if (in_features <= 0 || out_features <= 0 ||
        in_features % WORD_BITS != 0 || threads <= 0) {
        return;
    }
    const int words = in_features / WORD_BITS;

#pragma omp parallel for schedule(static) num_threads(threads)
    for (int row = 0; row < out_features; ++row) {
        float sum = 0.0f;
        const uint32_t* weights = packed_weights + row * words;
        int8_t signs[WORD_BITS];
        for (int word = 0; word < words; ++word) {
            unpack_word(weights[word], signs);
            const int8_t* values = input + word * WORD_BITS;
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, vld1q_s8(signs), vld1q_s8(values));
            acc = vdotq_s32(
                acc, vld1q_s8(signs + 16), vld1q_s8(values + 16)
            );
            sum += static_cast<float>(vaddvq_s32(acc)) * input_scales[word];
        }
        output[row] = sum * output_scale;
    }
}
