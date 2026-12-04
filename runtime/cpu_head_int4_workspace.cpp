#include <arm_neon.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

constexpr int HIDDEN = 5120;
constexpr int VOCAB = 152064;
constexpr int BLOCK = 32;
constexpr int BLOCKS = HIDDEN / BLOCK;

struct Block {
    float scale;
    uint8_t q[16];
};

static_assert(sizeof(Block) == 20);

extern "C" void int4_head_workspace(
    const Block* weights,
    const float* norm,
    const float* hidden,
    float* output,
    float* normalized,
    int8_t* quantized_input,
    float* input_scales,
    int threads
) {
    float ss = 0.0f;
    for (int i = 0; i < HIDDEN; ++i)
        ss += hidden[i] * hidden[i];
    const float rms = 1.0f / std::sqrt(ss / HIDDEN + 1e-6f);

    for (int i = 0; i < HIDDEN; ++i)
        normalized[i] = hidden[i] * rms * norm[i];

    for (int b = 0; b < BLOCKS; ++b) {
        float maximum = 0.0f;
        for (int j = 0; j < BLOCK; ++j)
            maximum = std::max(
                maximum, std::abs(normalized[b * BLOCK + j])
            );
        const float scale = std::max(maximum / 127.0f, 1e-12f);
        input_scales[b] = scale;
        for (int j = 0; j < BLOCK; ++j) {
            const int q = int(std::nearbyint(
                normalized[b * BLOCK + j] / scale
            ));
            quantized_input[b * BLOCK + j] =
                int8_t(std::clamp(q, -127, 127));
        }
    }

    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t offset = vdupq_n_s8(8);

    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int row = 0; row < VOCAB; ++row) {
        float sum = 0.0f;
        const Block* w = weights + size_t(row) * BLOCKS;
        for (int b = 0; b < BLOCKS; ++b) {
            const uint8x16_t packed = vld1q_u8(w[b].q);
            const int8x16_t lo = vsubq_s8(
                vreinterpretq_s8_u8(vandq_u8(packed, mask)), offset
            );
            const int8x16_t hi = vsubq_s8(
                vreinterpretq_s8_u8(vshrq_n_u8(packed, 4)), offset
            );
            const int8_t* a = quantized_input + b * BLOCK;
            int32x4_t acc = vdupq_n_s32(0);
            acc = vdotq_s32(acc, lo, vld1q_s8(a));
            acc = vdotq_s32(acc, hi, vld1q_s8(a + 16));
            sum += float(vaddvq_s32(acc))
                * w[b].scale * input_scales[b];
        }
        output[row] = sum;
    }
}
