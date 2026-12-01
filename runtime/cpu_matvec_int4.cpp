#include <arm_neon.h>
#include <omp.h>
#include <cmath>
#include <cstdint>
#include <algorithm>
#include <vector>

constexpr int BLOCK = 32;

struct Block {
    float scale;
    uint8_t q[16];
};

static_assert(sizeof(Block) == 20);

extern "C" void int4_matvec(
    const Block* weights,
    const float* input,
    float* output,
    int in_features,
    int out_features,
    int threads
) {
    const int blocks = in_features / BLOCK;

    std::vector<int8_t> x(in_features);
    std::vector<float> scales(blocks);

    for (int b = 0; b < blocks; ++b) {
        float maximum = 0.0f;

        for (int j = 0; j < BLOCK; ++j)
            maximum = std::max(
                maximum,
                std::abs(input[b * BLOCK + j])
            );

        float scale = std::max(
            maximum / 127.0f, 1e-12f
        );

        scales[b] = scale;

        for (int j = 0; j < BLOCK; ++j) {
            int q = int(std::nearbyint(
                input[b * BLOCK + j] / scale
            ));

            x[b * BLOCK + j] =
                int8_t(std::clamp(q, -127, 127));
        }
    }

    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t offset = vdupq_n_s8(8);

    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int row = 0; row < out_features; ++row) {
        float sum = 0.0f;

        const Block* w =
            weights + size_t(row) * blocks;

        for (int b = 0; b < blocks; ++b) {
            uint8x16_t packed = vld1q_u8(w[b].q);

            int8x16_t lo = vsubq_s8(
                vreinterpretq_s8_u8(
                    vandq_u8(packed, mask)),
                offset);

            int8x16_t hi = vsubq_s8(
                vreinterpretq_s8_u8(
                    vshrq_n_u8(packed, 4)),
                offset);

            const int8_t* a = x.data() + b * BLOCK;

            int32x4_t acc = vdupq_n_s32(0);

            acc = vdotq_s32(acc, lo, vld1q_s8(a));
            acc = vdotq_s32(acc, hi, vld1q_s8(a + 16));

            sum += float(vaddvq_s32(acc))
                   * w[b].scale * scales[b];
        }

        output[row] = sum;
    }
}
