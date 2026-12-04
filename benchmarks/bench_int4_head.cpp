#include <arm_neon.h>
#include <omp.h>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <vector>
#include <random>

constexpr int HIDDEN = 5120;
constexpr int VOCAB = 152064;
constexpr int BLOCK = 32;
constexpr int BLOCKS = HIDDEN / BLOCK;

struct Block {
    float scale;
    uint8_t q[16];
};

int main() {
    std::vector<Block> weights(
        size_t(VOCAB) * BLOCKS
    );

    std::vector<int8_t> x(HIDDEN);
    std::vector<float> output(VOCAB);

    std::mt19937 rng(42);

    for (auto &b : weights) {
        b.scale = 0.001f;
        for (auto &v : b.q)
            v = uint8_t(rng());
    }

    for (auto &v : x)
        v = int8_t(int(rng() % 255) - 127);

    const uint8x16_t mask = vdupq_n_u8(15);
    const int8x16_t offset = vdupq_n_s8(8);

    printf("Packed weights: %.2f MiB\n",
        weights.size() * sizeof(Block) / 1048576.0);

    for (int threads : {1, 2, 4}) {
        omp_set_num_threads(threads);

        for (int run = 0; run < 6; ++run) {
            auto start =
                std::chrono::steady_clock::now();

            #pragma omp parallel for schedule(static)
            for (int row = 0; row < VOCAB; ++row) {
                float sum = 0.0f;

                const Block *w =
                    weights.data() + size_t(row) * BLOCKS;

                for (int b = 0; b < BLOCKS; ++b) {
                    uint8x16_t packed = vld1q_u8(w[b].q);

                    int8x16_t lo = vsubq_s8(
                        vreinterpretq_s8_u8(
                            vandq_u8(packed, mask)),
                        offset);

                    int8x16_t hi = vsubq_s8(
                        vreinterpretq_s8_u8(
                            vshrq_n_u8(packed, 4)),
                        offset);

                    const int8_t *a = x.data() + b * BLOCK;

                    int32x4_t acc = vdupq_n_s32(0);

                    acc = vdotq_s32(
                        acc, lo, vld1q_s8(a));

                    acc = vdotq_s32(
                        acc, hi, vld1q_s8(a + 16));

                    sum += float(vaddvq_s32(acc))
                           * w[b].scale;
                }

                output[row] = sum;
            }

            double ms =
                std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now()
                    - start).count();

            printf("Threads=%d Run=%d Time=%.3f ms "
                   "Bandwidth=%.2f GB/s Check=%.6f\n",
                   threads, run, ms,
                   weights.size() * sizeof(Block)
                       / (ms * 1e6),
                   output[12345]);

            fflush(stdout);
        }
    }
}
