#pragma once

#include <vector>

#include "common/quantization/quant_block.h"
#include "matmul.h"
#include "ops.h"
#include "transformer.h"

namespace littlebit::cpu {

// Identifies which KV-cache slot and absolute sequence position a token in a
// multi-sequence batch belongs to. Supports pure continuous-batching decode
// (one token per active slot) as well as mixed chunked-prefill + decode batches
// (multiple consecutive positions for one slot alongside decode tokens for
// other slots). Tokens sharing a slot must appear in strictly increasing pos
// order.
struct SeqTokenRef {
  int slot = 0;
  int pos = 0;
};

// Weight-reusing INT4 matmul supporting arbitrary batch >= 1.
// On AArch64 NEON+dotprod, unpacks each INT4 weight block once per tile of up
// to 8 tokens (tiling larger batches in chunks of 8/4/3/2/1 to avoid L1D
// activation cache pressure). On non-NEON hosts, delegates to int4_matmul_bn.
void int4_matmul_reuse(const common::Block* weights, const float* inputs,
                       float* outputs, int in_features, int out_features,
                       int batch, common::MatmulWorkspace& workspace,
                       int threads = 1);

// Execute one transformer layer for a batch of `batch` tokens belonging to
// arbitrary KV-cache slots (`refs[0..batch-1]`).
//
// `slot_caches` is indexed by `refs[t].slot` (size >= max_slot + 1).
// `probs_pool` is resized internally as needed to hold per-thread attention
// scratch buffers (threads * max_pos).
// `hidden` has shape [batch, dims.hidden] and is updated in place.
void transformer_step_multiseq(const LayerDims& dims,
                               const LayerWeights& weights,
                               std::vector<KVCache>& slot_caches,
                               const SeqTokenRef* refs, int batch,
                               float* hidden, const float* inv_freq,
                               common::MatmulWorkspace& workspace,
                               LayerBuffers& buffers,
                               std::vector<float>& probs_pool,
                               int threads = 1, float eps = 1e-6f);

}  // namespace littlebit::cpu
