# MoE routing and dispatch planning

`plan_moe_routes` converts row-major router logits into top-k expert
assignments with normalized selected-expert weights. Ties use lower expert
IDs first. Callers provide the owner rank for every expert; the result
groups routes by expert and supplies rank-grouped indices for dispatch.
The plan contains token IDs, expert IDs and weights, not activation payloads.

The implementation does not load a model, select a placement, communicate
between nodes, run expert kernels or integrate MoE inference. It supports
the target's 128-expert, top-8 geometry, but its floating-point results
have not yet been compared with Qwen3. The selected-logit softmax is
mathematically equivalent to normalizing selected full-softmax values, but
rounding and tie behavior require reference validation.

Synthetic correctness tests are not performance measurements. Before
calling this high-performance, benchmark routing, allocation and dispatch
cost on the target Pis with representative batches and validate numerical
and end-to-end parity.
