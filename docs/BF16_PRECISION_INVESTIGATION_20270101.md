# BF16 Precision Investigation: Initial Report

Date: 2027-01-01

## Scope

This report is the Phase 1 precision investigation for the
`qwen3-persistent-expert-runtime` branch. It does not implement or enable a
BF16 execution path. The existing FP32 implementation and persistent worker
lifecycle remain the correctness baseline.

The recorded independent reference was Hugging Face Transformers 4.55.0 and
PyTorch 2.8.0 CPU, using the pinned Qwen3 30B-A3B BF16 checkpoint.
The checkpoint is expected to contain BF16 weights and the reference is
evaluated by loading those weights directly.

## Baseline and evidence

The repository's BF16 characterization is in:

- `research/moe_four_worker/qwen3_bf16_investigation.py`
- `research/moe_four_worker/qwen3_multilayer_validation.py`
- `research/moe_four_worker/qwen3_layer_validation.py`
- `research/moe_four_worker/README.md`

The existing `trusted_run()` path constructs
`Qwen3MoeDecoderLayer` in eager attention mode, loads the checkpoint tensors
as the requested dtype, and captures model intermediates with hooks. Its
BF16/FP32 behavior is compared over three consecutive layers with a
three-token causal prefix.

No BF16 implementation should infer correctness from a BF16 final-layer
comparison alone. Individual projections and expert intermediates must be
captured independently.

## Precision contract

| Operation | Confirmed behavior | Confidence | BF16 implementation requirement |
| --- | --- | --- | --- |
| Linear projection inputs/weights/outputs | The checkpoint stores BF16 weights. Transformers can create BF16 modules and BF16 projections consume BF16 activations when loaded in BF16 mode. | Confirmed for the investigated reference path | Store weights and activations explicitly as BF16; do not silently upcast the complete tensor graph to FP32. |
| Matrix accumulator | PyTorch CPU BF16 matrix multiplication returned 512 for a 512x512 matmul of BF16 ones. Rounding each add after every BF16 addition returned 256 in the same probe. This probes an accumulator outcome, not a general backend accumulator contract. | Partial | Preserve native/provided BF16 kernels if available; do not document or assume FP32 accumulation unless measured and identified. |
| RMSNorm | The recorded investigation states that RMSNorm variance is accumulated in FP32 and the normalized result is cast back to the input dtype. | Confirmed for the inspected Transformers 4.55.0 implementation | Accumulate variance in FP32, return the normalized tensor in the input dtype, and measure BF16 rounding at the cast. |
| Attention softmax | The recorded investigation states that attention softmax is computed in FP32 and cast back to the input dtype. | Confirmed for the inspected eager CPU reference | Compute the attention probabilities in FP32, apply masking, and cast the probabilities to the attention-context dtype only as Transformers does. |
| Router softmax | Repository code explicitly computes `torch.softmax(logits.float(), dim=-1)`, and both BF16 and FP32 investigation paths use this probability space for top-k selection. | Confirmed | Route logits remain BF16 if projected by BF16, but softmax/top-k weights must match the reference's FP32 probability calculation. |
| RoPE | The Transformers reference builds and applies RoPE through `Qwen3MoeRotaryEmbedding` and `apply_rotary_pos_emb`. The precise CPU intermediate dtype is not recorded by the existing BF16 probe. | Partial | Characterize cosine/sine, projection, and rotary multiplication dtypes before implementation. |
| Gate projection | Transformers executes the gate linear in the module dtype. | Confirmed by BF16 model construction | BF16 input/weight/output behavior must be explicit. |
| SiLU activation | Transformers applies the gate activation through its configured `hidden_act` and Qwen3 model implementation. The activation rounding behavior was not separately captured. | Partial | Capture BF16 versus FP32 activation outputs and identify whether SiLU is executed in BF16 or FP32. |
| Up projection | Transformers executes the up linear in the module dtype. | Confirmed by BF16 model construction | BF16 input/weight/output behavior must be explicit. |
| Expert intermediate | The product of SiLU(gate) and up was not independently captured in the existing BF16 script. | Not established | Add a hook or explicit reference capture for gate, up, activation and elementwise product, in both BF16 and FP32. |
| Down projection | Transformers executes the down linear in the module dtype. | Confirmed by BF16 model construction | BF16 input/weight/output behavior must be explicit. |
| Residual addition | Existing probes capture `attention_residual` and final layer output but do not separately characterize BF16 residual rounding. | Partial | Compare the residual in BF16 and FP32 modes and preserve dtype-dependent rounding. |
| KV-cache keys and values | HF `DynamicCache` was used for independent cached/full comparison. Storage dtype behavior was not instrumented by existing probes. | Not established | Add dtype and value captures for cache update and cache read in prefill and decode. |

## Recorded numerical observations

The recorded causal three-layer BF16 versus FP32 comparison found:

- Layer 0 BF16-versus-FP32 output difference: 0.00684 maximum absolute.
- Layer 1: 0.0228.
- Layer 2: 10.662.
- Attention-output differences: 0.00255, 0.000989 and 0.00345.
- One token in layer 2 selected a different eighth expert.
- With an identical BF16-representable layer input, BF16 and FP32 paths still
  selected different experts and differed by up to 7.81.
- BF16 dynamic-cache versus full-execution difference reached 0.00391.

These are precision-mode differences in the independent Transformers
reference, not correctness errors in an experimental BF16 implementation.
They demonstrate that BF16 cannot be represented safely as “convert final
FP32 layer output back to BF16.”

The existing BF16 script also compares stage tensors by converting BF16
tensors to FP32 and the FP32 reference to BF16 for stage comparison. This is
valuable as a characterization, but it is not a tolerance oracle for a BF16
runtime.

## Divergence investigation

The repository measurements identify layer 2 and one expert selection as
the first already-observed routing instability. They do not yet identify the
first tensor that causes it.

Required first-divergence search:

1. Capture BF16 and FP32 stage tensors for every layer.
2. Convert BF16 and FP32 observations to FP32 only for measurement.
3. Compare in this order:
   - input embedding
   - RMSNorm output
   - Q/K/V projections
   - Q/K normalization
   - RoPE Q/K
   - attention logits
   - attention probabilities
   - attention context
   - attention output projection
   - attention residual
   - post-attention RMSNorm
   - router logits
   - router probability and top-k indices
   - gate, up, SiLU and elementwise product
   - down projection
   - expert aggregation
   - post-expert residual
   - KV key and value cache updates
4. Define a first-divergence tensor as the earliest operation with a new
   routing or cache decision, or with an error that exceeds the BF16 versus
   FP32 reference's observed downstream amplification.

## Phase 2 reference additions

The existing script is a good initial characterization but is incomplete for
the requested contract. Before implementation, add non-BF16-path reference
tests that capture:

- individual PyTorch linear projections;
- RMSNorm variance, norm and cast;
- eager attention logits, probabilities and context;
- router logits, probabilities and ranked indices;
- selected-expert gate/up/down tensors;
- gate activation and elementwise product;
- residual and post-residual values;
- DynamicCache key/value storage and decode reads;
- masked two-item batches;
- repeated decode and prefill chunking.

Tests must compare BF16 and FP32 references loaded from identical inputs and
report max absolute, max relative and RMS error. Expert-selection agreement
must be checked independently of final output error.

## Tolerance policy

No general tolerance is justified from the first recorded run.

The previous FP32 validation uses `rtol=1e-4, atol=1e-5`, but that tolerance
is specific to an existing FP32 compatibility contract and is not evidence
for BF16. BF16 tolerances must be derived only after operation-level
measurement against the reference and must account for:

- BF16 quantization of weights and activations;
- FP32 variance and softmax;
- native CPU matmul accumulator behavior;
- cache layout and chunking;
- routing threshold sensitivity;
- downstream amplification.

Until such measurements exist:

- do not introduce a BF16 tolerance constant;
- do not relax routing comparison;
- do not use final output agreement as evidence of BF16 arithmetic;
- do not claim BF16 correctness.

## Phase 2 measured results

The Phase 2 instrumented reference run used Transformers 4.55.0 and
PyTorch 2.8.0 CPU with the pinned BF16 checkpoint. The new script is
`research/moe_four_worker/qwen3_bf16_phase2.py`, and machine-readable output
is `bf16_phase2_reference_20270101.json`.

### First routing disagreement

The exact observed disagreement is in layer 2, token 0:

- BF16 top-k eighth expert: 16
- FP32 top-k eighth expert: 42
- BF16 candidate logit for expert 16: -5.75
- FP32 candidate logit for expert 16: -5.7754545
- BF16 candidate logit for expert 42: -5.75
- FP32 candidate logit for expert 42: -5.7747679

Both the BF16 and FP32 references had selected the same experts for the
layer-0 and layer-1 routing decisions. In a same-BF16-input comparison,
layers 0 and 1 still had no routing disagreement. Layer 2 did, so this is not
merely an accumulated BF16/FP32 difference from earlier layers.

The first discrete decision change is therefore the layer-2 top-k router
selection. The BF16 and FP32 router logits differ by at most 0.0625 in the
captured layer-2 tensor. The FP32 and BF16 softmax implementations both use
FP32 probabilities, and then cast router weights back to the input dtype.
The candidate margin is not a router-softmax instability: it is driven by
the BF16-versus-FP32 linear router result under the same post-attention
activation.

The current layer-2 post-attention RMSNorm output comparison has maximum
absolute error 0.5 and RMS 0.007403. This is upstream of the router logits
and must be considered the earliest measured precision-relevant divergence
for this routing decision. Attention logits have 96 non-finite masked entries
in both modes because the BF16 attention mask overflows to negative infinity;
attention probabilities remain finite and the BF16/FP32 difference is
0.01171875 maximum absolute with RMS 0.002352855.

### Output and stage measurements

The BF16-versus-FP32 three-token output differences are:

- Layer 0: max absolute 0.0078125, RMS 0.000246257
- Layer 1: max absolute 0.0234375, RMS 0.000607701
- Layer 2: max absolute 8.0, RMS 0.102288

The amplified layer-2 output difference is downstream of the expert-set
disagreement. It is not evidence that layer 2 should use FP32 expert
aggregation; it establishes that expert selection and expert arithmetic must
match the chosen reference contract independently.

### Cache precision

DynamicCache key/value tensors are BF16 throughout BF16 execution and FP32
throughout FP32 execution. Their shape is `(1, kv_heads, sequence, head_dim)`
after the inspected layer update.

The masked cached-versus-full comparison was exact in BF16 at all three
layers (maximum absolute 0). In FP32 it was within
4.768371582e-7 / 2.384185791e-7 / 3.0517578125e-5 across layers 0/1/2.
These are cache execution comparisons, not BF16/FP32 KV-cache equivalence
claims.

### Matrix multiplication

BF16 `matmul` and `nn.Linear` both return BF16 outputs for all measured
2048/768/4096-dimensional probes. The CPU BF16 result can equal a sum of
more than 256 elements despite a BF16 per-add probe returning 256 for 512
ones. For the 512x512 probe, BF16 linear and matmul both returned 512, while
rounding each addition to BF16 returned 256. Matrix shapes were therefore
measured separately and the old 512x512 result is not generalized to all
accumulator behavior.

## Confirmed precision contract

1. **RMSNorm**: variance is accumulated in FP32; the normalized tensor is cast
   back to the input dtype.
2. **RoPE**: cosine/sine construction and rotary intermediate work are FP32;
   cosine/sine are cast to the input dtype before `apply_rotary_pos_emb`.
3. **Attention softmax**: logits are softmaxed in FP32 and cast back to the
   query dtype.
4. **Router softmax**: logits are softmaxed explicitly in FP32, top-k is
   applied, normalized weights are cast back to hidden-state dtype.
5. **Linear operations**: BF16 input/weight modules produced BF16 outputs in
   the measured CPU cases.
6. **KV cache**: stored keys and values inherit the projection dtype.
7. **Residuals**: residual addition follows the module tensor dtype.
8. **Matrix accumulator**: backend-dependent; no general CPU accumulator
   contract is established beyond measured probe behavior.
9. **Expert SiLU/elementwise/down arithmetic**: operation-level captures exist
   in the instrumentation, but no general BF16 tolerance is justified and
   implementation behavior remains to be separately authorized.

## Recommended BF16 implementation design

Implement BF16 as an explicit alternate path behind a separate mode:

- preserve the FP32 persistent runtime unchanged;
- keep BF16 weights and activations as BF16 through linear projections;
- perform RMSNorm variance, router softmax and attention softmax in FP32;
- produce RoPE in FP32 and cast cosine/sine to BF16 only at rotary use;
- store BF16 KV cache keys and values in BF16 mode;
- preserve expert grouping and route weights;
- keep checkpoint fingerprinting and worker isolation independent of dtype;
- instrument gate, up, SiLU, product and down tensors before validating
  correctness;
- do not introduce a tolerance until operation-level BF16 measurements are
  reviewed.

No BF16 implementation is authorized by this report.

## Implementation boundary

A future BF16 path should be separate and explicit:

- no changes to the existing FP32 mathematical path;
- no implicit dtype conversion that makes BF16 behavior look like FP32;
- separate BF16 worker protocol and cache contents from FP32 workers;
- BF16 weight storage and activation types identifiable in code and tests;
- persistent worker lifecycle and fingerprinting preserved;
- cache isolation and KV dtype policy preserved;
- deterministic expert-grouped aggregation retained.

The existing persistent runtime is not a BF16 implementation. It currently
converts BF16 checkpoint matrices to FP32 worker matrices and executes the
FP32 experimental path.

## Next step

Run the independent BF16 reference with the existing reference environment
once that environment is available. The first deliverable for implementation
authorization should be the operation-level test data and the first exact
divergence operation, not a new final-output tolerance.
