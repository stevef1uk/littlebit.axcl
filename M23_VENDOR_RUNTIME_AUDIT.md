# M23 vendor AX-LLM runtime compatibility audit

Date: 2026-12-02

Scope: read-only comparison of `/home/stevef/dev/ax-llm` (`AXERA-TECH/ax-llm`,
branch `axllm`, revision `c4cb2e2`) with the accepted Python persistent-KV
runtime in this repository. No vendor build, installation, service change,
model compilation or inference was performed for this audit.

## Decision

Retain `runtime/qwen14b_hybrid_persistent_kv.py` as the production/research
baseline. The vendor source is useful reference code and could load a future
**complete transformer-layer replacement**, but it does not provide an
MLP-level substitution hook and cannot consume the existing LittleBit factor
graphs in the same layer loop.

The shortest physical hybrid remains:

1. keep NPU conventional layers `0..41`;
2. keep CPU conventional attention and K/V handling for layers `42..47`;
3. replace the MLP calculation in one CPU tail layer, preferably a less
   sensitive candidate such as layer `46` or `47`, with the existing physical
   LittleBit factor/down implementation;
4. compare against the accepted persistent-KV baseline.

## Compatibility matrix

| Area | Vendor AX-LLM evidence | Compatibility with current runtime | Decision |
|---|---|---|---|
| Per-layer file selection | `LLM_init.cpp:553-571` expands `template_filename_axmodel` separately for every layer index and stores `LLMLayer::filename`. | Supports distinct files if each file has the same complete-layer interface and follows one `%d` naming template. | **Compatible for complete-layer substitution.** |
| Layer abstraction | `LLMLayer.hpp:20-31` contains one runner, filename and optional model buffer per transformer layer. | Same high-level `self.npu[layer]` concept as the Python runtime. | **Reusable concept, not a drop-in Python component.** |
| Shape groups | `LLM_init.cpp:5-20, 67-180` detects prefill/decode groups per model from `indices`, `mask` and cache capacities. | Current Python runtime explicitly selects group `1` for prefill and `0` for decode through `shape_group`. | **Likely graph-compatible; not vendor-verified against files here.** |
| Layer inputs/outputs | `LLM_decode.cpp:70-145, 500-620, 850-940` routes `input`, `indices`, `mask`, `K_cache`, `V_cache`, `output`, `K_cache_out` and `V_cache_out`. | Names and cache roles match current Python calls in `runtime/qwen14b_hybrid_persistent_kv.py:137-163`. | **Conventional graphs appear compatible.** |
| Persistent K/V | Vendor stores K/V in per-layer device input buffers and uses device-to-device updates or direct slot binding (`LLM_decode.cpp:887-1053`; `LLMImpl.hpp:450-500`). | Current Python runtime also retains K/V device buffers and updates one slot with device-to-device copies (`runtime/qwen14b_hybrid_persistent_kv.py:143-163`). | **Semantically compatible, but ABI/performance equivalence is unverified.** |
| LittleBit factor graphs | Existing LittleBit graphs are factor projections with packed-weight inputs and FP32 factor outputs (`runtime/compact_mlp_physical.py:196-330`). | They do not expose a complete transformer layer's `indices`, `mask`, K/V inputs or K/V outputs. | **Not compatible with vendor layer loop.** |
| MLP-only replacement | Vendor loop calls one opaque `lyr.layer.inference(group)` per complete layer. | No source hook separates attention from MLP. | **Not available without source/model architecture changes.** |
| Whole-layer replacement | One `LLMLayer` can point at a different file for each index. | A newly compiled LittleBit-complete layer with the same IO/cache contract could fit this boundary. | **Feasible in principle; no such graph exists yet.** |
| Dynamic loading | `LLM_init.cpp:573-611`; `LLMImpl.hpp:383-435` keeps IO, unloads handles, then loads an LRU pool on demand. | Current baseline keeps all 42 NPU handles resident and uses persistent-KV/IO optimizations. | **Potential memory experiment, not a hybrid shortcut.** |
| Memory guard | `MemGuard.hpp:31-175`; `LLMImpl.hpp:2022-2110` queries CMM, checks a floor, measures layer increments and aborts unsafe loads. | Stronger operational safeguards than the Python runtime's simple `axcl-smi` check. | **Useful code to borrow conceptually.** |

## Findings by requested source

### `src/runner/LLMLayer.hpp`

`LLMLayer` is a complete transformer-layer runner. It owns the AXCL runner
handle and the selected filename; it does not describe or expose internal
attention/MLP subgraphs. The AXCL path provides device memory operations and
device selection through `LLM_WADDR`, `LLM_RADDR` and `LLM_DEVID`.

This makes whole-layer file substitution possible, but it does not make a
LittleBit factor graph a valid layer. The factor graph would need to be
compiled as a complete transformer layer with the same groups, hidden-state
output and K/V contract.

### `src/runner/LLM_init.cpp`

The runtime expands one `%d` template for every layer:

```text
template_filename_axmodel = ".../qwen2_p128_l%d_together.axmodel"
```

It initializes each file independently and then detects group IDs and
capacities from the loaded model. This verifies that distinct conventional
`.axmodel` files can be used at individual indices without source changes,
provided they fit the same expected model contract.

The code does not validate that an arbitrary replacement has equivalent
semantics. It only discovers groups and then later accesses expected tensor
names. A factor projection therefore fails the contract rather than becoming
an MLP replacement.

### `src/runner/LLM_decode.cpp`

The vendor prefill and decode loops are complete-layer pipelines. For every
layer they:

1. select a per-layer group;
2. write hidden input, indices and mask;
3. ensure the layer handle is loaded;
4. execute the complete graph;
5. preserve or copy K/V outputs into the next decode state;
6. route `output` to the next layer or post graph.

The AXCL path uses device-to-device copies and can bind K/V output directly
into the current cache slot. This is conceptually close to the accepted
Python `PersistentKVSession`, but the vendor loop assumes the graph itself
performs attention, MLP, residuals and K/V production.

### `src/runner/LLMImpl.hpp`

Dynamic loading is an LRU handle pool. At initialization, every layer's IO is
created, including K/V buffers; the model handle is then unloaded. During
prefill/decode, `ensure_layer_loaded()` loads the required handle and evicts
the least recently used handle when the pool is full.

Important interaction: `decode_io_share_allowed()` returns false when dynamic
loading is enabled. Thus dynamic mode gives up the vendor's input/output
sharing optimizations, including hidden-state buffer chaining and shared
indices/mask uploads. It is therefore a memory-saving mode, not a direct
optimization of the accepted persistent-KV baseline.

### `src/runner/MemGuard.hpp`

The vendor has two useful safeguards:

- file-size preflight against remaining CMM/DDR;
- measured per-layer CMM extrapolation after several layers, with a hard
  floor and teardown-balance sentry.

The measured guard requires four samples before trusting its extrapolation
(`kGuardMinSamples = 4`) and stops rechecking after a 512 MiB safety margin.
This is reusable operational logic, but it does not solve model compatibility.

### `docs/configuration.md`

The documentation verifies the intended controls:

- `template_filename_axmodel` selects per-index layer files;
- `axmodel_num` controls layer count;
- `dynamic_load_enable` and `dynamic_load_pool_size` trade CMM for speed;
- `mem_guard_enable`, `mem_guard_floor_mb` and
  `mem_guard_on_unsafe` control memory protection.

The documentation does not claim that arbitrary graph types can be mixed.
The source implementation confirms the stronger requirement: each configured
layer is still executed as a complete transformer layer.

## Current artifact and memory implications

Measured accepted baseline on the Pi:

- warm decode: **1.81–1.83 tokens/s**;
- runtime CMM: **6658 / 7040 MiB**;
- post-cleanup CMM: **18 MiB**;
- reset reproducibility and coding smoke output: passed;
- no active NPU process after cleanup.

The vendor dynamic loader could reduce CMM occupied by resident layer handles,
but it still allocates IO/K/V resources for every layer during initialization.
The source contains no measurement for these Qwen2.5-Coder-14B graphs, so a
new peak CMM value cannot be claimed from code inspection. It would also load
or reload handles during the layer loop and disable decode IO sharing. The
expected cost is a substantial per-token throughput reduction, especially
with a pool of two, but the exact cost is unmeasured.

Dynamic loading is therefore not a justified replacement for the accepted
6658 MiB persistent baseline before a separately authorized comparison.

## Exact blockers

1. Existing LittleBit graphs are projection graphs, not complete transformer
   layer graphs.
2. Vendor source has no attention/MLP split or callback for MLP replacement.
3. Existing compact physical execution keeps factor intermediates on the
   host and runs compact down on ARM; the vendor layer loop expects one
   device graph to return the next hidden state.
4. A vendor-style complete-layer replacement would require a new compiled
   graph with matching prefill/decode groups, BF16 hidden input/output,
   `indices`, `mask`, K/V cache inputs and K/V outputs.
5. Exact vendor-runner compatibility with the current `.axmodel` files was
   not physically tested in this audit.
6. Compact manifests and factor artifacts are not staged on the Pi; only
   the conventional runtime artifacts are currently deployed there.

## Recommended next physical experiment

Do not migrate the accepted runtime and do not enable vendor dynamic loading.
Use the existing Python persistent-KV runtime as the control and stage one
already validated compact manifest plus its existing factor graphs for a
single CPU-resident tail layer.

Recommended test:

- select layer `46` or `47`;
- retain conventional NPU layers `0..41`;
- retain conventional CPU attention/K/V logic;
- replace only that CPU layer's MLP with
  `CompactMLPPhysical`;
- run the accepted short coding prompt for a few decode tokens;
- compare logits/token IDs, CMM peak, host RAM, latency and cleanup CMM;
- abort if CMM approaches the measured 7040 MiB limit or if numerical outputs
  become nonfinite.

This tests mixed execution at the shortest available boundary. A vendor
runtime comparison is only worthwhile later as an isolated conventional
baseline experiment, using the same model files and a very small token cap;
it is not currently a simpler route to LittleBit integration.

## Verified versus documented

**Verified by source inspection:**

- per-index filename expansion;
- complete-layer prefill/decode routing;
- expected K/V tensor names and device-cache update mechanisms;
- dynamic LRU handle loading and its IO-sharing restriction;
- CMM preflight, measured guard and teardown sentry.

**Documented but not verified on this deployment:**

- performance or CMM savings from vendor dynamic loading;
- binary compatibility of the vendor executable with the current Python
  environment's AXCL/AXEngine artifacts;
- numerical equivalence of vendor execution against the accepted Python
  persistent-KV runtime;
- feasibility of a complete LittleBit transformer `.axmodel`.

