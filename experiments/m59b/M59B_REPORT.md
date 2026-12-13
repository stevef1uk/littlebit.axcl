# M59B Host K/V Ownership and Lifetime Audit

## Conclusion

The measured host K/V arrays are required by the conventional `HybridLLM`
path, but are redundant in the persistent-device-KV path. The persistent path
allocates them through the base constructor and clears them through
`super().reset()`, but does not upload or read their contents:
`PersistentKVSession.decode()` explicitly skips `K_cache` and `V_cache` host
values and updates the device buffers by device-to-device copies.

The proposed change is justified **only for `PersistentHybrid`**. The
conventional runtime must retain its host K/V arrays unless its cache transport
is redesigned separately.

## Allocation and ownership

| Allocation | Owner/source | Shape | Dtype | Bytes | Lifetime |
|---|---|---|---|---:|---|
| Host K | `HybridLLM.__init__`, `runtime/qwen14b_hybrid_cpu.py:158` | `(42, 1, 1023, 1024)` | BF16 | 87,994,368 | Construction through cleanup |
| Host V | `HybridLLM.__init__`, `runtime/qwen14b_hybrid_cpu.py:159` | `(42, 1, 1023, 1024)` | BF16 | 87,994,368 | Construction through cleanup |
| Host K+V | Same | — | — | **175,988,736 / 167.836 MiB** | — |
| CPU-tail K/V | `CPUTransformerINT4.__init__`, `runtime/cpu_transformer_int4.py:73-76` | six × `(8, 1023, 128)` | FP32 | **50,282,496 / 47.953 MiB** | Construction through cleanup |

The CPU-tail caches are separate allocations and are used by
`CPUTransformerINT4.step()` at `runtime/cpu_transformer_int4.py:160-166`.
They are not part of the 167.836 MiB host K/V allocation.

## Conventional path dependency

The conventional runtime uses the host arrays as follows:

1. `HybridLLM.run_npu()` selects `self.k[layer]` and `self.v[layer]` for
   decode group 0 (`runtime/qwen14b_hybrid_cpu.py:187-193`).
2. They are passed as `K_cache` and `V_cache` inputs
   (`runtime/qwen14b_hybrid_cpu.py:194-201`).
3. NPU-produced cache outputs are copied back into the same host arrays
   (`runtime/qwen14b_hybrid_cpu.py:202-208`).
4. `prefill()` and `decode()` call this path at
   `runtime/qwen14b_hybrid_cpu.py:221-227` and `:237-244`.
5. `reset()` clears both arrays at `runtime/qwen14b_hybrid_cpu.py:177-182`.

Therefore removing these arrays from the conventional path would break cache
transport or require a separate device-resident cache implementation.

## Persistent path dependency

`PersistentHybrid` inherits the allocation at
`runtime/qwen14b_hybrid_cpu.py:158-159`, and its current reset calls
`super().reset()` at `runtime/qwen14b_hybrid_persistent_kv.py:174-175`, so the
arrays are allocated and cleared even though their contents are unnecessary.

The actual persistent K/V path is different:

- Prefill allocates small temporary `(1, 1, HIDDEN)` BF16 K/V inputs at
  `runtime/qwen14b_hybrid_persistent_kv.py:177-194`.
- `PersistentKVSession.prefill()` clears and retains the full K/V buffers in
  device memory, then copies output slots device-to-device at
  `runtime/qwen14b_hybrid_persistent_kv.py:143-149` and `:122-164`.
- Decode passes `self.k[layer]` and `self.v[layer]` syntactically at
  `runtime/qwen14b_hybrid_persistent_kv.py:209-216`, but
  `PersistentKVSession.decode()` ignores those two host values at
  `runtime/qwen14b_hybrid_persistent_kv.py:156-164`.
- Device K/V buffers are addressed directly by `_input_ptr()` and updated by
  device-to-device copies; no host K/V contents are read.

The M59A capture measured device K and V buffers of 87,994,368 bytes each
after `load_npu()`, equal in capacity to the host arrays. This confirms
duplicate host/device capacity in the persistent path, although equal size
does not imply equal contents.

## Lifetime and reset analysis

| Phase | Host K/V in persistent path | Device K/V | CPU-tail K/V |
|---|---|---|---|
| Construction | Allocated and zeroed | Not yet loaded | Allocated |
| NPU load | Still zeroed; not used | Allocated per resident layer | Present |
| Prefill | Still not used | Cleared, filled and retained on device | Written by CPU layers |
| Decode | Passed as ignored placeholders | Read/updated on device | Read/written by CPU layers |
| Reset | Cleared only because base reset is called | Device state is reset by persistent runtime/session behavior | Cleared |
| Cleanup | Released with model object/GC | AXCL sessions unloaded | Released with model object/GC |

The host arrays are not needed for persistent maximum-context decode or reset
semantics. The CPU-tail caches remain required for layers 42-47.

## M59A memory reconciliation

The persistent capture ran as Python PID **8767**. The capture recorded these
values from `/proc/self/status` and `/proc/self/smaps_rollup`:

| Stage | VmRSS | VmHWM | Private clean | Private dirty |
|---|---:|---:|---:|---:|
| Before construction | 325.906 MiB | 325.906 MiB | 78.578 MiB | 238.797 MiB |
| After construction | 553.453 MiB | 553.453 MiB | 80.719 MiB | 464.125 MiB |
| After NPU load | 517.938 MiB | 703.188 MiB | 46.391 MiB | 463.750 MiB |
| After prefill | 2,016.844 MiB | 2,016.844 MiB | 1,486.375 MiB | 523.484 MiB |
| After representative decode | 2,012.344 MiB | 2,016.688 MiB | 1,481.734 MiB | 523.656 MiB |
| Before maximum-context decode | 2,012.344 MiB | 2,016.688 MiB | 1,481.734 MiB | 523.656 MiB |
| After maximum-context decode | 2,013.531 MiB | 2,016.688 MiB | 1,482.000 MiB | 524.578 MiB |
| After reset | 2,013.531 MiB | 2,016.688 MiB | 1,482.000 MiB | 524.578 MiB |
| After cleanup | **2,056.984 MiB** | **2,056.984 MiB** | 1,482.734 MiB | 567.172 MiB |

The earlier M59A summary called approximately 2,016.8 MiB the peak because it
considered only active execution stages. The cleanup sample itself was higher:
`VmRSS` and `VmHWM` were both 2,056.984 MiB. This is the process high-water
value captured after AXCL teardown/garbage collection, not evidence that the
model remained loaded. The reported lower intermediate `VmHWM` values should
be treated as the values sampled by the harness; the final post-cleanup
`VmHWM` is the authoritative captured process high-water value.

The M59A JSON does not record a PID field for the conventional process; that
process had already exited when the artifact was retrieved. Its raw log and
comparison arrays are preserved.

## Proposed minimal change

Use a persistent-runtime-only constructor option so `HybridLLM` does not
allocate host K/V arrays when constructing `PersistentHybrid`. Then:

1. Add an `allocate_host_kv` option to the base constructor, defaulting to
   `True` for conventional behavior.
2. Construct `PersistentHybrid` with it disabled.
3. Override persistent `reset()` to reset CPU-tail caches and position without
   calling the base host-K/V clearing code.
4. Pass `None` placeholders for persistent decode `K_cache`/`V_cache`, or
   otherwise remove those unused host references; `PersistentKVSession.decode`
   already skips both fields.

Simply deleting the arrays after base construction would avoid retained
storage but would not remove their construction-time allocation and would
require reset/decode changes. The constructor option is therefore the smallest
change that addresses both lifetime and peak host allocation.

## Required follow-up validation

Before accepting the change, compare unchanged and modified persistent runs at:

- construction and post-load RSS, VmHWM, private clean/dirty and CMM;
- prefill, representative decode, reset and maximum-context decode;
- exact logits and greedy IDs against the conventional reference;
- repeated reset reproducibility;
- CPU-tail K/V shapes and nbytes;
- maximum-context cache bounds and explicit cleanup CMM.

No implementation or validation run was performed for this audit.
