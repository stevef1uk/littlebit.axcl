# LittleBit.AXCL handover — 2026-12-01

## Goal and environment
Immediate goal: paging-free Qwen2.5-Coder-14B inference >=1 generated token/s on Pi5 + AX8850. Stretch 2 tok/s. Proposed 42 resident NPU S4 layers + 6 CPU INT4 layers + CPU INT4 head. This is conventional INT4 hybrid execution, not the experimental LittleBit binary MLP.
OMEN Debian 13.4, RTX4070 SUPER 12GB, RAM32GB, Docker container littlebit-pulsar2-gpu (pulsar2:4.2), /workspace bind-mounted to ~/dev/littlebit.axcl. Torch2.6.0+cu126, transformers4.49.0. Evaluation venv /workspace/evaluation/.venv. Ollama was stopped; restoration not confirmed. Pi5 8GB Debian13.3 ARM64 kernel6.12.47+rpt-rpi-2712, Cortex-A76 dotprod, AXCL3.6.4 driver/firmware, axclhost3.6.5, 7040MiB CMM, idle18MiB. Shared PCIe Gen2 x1 switch with NVMe. Python ~/dev/lcm-lora-sdv1-5/.venv/bin/python (3.13.5, axengine0.1.3, numpy2.4.3, ml-dtypes0.5.4, transformers5.3.0). No upgrades. Set PYTHONPATH to project, OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1. Native kernels use explicit two OpenMP threads; verify actual threading.
Pi had unexpected reboots during transfer, suspected power delivery via PiSugar, not proven. User intended direct Pi power; verify actual arrangement. Latest transfer passed all78 checksums, uptime14min, throttled0x0, SSD17GiB free. Persistent journald enabled (200M). Six competing services previously stopped (go-chatbot, model-switcher, lcm-serve, melotts, whisper, piper); check state, ask before changing. AXCL log permission warning previously nonfatal.

## Existing model and runtime
OMEN original checkpoint checkpoints/Qwen2.5-Coder-14B-Instruct (28GB). Full original S4 compiled using pulsar2 llm_build --hidden_state_type bf16 --weight_type s4 --post_weight_type s8 --kv_cache_len 1023 --prefill_len 128 --chip AX650 --parallel 4 --check_level 0; unset FLOAT_MATMUL_USE_CONV_EU. 48 layers + head, 118min build. Pi models/qwen_coder_14b_s4_ctx1024/ contains qwen2_p128_l{i}_together.axmodel, qwen2_post.axmodel, BF16 embeddings model.embed_tokens.weight.bfloat16.bin (1557135360 bytes), tokenizer/. Total9.3GiB. Do not rebuild.
Model: hidden5120, intermediate13824, 48 layers, 40 query heads, 8 KV heads, head dim128, KV dim1024, vocab152064, untied embeddings, RMSNorm eps1e-6, rope_theta1000000, no rope scaling, SiLU, no sliding window, dropout0, native max32768; compiled prefill128 and KV_LEN1023. Q/K/V biases, no O/MLP biases. Group0 inputs BF16 K/V [1,1023,1024], input [1,1,5120], mask [1,1,1024], indices uint32 [1,1]; outputs K/V [1,1,1024], output [1,1,5120]. Group1 dummy K/V [1,1,5120], input [1,128,5120], mask [1,128,128], indices [1,128]; outputs K/V [1,128,1024], output [1,128,5120]. Mask -65536, decode past prefix and last slot zero. Inspect runtime for exact output keys.
AXEngine session axe.InferenceSession(path,providers=['AXCLRTExecutionProvider']); session.run(None,feed,shape_group=group). Private AXCL cleanup workaround in existing runtimes: inner._unload(), remove registry entry, no-op destructor, finalize once and unregister atexit. Inspect before reusing; standalone process only.
Existing runtime/qwen14b_first_token.py: all48 layers paged, first token73594 triple backtick, 158s total. runtime/qwen14b_paged.py:35 resident layers + NPU head, 13 paged, correct add_numbers, mean32.233s/decode (.0310tok/s), total598s. Original JSON/log copied to OMEN results/physical_14b/. runtime/qwen14b_cpu_head.py:40 resident layers CMM6342, 8 paged, first4 tokens correct prefix, ~20.27s/decode (.0493tok/s). CPU head cold1161ms then ~58–88ms. Existing CPU-head runtime writes paged result filename (may have overwritten Pi original); preserve OMEN evidence. cmm_used() in token loop can impose >=1s polling delay outside decode timing. Remove from fast loop. First-token exact check is diagnostic for changed quantization, not universal equivalence.

## CPU INT4 assets (ready)
Pi models/cpu_head_int4/{lm_head_int4.bin,norm_fp32.bin,metadata.json,SHA256SUMS}, head464.06MiB, verified. CPUHeadINT4 in runtime/cpu_head_int4.py, ctypes library runtime/libcpu_head_int4.so. RMSNorm FP32, activation INT8 per block, dotprod. Real head weights synthetic hidden test: 2 threads37.747ms, cosine .9999851 against selected dense INT4 rows; not yet verified against original head on actual saved hidden (benchmarks/cpu_head_first_logits.npz).
CPU layers42..47 in models/cpu_layers_int4/layer_XX/, 985MiB total, all78 SHA256 entries passed on Pi. OMEN exports export/export_cpu_head_int4.py and export/export_cpu_layers_int4.py. Each matrix row-major, blocks32 values, 20 bytes: little-endian FP32 scale then16 packed bytes; low nibble first16, high nibble second16, signed q=nibble-8. Scale max(max/7,-min/8,1e-12), rounded clamp[-8,7]. Metadata shape [out,in], bytes. q/o [5120,5120], k/v [1024,5120], gate/up [13824,5120], down [5120,13824]. Files q_proj.bin etc; vectors FP32 little-endian input_layernorm_weight.bin, post_attention_layernorm_weight.bin, self_attn_{q,k,v}_proj_bias.bin. Verify metadata before use.
Native runtime/cpu_matvec_int4.cpp exports int4_matvec(weights,input,output,in_features,out_features,threads), three pointers then three ints, returns void. Pi library runtime/libcpu_matvec_int4.so. Build on Pi if needed: g++ -O3 -std=c++17 -mcpu=cortex-a76+dotprod -fopenmp -shared -fPIC runtime/cpu_matvec_int4.cpp -o runtime/libcpu_matvec_int4.so (same flags for head). Source synced to OMEN; ARM libraries deliberately not synced. benchmarks/test_cpu_transformer_int4.py synthetic seven projections total14.000ms two threads, p95 14.147ms; not full transformer. Head benchmark benchmarks/test_cpu_head_int4.py. Source files untracked at handover; two export scripts root-owned from Docker, readable. Do not discard them.

## Earlier research (do not repeat)
SamsungLabs/LittleBit commit ef9ec709ad40aa1efb46287a96198519e51bfe06. Binary factors U,V with four scales: ((((x*v2)@V.T)*(v1*u2))@U.T)*u1. Joint ITQ initialization needs QAT. Upstream rank formula undercounts 16*r bits per branch. Packing LSB-first int32 +1=0,-1=1. No native binary arithmetic established. Pulsar2 S8 expanded factors work; dynamic packed UINT8 LUT Gather expands on NPU at runtime. Resident weights private AXEngine buffers, no repeated weight uploads. Packed gate/up each ~8.5MiB, CMM~11MiB each, ~30ms each. Layer0 real coding activation QAT gate test relative RMSE .24765, up .27418. Compensated dense down trained on approximate SwiGLU, validation .129275; FP32 output + two residual input passes physical .129438 vs teacher, ~8ms. Complete runtime/hybrid_mlp_v2.py layer0 MLP physical 4096 samples relative RMSE .128722 vs teacher, cosine .994815, mean68.86ms, CMM+93MiB. 48-layer extrapolation not a demonstrated model. FP32 accumulator output avoids U8 output quantization. Full research in docs/DESIGN.md. No more GPU benchmarks or training requested now.
Original BF16 14B and layer0-only ideal FP32 hybrid evaluation both4/5 manual coding prompts, first4 responses identical, LRU failed/incomplete; not formal tests or full compressed model. Original BF16 CPU offload .508tok/s on OMEN. 0.5B S4 runtime runtime/littlebit_llm.py ~10tok/s Pi, working fallback. Four short-context S4 NPU layers mean46.995ms chain; 48 layers exceed CMM. 42 full-context resident estimate6658MiB, margin382MiB; not yet tested. Expected ~1.5tok/s from estimates only; PCIe/KV transfers and CPU attention may reduce this.

## Publication
GitHub stevef1uk/littlebit.axcl, last confirmed commit fd411bf, docs/DESIGN.md, docs/LICENSES.md, docs/RPI_DEPLOYMENT.md, LICENSE, NOTICE. HF private Seahop/Qwen2.5-Coder-14B-S4-AX8850 and Seahop/Qwen2.5-Coder-14B-LittleBit-Hybrid-Layer0, model cards only, no weights. Vendor redistribution permission unresolved. No publication without approval. Go Whisplay chatbot integration later; HTTP timeout120s, existing services and reset mechanisms must not be changed now.

## Persistent-device-KV runtime validation (2026-12-01)

`runtime/qwen14b_hybrid_persistent_kv.py` is the preferred validated
paging-free runtime. Preserve `runtime/qwen14b_hybrid_cpu.py` as the
conventional full-cache numerical regression reference. Both use 42 resident
NPU layers, six CPU INT4 layers, and the CPU INT4 output head.

- Exact full-vocabulary logit equivalence (max absolute difference 0.0) at
  prompt lengths 8, 20, 39, 127, 128, and 129, plus selected decode positions
  through context position 1022.
- Exact logit equality after resetting from a full 1,023-token context to an
  8-token prompt.
- Five coding prompts at a 256-token cap had identical complete token-ID
  sequences and responses in both runtimes; all terminated through EOS.
- A 30-minute persistent-KV run completed 100 addition generations over
  1,816.2 seconds. Decode mean/median/P95 were 0.557/0.555/0.579 s,
  equivalent to 1.795 decode tokens/s. End-to-end visible throughput,
  including prompt prefill, was 0.936 tokens/s.
- CMM remained 6,701 MiB during inference and returned to 66 MiB after
  explicit cleanup. Throttling stayed `0x0`; CPU/NPU temperatures peaked at
  58.95/47 C. Host RAM and swap remained stable; no NPU session identity
  changed during generation.

Full test details and artifact paths are in
`docs/RESULTS_HYBRID_CPU_20261201.md`. The tests ran while existing services
including `go-chatbot`, `lcm-serve`, `melotts`, `model-switcher`, and `piper`
were active; none were changed. The nonfatal AXCL `/tmp/axcl/axcl_logs.txt`
permission warning remains. `docs/DESIGN.md` is intentionally unchanged.
