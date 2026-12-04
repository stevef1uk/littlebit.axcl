# M22A resource log

- 2026-12-01: Initial inventory ran with `CUDA_VISIBLE_DEVICES=""`,
  `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`,
  `NUMEXPR_NUM_THREADS=1`, `nice -n 19`, and `ionice -c 3`.
- At start, `MemAvailable` was approximately 26 GiB, swap had 3.8 GiB used,
  and filesystem free space was approximately 81 GiB. HumanEval was active
  (exclusive GPU workload; high CPU/RAM use).
- Only JSON metadata, text logs, manifests, file sizes and SHA-256 hashes were
  read. No model or activation tensor was loaded, no CUDA workload was
  launched, and no existing asset was changed.
- The optional `scripts/activation_diagnostics.py` was not run because its
  safety check correctly refuses while HumanEval is active. It also requires
  `CUDA_VISIBLE_DEVICES=""` and at least 4 GiB `MemAvailable`.
- No experiment was suspended after starting; tensor-level numerical,
  outlier, SVD and rank experiments were deferred rather than competing with
  HumanEval.
- Generated M22A artifacts are approximately 2.6 MiB, far below the 1 GiB
  diagnostic-artifact limit. No dependencies, services, runtimes, checkpoints,
  models, logs or caches were deleted or modified.
