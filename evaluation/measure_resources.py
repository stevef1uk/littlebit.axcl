import resource
import runpy
import sys
import time
import torch

start = time.perf_counter()
torch.cuda.reset_peak_memory_stats()

try:
    runpy.run_path(sys.argv[1], run_name="__main__")
finally:
    elapsed = time.perf_counter() - start
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss

    print("\n=== RESOURCE SUMMARY ===")
    print(f"Elapsed: {elapsed:.3f} seconds")
    print(f"Peak process RAM: {rss / 1024:.2f} MiB")
    print(f"Peak CUDA allocated: "
          f"{torch.cuda.max_memory_allocated()/2**20:.2f} MiB")
    print(f"Peak CUDA reserved: "
          f"{torch.cuda.max_memory_reserved()/2**20:.2f} MiB")
