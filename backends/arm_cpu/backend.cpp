#include "backend.h"

namespace littlebit::cpu {

const char* backend_name() { return "arm_cpu"; }

KernelMode kernel_mode() {
#if defined(LITTLEBIT_FORCE_SCALAR)
  return KernelMode::Scalar;
#elif defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD)
  return KernelMode::Neon;
#elif defined(__AVX2__)
  return KernelMode::Avx2;
#else
  return KernelMode::Scalar;
#endif
}

const char* kernel_mode_name(KernelMode mode) {
  switch (mode) {
    case KernelMode::Scalar: return "scalar";
    case KernelMode::Neon: return "neon";
    case KernelMode::Avx2: return "avx2";
  }
  return "unknown";
}

bool is_axcl_linked() { return false; }

} // namespace littlebit::cpu
