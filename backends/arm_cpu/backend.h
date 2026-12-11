#pragma once

namespace littlebit::cpu {

enum class KernelMode { Scalar, Neon, Avx2 };

const char* backend_name();
KernelMode kernel_mode();
const char* kernel_mode_name(KernelMode mode);
bool is_axcl_linked();

} // namespace littlebit::cpu
