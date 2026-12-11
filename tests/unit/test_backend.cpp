#include <cassert>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include "backend.h"
#include "common/version.h"
#include "model.h"

int main() {
  using namespace littlebit::cpu;

  assert(std::strcmp(backend_name(), "arm_cpu") == 0);
  assert(!is_axcl_linked());
  assert(!littlebit::common::cpu_target_links_axcl());

  const ModelConfig draft = qwen2_5_coder_0_5b(256);
  assert(draft.hidden == 896 && draft.layers == 24 && draft.vocab == 151936);
  const ModelConfig target = model_config_from_name("qwen2_5_coder_7b", 256);
  assert(target.hidden == 3584 && target.inter == 18944);
  assert(target.layers == 28 && target.q_heads == 28 && target.kv_heads == 4);
  assert(target.head_dim == 128 && target.vocab == 152064);
  assert(target.max_pos == 256);
  bool rejected = false;
  try {
    (void)model_config_from_name("unknown", 256);
  } catch (const std::invalid_argument&) {
    rejected = true;
  }
  assert(rejected);

  const char* mode = kernel_mode_name(kernel_mode());
  assert(mode != nullptr && mode[0] != '\0');

  std::cout << "backend=" << backend_name()
            << " kernel=" << mode
            << " version=" << littlebit::common::version()
            << "\nOK\n";
  return 0;
}
