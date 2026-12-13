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
  const ModelConfig medium = model_config_from_name("qwen2_5_coder_14b", 512);
  if (medium.hidden != 5120 || medium.inter != 13824 || medium.layers != 48 ||
      medium.q_heads != 40 || medium.kv_heads != 8 || medium.head_dim != 128 ||
      medium.vocab != 152064 || medium.max_pos != 512) {
    throw std::runtime_error("incorrect 14B model configuration");
  }
  const ModelConfig large = model_config_from_name("qwen2_5_coder_32b", 512);
  if (large.hidden != 5120 || large.inter != 27648 || large.layers != 64 ||
      large.q_heads != 40 || large.kv_heads != 8 || large.head_dim != 128 ||
      large.vocab != 152064 || large.max_pos != 512) {
    throw std::runtime_error("incorrect 32B model configuration");
  }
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
