#include <cassert>
#include <cstring>
#include <iostream>

#include "backend.h"
#include "common/version.h"

int main() {
  using namespace littlebit::cpu;

  assert(std::strcmp(backend_name(), "arm_cpu") == 0);
  assert(!is_axcl_linked());
  assert(!littlebit::common::cpu_target_links_axcl());

  const char* mode = kernel_mode_name(kernel_mode());
  assert(mode != nullptr && mode[0] != '\0');

  std::cout << "backend=" << backend_name()
            << " kernel=" << mode
            << " version=" << littlebit::common::version()
            << "\nOK\n";
  return 0;
}
