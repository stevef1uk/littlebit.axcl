#include "common/version.h"

namespace littlebit::common {

const char* version() { return "0.1.0-distributed-cpu-phase1"; }

bool cpu_target_links_axcl() { return false; }

} // namespace littlebit::common
