#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iostream>

extern "C" {
struct PersistentRoute {
  std::uint32_t token;
  std::uint32_t expert;
  float weight;
};
int persistent_plan(const float*, std::size_t, std::size_t, std::size_t, std::size_t,
                    PersistentRoute*, std::size_t, char*, std::size_t);
int persistent_expert(const float*, const float*, const float*, const float*, std::size_t,
                      std::size_t, std::size_t, std::size_t, float*, std::size_t,
                      char*, std::size_t);
}

int main() {
  char error[128] = {};
  const float logits[] = {2, 1, 0, -1};
  PersistentRoute routes[2] = {};
  if (persistent_plan(logits, 1, 4, 4, 2, routes, 2, error, sizeof(error)) != 0 ||
      routes[0].token != 0 || routes[0].expert != 0 ||
      routes[1].token != 0 || routes[1].expert != 1 ||
      std::fabs(routes[0].weight - 0.7310586f) > 0.000001f ||
      std::fabs(routes[1].weight - 0.2689414f) > 0.000001f) {
    std::cerr << "invalid persistent routing result: " << error << '\n';
    return 1;
  }
  const float gate[] = {1, 0};
  const float up[] = {0, 1};
  const float down[] = {1, 2};
  const float input[] = {1, 2};
  float output[2] = {};
  const float expected = 2.0f / (1.0f + std::exp(-1.0f));
  if (persistent_expert(gate, up, down, input, 2, 1, 2, 2, output, 2,
                        error, sizeof(error)) != 0 ||
      std::fabs(output[0] - expected) > 0.000001f ||
      std::fabs(output[1] - 2 * expected) > 0.000001f) {
    std::cerr << "invalid persistent expert result: " << error << '\n';
    return 1;
  }
  if (persistent_expert(gate, up, down, input, 2, 1, 1, 2, output, 2,
                        error, sizeof(error)) != -1 ||
      std::strstr(error, "invalid expert buffer sizes") == nullptr ||
      persistent_plan(logits, 1, 4, 3, 2, routes, 2, error, sizeof(error)) != -1 ||
      std::strstr(error, "invalid routing input") == nullptr) {
    std::cerr << "invalid persistent buffer was accepted\n";
    return 1;
  }
  return 0;
}
