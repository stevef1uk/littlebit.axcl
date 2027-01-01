#include "experiment.h"

#include <exception>
#include <iostream>

int main() {
  try {
    moe_experiment::Input input;
    input.tokens = {2, -3, 5};
    input.owners = {0, 1, 2, 3, 0, 1, 2, 3};
    input.top_k = 2;
    input.logits = {
        8, 7, 0, 0, 0, 0, 0, 0,
        0, 0, 8, 7, 0, 0, 0, 0,
        0, 0, 0, 0, 8, 7, 0, 0,
    };
    const auto expected = moe_experiment::reference(input);
    const auto actual = moe_experiment::run(input);
    if (actual != expected) {
      std::cerr << "experimental output differs from reference\n";
      return 1;
    }
    std::cout << "synthetic output:";
    for (float value : actual) std::cout << ' ' << value;
    std::cout << "\nmatched single-process reference\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "experiment failed: " << e.what() << '\n';
    return 1;
  }
}
