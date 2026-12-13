// Standalone OMEN single-node reference generator for Phase 3 correctness
// verification of Qwen2.5-Coder-14B-Instruct CPU INT4.
// Reads prompt token IDs from stdin lines: "<id> <max_tokens> <eos> <t0,t1,...>"
// Emits: "REF id=<id> prompt_len=<p> gen_len=<g> tokens=<g0,g1,...>"

#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include "backends/arm_cpu/model.h"

namespace {

std::vector<int> parse_csv(const std::string& s) {
  std::vector<int> out;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) out.push_back(std::stoi(tok));
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string model_cfg = "qwen2_5_coder_14b";
  int max_pos = 512;
  int threads = 8;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--model-dir" && i + 1 < argc) model_dir = argv[++i];
    else if (a == "--model-config" && i + 1 < argc) model_cfg = argv[++i];
    else if (a == "--max-pos" && i + 1 < argc) max_pos = std::stoi(argv[++i]);
    else if (a == "--threads" && i + 1 < argc) threads = std::stoi(argv[++i]);
  }
  if (model_dir.empty()) {
    std::cerr << "usage: cpu14b-ref --model-dir DIR [--model-config NAME] "
                 "[--max-pos N] [--threads N]\n";
    return 2;
  }

  auto cfg = littlebit::cpu::model_config_from_name(model_cfg, max_pos);
  littlebit::cpu::CpuModel model(cfg, model_dir, threads);

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream iss(line);
    std::string rid, tok_csv;
    int max_tok = 32, eos = 151645;
    if (!(iss >> rid >> max_tok >> eos >> tok_csv)) continue;
    auto prompt = parse_csv(tok_csv);
    model.reset();
    std::vector<int> gen;
    int tok = model.prefill(prompt);
    gen.push_back(tok);
    for (int step = 1; step < max_tok && tok != eos; ++step) {
      tok = model.decode(tok);
      gen.push_back(tok);
    }
    std::cout << "REF id=" << rid << " prompt_len=" << prompt.size()
              << " gen_len=" << gen.size() << " tokens=";
    for (size_t i = 0; i < gen.size(); ++i) {
      if (i > 0) std::cout << ",";
      std::cout << gen[i];
    }
    std::cout << "\n" << std::flush;
  }
  return 0;
}
