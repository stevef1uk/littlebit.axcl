#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backend.h"
#include "common/version.h"
#include "model.h"

using littlebit::cpu::CpuModel;
using littlebit::cpu::model_config_from_name;

namespace {

bool is_stop_token(int t) { return t == 151643 || t == 151645; }

std::vector<int> parse_ids(const std::string& s) {
  std::vector<int> ids;
  std::stringstream ss(s);
  std::string item;
  while (std::getline(ss, item, ',')) {
    if (item.empty()) continue;
    ids.push_back(std::stoi(item));
  }
  return ids;
}

void usage() {
  std::cerr
      << "usage: littlebit-cpu --model-dir DIR --tokens 1,2,3 [options]\n"
      << "       littlebit-cpu --model-dir DIR --serve\n"
      << "  --model-config NAME model config (default qwen2_5_coder_0_5b)\n"
      << "  --max-pos N        KV cache length (default 4096)\n"
      << "  --threads N        worker threads (default 1)\n"
      << "  --gen N            generate N tokens greedily after prefill\n"
      << "  --logits-out PATH  write next-token logits (f32) after prefill\n"
      << "  --valid-ids PATH   restrict argmax to token ids listed in PATH\n"
      << "  --serve            line protocol on stdin/stdout (READY/GEN/CHUNK/DONE/QUIT/BYE)\n";
}

void run_serve(CpuModel& model) {
  const auto& cfg = model.config();
  std::cout << "READY {"
            << "\"backend\":\"" << littlebit::cpu::backend_name() << "\","
            << "\"kernel\":\""
            << littlebit::cpu::kernel_mode_name(littlebit::cpu::kernel_mode())
            << "\","
            << "\"version\":\"" << littlebit::common::version() << "\","
            << "\"max_context\":" << cfg.max_pos << ","
            << "\"vocab\":" << cfg.vocab << ","
            << "\"layers\":" << cfg.layers << ","
            << "\"threads\":" << model.threads()
            << "}\n"
            << std::flush;

  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    std::istringstream iss(line);
    std::string cmd;
    iss >> cmd;
    if (cmd == "QUIT") break;
    if (cmd != "GEN") {
      std::cout << "ERROR unknown command: " << cmd << "\n" << std::flush;
      continue;
    }
    int max_tokens = 0;
    if (!(iss >> max_tokens) || max_tokens < 1 || max_tokens > 2048) {
      std::cout << "ERROR invalid max_tokens (expected 1..2048)\n" << std::flush;
      continue;
    }
    std::vector<int> prompt;
    int tid = 0;
    bool bad_tok = false;
    while (iss >> tid) {
      if (tid < 0 || tid >= cfg.vocab) {
        bad_tok = true;
        break;
      }
      prompt.push_back(tid);
    }
    if (bad_tok || prompt.empty() ||
        static_cast<int>(prompt.size()) >= cfg.max_pos) {
      std::cout << "ERROR invalid prompt token count/range (expected 1.."
                << (cfg.max_pos - 1) << ")\n"
                << std::flush;
      continue;
    }

    const int limit = std::min<int>(max_tokens,
                                    cfg.max_pos - static_cast<int>(prompt.size()) + 1);
    try {
      model.reset();
      const auto t0 = std::chrono::steady_clock::now();
      int tok = model.prefill(prompt);
      const auto t1 = std::chrono::steady_clock::now();
      const double prefill_ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();

      std::vector<int> output;
      if (!is_stop_token(tok)) {
        output.push_back(tok);
        std::cout << "CHUNK " << tok << "\n" << std::flush;
      }

      int decoded = 0;
      double decode_ms = 0.0;
      if (!output.empty() && static_cast<int>(output.size()) < limit) {
        const auto d0 = std::chrono::steady_clock::now();
        while (static_cast<int>(output.size()) < limit) {
          tok = model.decode(tok);
          if (is_stop_token(tok)) break;
          ++decoded;
          output.push_back(tok);
          std::cout << "CHUNK " << tok << "\n" << std::flush;
        }
        const auto d1 = std::chrono::steady_clock::now();
        decode_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
      }

      const double prompt_tok_s =
          prefill_ms > 0.0 ? 1000.0 * prompt.size() / prefill_ms : 0.0;
      const double decode_tok_s =
          decode_ms > 0.0 ? 1000.0 * decoded / decode_ms : 0.0;

      std::cout << std::fixed << std::setprecision(3);
      std::cout << "DONE {"
                << "\"prompt_tokens\":" << prompt.size() << ","
                << "\"completion_tokens\":" << output.size() << ","
                << "\"prompt_eval_ms\":" << prefill_ms << ","
                << "\"prompt_tok_s\":" << prompt_tok_s << ","
                << "\"decode_ms\":" << decode_ms << ","
                << "\"decode_tok_s\":" << decode_tok_s
                << "}\n"
                << std::flush;
      std::cout.unsetf(std::ios::floatfield);
    } catch (const std::exception& e) {
      std::cout << "ERROR " << e.what() << "\n" << std::flush;
    }
  }
  std::cout << "BYE\n" << std::flush;
}

} // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string model_config = "qwen2_5_coder_0_5b";
  std::string tokens_str;
  std::string logits_out;
  std::string valid_ids;
  int max_pos = 4096;
  int threads = 1;
  int gen = 0;
  bool serve = false;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto next = [&]() -> std::string {
        if (++i >= argc) throw std::runtime_error("missing value for " + a);
        return argv[i];
      };
      if (a == "--model-dir") model_dir = next();
      else if (a == "--model-config") model_config = next();
      else if (a == "--tokens") tokens_str = next();
      else if (a == "--max-pos") max_pos = std::stoi(next());
      else if (a == "--threads") threads = std::stoi(next());
      else if (a == "--gen") gen = std::stoi(next());
      else if (a == "--logits-out") logits_out = next();
      else if (a == "--valid-ids") valid_ids = next();
      else if (a == "--serve") serve = true;
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else throw std::runtime_error("unknown arg: " + a);
    }
    if (model_dir.empty() || (!serve && tokens_str.empty())) {
      usage();
      return 2;
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    usage();
    return 2;
  }

  try {
    const auto cfg = model_config_from_name(model_config, max_pos);
    CpuModel model(cfg, model_dir, threads, valid_ids);

    if (serve) {
      run_serve(model);
      return 0;
    }

    const auto ids = parse_ids(tokens_str);
    const auto start = std::chrono::steady_clock::now();
    const int next = model.prefill(ids);
    const auto end = std::chrono::steady_clock::now();
    const double ms =
        std::chrono::duration<double, std::milli>(end - start).count();

    if (!logits_out.empty()) model.write_logits(logits_out);

    std::cerr << "prefill_ms " << ms << "\n";
    std::cerr << "position " << model.position() << "\n";
    std::cout << "next " << next << "\n";

    if (gen > 0) {
      std::vector<int> seq;
      seq.push_back(next);
      int tok = next;
      const auto dstart = std::chrono::steady_clock::now();
      for (int k = 1; k < gen; ++k) {
        tok = model.decode(tok);
        seq.push_back(tok);
      }
      const auto dend = std::chrono::steady_clock::now();
      const double dms =
          std::chrono::duration<double, std::milli>(dend - dstart).count();
      if (gen > 1) {
        std::cerr << "decode_ms_total " << dms << "\n";
        std::cerr << "decode_tok_per_s " << (1000.0 * (gen - 1) / dms) << "\n";
      }
      std::cout << "seq";
      for (int t : seq) std::cout << " " << t;
      std::cout << "\n";
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
  return 0;
}
