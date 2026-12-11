// Experimental parity probe: existing AXCL-host DraftEngine (pure-CPU path)
// vs the hardware-independent CpuModel, on identical INT4 artifacts.
//
// The benchmark worker defines its own main() and lives in an anonymous
// namespace, so it is included with main() renamed. No AXCL device calls are
// made here; the TU is linked against libaxcl_rt only because the worker
// references the AXCL runtime.

#define main littlebit_m62_worker_unused_main
#include "../benchmarks/m62/m62_worker.cpp"
#undef main

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

#include "model.h"

namespace {

struct Options {
  std::string model_dir = "models/cpu_draft_05b_int4";
  std::string embed =
      "models/qwen_coder_05b_s4_ctx1024/model.embed_tokens.weight.bfloat16.bin";
  std::string valid_ids;
  int threads = 1;
  int gen = 16;
  int max_pos = 4096;
  std::vector<std::vector<int>> prompts;
};

std::vector<int> parse_prompt(const std::string& text) {
  std::vector<int> ids;
  size_t i = 0;
  while (i < text.size()) {
    size_t comma = text.find(',', i);
    if (comma == std::string::npos) comma = text.size();
    ids.push_back(std::atoi(text.substr(i, comma - i).c_str()));
    i = comma + 1;
  }
  return ids;
}

Options parse_args(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "missing value for %s\n", a.c_str());
        std::exit(2);
      }
      return argv[++i];
    };
    if (a == "--model-dir") {
      o.model_dir = next();
    } else if (a == "--embed") {
      o.embed = next();
    } else if (a == "--valid-ids") {
      o.valid_ids = next();
    } else if (a == "--threads") {
      o.threads = std::atoi(next().c_str());
    } else if (a == "--gen") {
      o.gen = std::atoi(next().c_str());
    } else if (a == "--max-pos") {
      o.max_pos = std::atoi(next().c_str());
    } else if (a == "--prompt") {
      o.prompts.push_back(parse_prompt(next()));
    } else if (a == "--help" || a == "-h") {
      std::printf(
          "usage: %s --valid-ids FILE [--model-dir DIR] [--embed FILE]\n"
          "          [--threads N] [--gen N] [--max-pos N] [--prompt 1,2,3]\n",
          argv[0]);
      std::exit(0);
    } else {
      std::fprintf(stderr, "unknown arg: %s\n", a.c_str());
      std::exit(2);
    }
  }
  if (o.valid_ids.empty()) {
    std::fprintf(stderr, "--valid-ids is required\n");
    std::exit(2);
  }
  if (o.prompts.empty()) {
    o.prompts.push_back({1, 2, 3, 4, 5, 6, 7, 8});
    std::vector<int> twenty;
    for (int t = 100; t < 120; ++t) twenty.push_back(t);
    o.prompts.push_back(twenty);
    o.prompts.push_back({9707, 1879, 374, 264, 10950, 17847, 13});
  }
  if (o.gen < 1 || o.threads < 1 || o.max_pos < 8) {
    std::fprintf(stderr, "invalid --gen/--threads/--max-pos\n");
    std::exit(2);
  }
  return o;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b) {
  const size_t n = a.size() < b.size() ? a.size() : b.size();
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
  }
  if (na == 0.0 || nb == 0.0) return 0.0;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

void print_sequence(const char* name, const std::vector<int>& seq) {
  std::printf("%s:", name);
  for (int t : seq) std::printf(" %d", t);
  std::printf("\n");
}

void print_top(const char* name, const std::vector<float>& logits, int n) {
  std::vector<int> idx(logits.size());
  std::iota(idx.begin(), idx.end(), 0);
  const int k = std::min<int>(n, idx.size());
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });
  std::printf("%s:", name);
  for (int i = 0; i < k; ++i) {
    std::printf(" %d:%.5f", idx[i], logits[idx[i]]);
  }
  std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
  const Options o = parse_args(argc, argv);

  std::printf("draft artifacts: %s\n", o.model_dir.c_str());
  std::printf("embed: %s\n", o.embed.c_str());
  std::printf("valid ids: %s\n", o.valid_ids.c_str());
  std::printf("threads=%d gen=%d max_pos=%d prompts=%zu\n", o.threads, o.gen,
              o.max_pos, o.prompts.size());

  DraftEngine draft(o.model_dir, o.embed, o.valid_ids);
  littlebit::cpu::CpuModel model(littlebit::cpu::qwen2_5_coder_0_5b(o.max_pos),
                                 o.model_dir, o.threads, o.valid_ids);

  bool all_ok = true;
  for (size_t pi = 0; pi < o.prompts.size(); ++pi) {
    const std::vector<int>& prompt = o.prompts[pi];
    draft.reset();
    model.reset();

    std::vector<int> dseq;
    std::vector<int> mseq;
    int d = draft.prefill(prompt, o.threads);
    int m = model.prefill(prompt);
    dseq.push_back(d);
    mseq.push_back(m);
    const double cos_prefill = cosine(draft.logits, model.last_logits());
    bool ok = (d == m);
    int first_bad = ok ? -1 : 0;
    int draft_at_bad = d;
    int model_at_bad = m;

    for (int k = 1; k < o.gen; ++k) {
      d = draft.decode(d, false, o.threads);
      m = model.decode(m);
      dseq.push_back(d);
      mseq.push_back(m);
      if (ok && d != m) {
        ok = false;
        first_bad = k;
        draft_at_bad = d;
        model_at_bad = m;
        const std::vector<float>& dlg = draft.logits;
        const std::vector<float>& mlg = model.last_logits();
        std::printf("  divergence at generated token %d on identical prefix\n", k);
        print_top("    draft top", dlg, 6);
        print_top("    cpu   top", mlg, 6);
        std::printf("    draft's %d: draft=%.6f cpu=%.6f | cpu's %d: draft=%.6f cpu=%.6f\n",
                    d, dlg[d], mlg[d], m, dlg[m], mlg[m]);
      }
    }
    const double cos_final = cosine(draft.logits, model.last_logits());

    std::printf(
        "prompt %zu len=%zu prefill draft=%d cpu=%d cos_prefill=%.6f "
        "cos_final=%.6f %s\n",
        pi, prompt.size(), dseq[0], mseq[0], cos_prefill, cos_final,
        ok ? "PASS" : "FAIL");
    if (!ok) {
      std::printf("  first divergence at generated token %d (draft=%d cpu=%d)\n",
                  first_bad, draft_at_bad, model_at_bad);
      print_sequence("  draft", dseq);
      print_sequence("  cpu  ", mseq);
    }
    all_ok = all_ok && ok;
  }

  std::printf(all_ok ? "PARITY: PASS\n" : "PARITY: FAIL\n");
  return all_ok ? 0 : 1;
}
