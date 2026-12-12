#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "common/distributed/protocol.h"
#include "common/distributed/socket.h"
#include "common/version.h"
#include "model.h"

using namespace littlebit::distributed;
using std::runtime_error;
using littlebit::cpu::CpuModel;
using littlebit::cpu::qwen2_5_coder_0_5b;

namespace {

bool is_stop_token(int t) { return t == 151643 || t == 151645; }

void usage() {
  std::cerr
      << "usage: littlebit-coordinator --workers H:P,H:P,... [options]\n"
      << "  --prompt \"1 2 3\"   one-shot greedy generation\n"
      << "  --gen N            tokens to generate (default 1)\n"
      << "  --max-pos N        cap worker context length\n"
      << "  --draft-model-dir DIR  enable local 0.5B speculative draft\n"
      << "  --draft-threads N  local draft threads (default 1)\n"
      << "  --prefill-chunk N  pipeline target prefill in chunks (default 0, disabled)\n"
      << "  --serve            line protocol (READY/GEN/CHUNK/DONE/QUIT/BYE)\n"
      << "  --name NAME        hello name (default coordinator)\n";
}

struct Stats {
  int prompt_tokens = 0;
  int completion_tokens = 0;
  int draft_proposed = 0;
  int draft_accepted = 0;
  int target_only_fallbacks = 0;
  double prompt_eval_ms = 0.0;
  double draft_prefill_ms = 0.0;
  double draft_ms = 0.0;
  double verify_ms = 0.0;
  double decode_ms = 0.0;
};

struct Result {
  uint32_t pos = 0;
  int token = 0;
};

std::vector<int> parse_ids(const std::string& text) {
  std::string normalized = text;
  std::replace(normalized.begin(), normalized.end(), ',', ' ');
  std::istringstream iss(normalized);
  std::vector<int> ids;
  int id = 0;
  while (iss >> id) ids.push_back(id);
  return ids;
}

class Cluster {
 public:
  void set_max_pos_cap(int max_pos) {
    if (max_pos <= 0) throw std::invalid_argument("--max-pos must be positive");
    max_pos_cap_ = max_pos;
  }

  void set_prefill_chunk(int chunk) {
    if (chunk < 0) throw std::invalid_argument("--prefill-chunk must be nonnegative");
    prefill_chunk_ = chunk;
  }

  void connect(const std::vector<HostPort>& endpoints, const std::string& name) {
    if (endpoints.empty()) throw std::runtime_error("no workers configured");
    for (const HostPort& ep : endpoints) {
      UniqueFd fd(connect_tcp(ep.host, ep.port, 240, 250));
      send_message(fd.get(), make_message(MsgType::Hello, 0,
                                          encode_hello(Hello{kRoleCoordinator,
                                                             name})));
      const Message reply = recv_message(fd.get());
      if (reply.type == MsgType::Error) {
        throw std::runtime_error("worker " + ep.host + ":" +
                                 std::to_string(ep.port) + " rejected hello: " +
                                 decode_error(reply.payload).message);
      }
      if (reply.type != MsgType::HelloAck) {
        throw ProtocolError("expected HELLO_ACK from worker");
      }
      info_.push_back(decode_shard_info(reply.payload));
      fds_.push_back(std::move(fd));
    }
    validate();
  }

  const std::vector<ShardInfo>& info() const { return info_; }
  int layers() const { return layers_; }
  int vocab() const { return vocab_; }
  int max_pos() const { return max_pos_; }
  int threads() const { return threads_; }

  std::vector<int> generate(const std::vector<int>& prompt, int max_tokens,
                            Stats* stats,
                            const std::function<void(int)>& on_token = {},
                            CpuModel* draft = nullptr) {
    if (draft != nullptr) {
      return generate_speculative(prompt, max_tokens, *draft, stats, on_token);
    }
    if (prompt.empty()) throw std::runtime_error("empty prompt");
    if (max_tokens < 1) throw std::runtime_error("max_tokens must be >= 1");
    for (int id : prompt) {
      if (id < 0 || id >= vocab_) throw std::runtime_error("prompt token out of range");
    }

    reset_all();

    const int limit =
        std::min<int>(max_tokens, max_pos_ - static_cast<int>(prompt.size()) + 1);
    if (limit < 1) throw std::runtime_error("prompt longer than context");

    uint32_t request_id = 0;
    const auto p0 = std::chrono::steady_clock::now();
    Result result = prefill_target(prompt, request_id);
    const auto p1 = std::chrono::steady_clock::now();

    Stats local;
    local.prompt_tokens = static_cast<int>(prompt.size());
    local.prompt_eval_ms =
        std::chrono::duration<double, std::milli>(p1 - p0).count();

    int pos = static_cast<int>(prompt.size());
    int tok = result.token;
    std::vector<int> output;
    if (!is_stop_token(tok)) {
      output.push_back(tok);
      if (on_token) on_token(tok);
    }

    int decoded = 0;
    double decode_ms = 0.0;
    if (!output.empty() && static_cast<int>(output.size()) < limit) {
      const auto d0 = std::chrono::steady_clock::now();
      while (static_cast<int>(output.size()) < limit) {
        ++request_id;
        send_tokens(request_id, static_cast<uint32_t>(pos), {tok});
        result = read_result(request_id);
        if (result.pos != static_cast<uint32_t>(pos)) {
          throw ProtocolError("result position mismatch");
        }
        ++pos;
        tok = result.token;
        if (is_stop_token(tok)) break;
        ++decoded;
        output.push_back(tok);
        if (on_token) on_token(tok);
      }
      const auto d1 = std::chrono::steady_clock::now();
      decode_ms = std::chrono::duration<double, std::milli>(d1 - d0).count();
    }

    local.completion_tokens = static_cast<int>(output.size());
    local.decode_ms = decode_ms;
    if (stats != nullptr) *stats = local;
    return output;
  }

  void shutdown_all() {
    for (auto& fd : fds_) {
      try { send_simple(fd.get(), MsgType::Shutdown); } catch (...) {}
    }
    for (auto& fd : fds_) {
      try {
        while (true) {
          const Message msg = recv_message(fd.get());
          if (msg.type == MsgType::Bye) break;
          if (msg.type == MsgType::Error) {
            throw std::runtime_error(decode_error(msg.payload).message);
          }
        }
      } catch (...) {
      }
    }
    fds_.clear();
  }

 private:
  Result prefill_target(const std::vector<int>& prompt, uint32_t& request_id) {
    const std::size_t chunk = prefill_chunk_ > 0
        ? static_cast<std::size_t>(prefill_chunk_) : prompt.size();
    std::deque<std::pair<uint32_t, uint32_t>> pending;
    Result result;
    auto receive = [&]() {
      const auto expected = pending.front();
      pending.pop_front();
      result = read_result(expected.first);
      if (result.pos != expected.second) {
        throw ProtocolError("prefill result position mismatch");
      }
    };
    for (std::size_t pos = 0; pos < prompt.size(); pos += chunk) {
      const std::size_t end = std::min(pos + chunk, prompt.size());
      ++request_id;
      send_tokens(request_id, static_cast<uint32_t>(pos),
                  std::vector<int>(prompt.begin() + pos, prompt.begin() + end));
      pending.emplace_back(request_id, static_cast<uint32_t>(end - 1));
      if (pending.size() == 2) receive();
    }
    while (!pending.empty()) receive();
    return result;
  }

  std::vector<int> generate_speculative(
      const std::vector<int>& prompt, int max_tokens, CpuModel& draft,
      Stats* stats, const std::function<void(int)>& on_token) {
    if (prompt.empty()) throw std::runtime_error("empty prompt");
    if (max_tokens < 1) throw std::runtime_error("max_tokens must be >= 1");
    bool draft_usable = true;
    for (int id : prompt) {
      if (id < 0 || id >= vocab_) {
        throw std::runtime_error("prompt token out of target range");
      }
      if (id >= draft.config().vocab) {
        draft_usable = false;
      }
    }

    reset_all();
    const int limit =
        std::min<int>(max_tokens, max_pos_ - static_cast<int>(prompt.size()) + 1);
    if (limit < 1) throw std::runtime_error("prompt longer than context");

    Stats local;
    local.prompt_tokens = static_cast<int>(prompt.size());
    uint32_t request_id = 0;

    const auto p0 = std::chrono::steady_clock::now();
    const Result first = prefill_target(prompt, request_id);
    const auto p1 = std::chrono::steady_clock::now();
    local.prompt_eval_ms =
        std::chrono::duration<double, std::milli>(p1 - p0).count();

    if (draft_usable) {
      const auto dp0 = std::chrono::steady_clock::now();
      (void)draft.prefill(prompt);
      const auto dp1 = std::chrono::steady_clock::now();
      local.draft_prefill_ms =
          std::chrono::duration<double, std::milli>(dp1 - dp0).count();
    }

    int target_pos = static_cast<int>(prompt.size());
    int pending = first.token;
    std::vector<int> output;
    auto emit = [&](int token) {
      if (is_stop_token(token)) return;
      output.push_back(token);
      if (on_token) on_token(token);
    };
    emit(pending);

    const auto d0 = std::chrono::steady_clock::now();
    while (!output.empty() && static_cast<int>(output.size()) < limit) {
      const int remaining = limit - static_cast<int>(output.size());
      const int target_room = max_pos_ - target_pos;
      const int draft_room = draft.config().max_pos - draft.position();
      const int proposal_limit =
          std::min({3, remaining - 1, target_room - 1, draft_room - 1});

      if (pending < 0 || pending >= draft.config().vocab) {
        draft_usable = false;
      }
      if (!draft_usable ||
          proposal_limit <= 0) {
        if (target_pos >= max_pos_) break;
        const auto v0 = std::chrono::steady_clock::now();
        const uint32_t id = ++request_id;
        send_tokens(id, static_cast<uint32_t>(target_pos), {pending});
        const Result next = read_result(id);
        const auto v1 = std::chrono::steady_clock::now();
        local.verify_ms +=
            std::chrono::duration<double, std::milli>(v1 - v0).count();
        if (next.pos != static_cast<uint32_t>(target_pos)) {
          throw ProtocolError("target-only result position mismatch");
        }
        ++target_pos;
        ++local.target_only_fallbacks;
        pending = next.token;
        emit(pending);
        if (is_stop_token(pending)) break;
        continue;
      }

      std::vector<int> proposals;
      proposals.reserve(static_cast<size_t>(proposal_limit));
      int draft_input = pending;
      const auto draft_start = std::chrono::steady_clock::now();
      for (int i = 0; i < proposal_limit; ++i) {
        const int token = draft.decode(draft_input);
        if (token < 0 || token >= vocab_) {
          throw ProtocolError("draft proposed token outside target vocabulary");
        }
        proposals.push_back(token);
        draft_input = token;
        if (is_stop_token(token)) break;
      }
      const auto draft_end = std::chrono::steady_clock::now();
      local.draft_ms +=
          std::chrono::duration<double, std::milli>(draft_end - draft_start)
              .count();
      local.draft_proposed += static_cast<int>(proposals.size());

      std::vector<int> batch;
      batch.reserve(proposals.size() + 1);
      batch.push_back(pending);
      for (int token : proposals) batch.push_back(token);

      const auto v0 = std::chrono::steady_clock::now();
      const uint32_t id = ++request_id;
      send_token_batch(id, static_cast<uint32_t>(target_pos), batch);
      const ResultTokens verified = read_result_tokens(id);
      const auto v1 = std::chrono::steady_clock::now();
      local.verify_ms +=
          std::chrono::duration<double, std::milli>(v1 - v0).count();
      if (verified.pos_start != static_cast<uint32_t>(target_pos) ||
          verified.tokens.size() != batch.size()) {
        throw ProtocolError("speculative verification shape mismatch");
      }

      size_t accepted = 0;
      while (accepted < proposals.size() &&
             verified.tokens[accepted] == proposals[accepted]) {
        ++accepted;
      }
      local.draft_accepted += static_cast<int>(accepted);

      if (accepted == proposals.size()) {
        const int bonus = verified.tokens.back();
        target_pos += static_cast<int>(batch.size());
        if (!proposals.empty() && !is_stop_token(proposals.back())) {
          const auto sync_start = std::chrono::steady_clock::now();
          (void)draft.decode(proposals.back());
          const auto sync_end = std::chrono::steady_clock::now();
          local.draft_ms +=
              std::chrono::duration<double, std::milli>(sync_end - sync_start)
                  .count();
        }
        for (int token : proposals) emit(token);
        if (!proposals.empty() && is_stop_token(proposals.back())) break;
        pending = bonus;
        emit(pending);
        if (is_stop_token(pending)) break;
      } else {
        const int correction = verified.tokens[accepted];
        const int committed_pos =
            target_pos + 1 + static_cast<int>(accepted);
        rollback_all(static_cast<uint32_t>(committed_pos), ++request_id);
        draft.rollback(committed_pos);
        target_pos = committed_pos;
        for (size_t i = 0; i < accepted; ++i) emit(proposals[i]);
        pending = correction;
        emit(pending);
        if (is_stop_token(pending)) break;
      }
    }

    const auto d1 = std::chrono::steady_clock::now();
    local.decode_ms =
        std::chrono::duration<double, std::milli>(d1 - d0).count();
    local.completion_tokens = static_cast<int>(output.size());
    if (stats != nullptr) *stats = local;
    return output;
  }

  void validate() {
    layers_ = static_cast<int>(info_[0].layers);
    vocab_ = static_cast<int>(info_[0].vocab);
    const int worker_max_pos = static_cast<int>(info_[0].max_pos);
    max_pos_ = worker_max_pos;
    threads_ = static_cast<int>(info_[0].threads);

    if (layers_ <= 0 || vocab_ <= 0 || max_pos_ <= 0) {
      throw runtime_error("invalid worker config");
    }
    if (!info_.front().owns_embed) {
      throw runtime_error("first worker does not own embeddings");
    }
    if (!info_.back().owns_head) {
      throw runtime_error("last worker does not own the LM head");
    }
    if (info_.front().layer_begin != 0) {
      throw runtime_error("first worker does not start at layer 0");
    }
    if (info_.back().layer_end != static_cast<uint32_t>(layers_)) {
      throw runtime_error("last worker does not end at the final layer");
    }
    for (std::size_t i = 0; i < info_.size(); ++i) {
      const ShardInfo& s = info_[i];
      if (s.layer_end <= s.layer_begin ||
          s.layer_end > static_cast<uint32_t>(layers_)) {
        throw runtime_error("invalid worker layer range");
      }
      if (i > 0 && s.layer_begin != info_[i - 1].layer_end) {
        throw runtime_error("worker layer ranges are not contiguous");
      }
      if (s.owns_embed != (i == 0 ? 1u : 0u) ||
          s.owns_head != (i + 1 == info_.size() ? 1u : 0u)) {
        throw runtime_error("embedding/head ownership does not match pipeline");
      }
      if (static_cast<int>(s.layers) != layers_ ||
          static_cast<int>(s.vocab) != vocab_ ||
          static_cast<int>(s.hidden) != static_cast<int>(info_[0].hidden) ||
          static_cast<int>(s.inter) != static_cast<int>(info_[0].inter) ||
          static_cast<int>(s.q_heads) != static_cast<int>(info_[0].q_heads) ||
          static_cast<int>(s.kv_heads) != static_cast<int>(info_[0].kv_heads) ||
          static_cast<int>(s.head_dim) != static_cast<int>(info_[0].head_dim) ||
          static_cast<int>(s.max_pos) != worker_max_pos ||
          s.rope_theta != info_[0].rope_theta ||
          s.rms_eps != info_[0].rms_eps) {
        throw runtime_error("worker model configs differ");
      }
    }
    if (max_pos_cap_ > 0) max_pos_ = std::min(max_pos_, max_pos_cap_);
    if (info_.front().owns_embed && info_.back().owns_head) {
      std::cerr << "[coordinator] cluster: " << info_.size() << " workers, "
                << layers_ << " layers, vocab " << vocab_ << "\n";
    }
  }

  void reset_all() {
    try {
      for (auto& fd : fds_) send_simple(fd.get(), MsgType::Reset);
      for (auto& fd : fds_) {
        while (true) {
          const Message msg = recv_message(fd.get());
          if (msg.type == MsgType::ResetAck) break;
          if (msg.type == MsgType::Error) {
            throw std::runtime_error(decode_error(msg.payload).message);
          }
        }
      }
    } catch (...) {
      throw std::runtime_error("cluster reset failed");
    }
  }

  void send_tokens(uint32_t request_id, uint32_t pos_start,
                   const std::vector<int>& tokens) {
    ForwardTokens f;
    f.pos_start = pos_start;
    f.tokens.reserve(tokens.size());
    for (int t : tokens) f.tokens.push_back(static_cast<int32_t>(t));
    Message msg = make_message(MsgType::ForwardTokens, request_id,
                               encode_forward_tokens(f));
    msg.flags = kFlagWantToken;
    send_message(fds_.front().get(), msg);
  }

  void send_token_batch(uint32_t request_id, uint32_t pos_start,
                       const std::vector<int>& tokens) {
    ForwardTokens f;
    f.pos_start = pos_start;
    f.tokens.reserve(tokens.size());
    for (int token : tokens) f.tokens.push_back(static_cast<int32_t>(token));
    Message msg = make_message(MsgType::ForwardTokens, request_id,
                               encode_forward_tokens(f));
    msg.flags = kFlagWantTokenBatch;
    send_message(fds_.front().get(), msg);
  }

  ResultTokens read_result_tokens(uint32_t request_id) {
    UniqueFd& last = fds_.back();
    while (true) {
      const Message msg = recv_message(last.get());
      if (msg.type == MsgType::ResultTokens) {
        if (msg.request_id != request_id) {
          throw ProtocolError("result request id mismatch");
        }
        return decode_result_tokens(msg.payload);
      }
      if (msg.type == MsgType::Error) {
        throw std::runtime_error(decode_error(msg.payload).message);
      }
      if (msg.type == MsgType::Ping) {
        send_simple(last.get(), MsgType::Pong, msg.request_id);
        continue;
      }
      throw ProtocolError(std::string("unexpected message from last worker: ") +
                          msg_type_name(msg.type));
    }
  }

  void rollback_all(uint32_t pos, uint32_t request_id) {
    const std::vector<uint8_t> payload = encode_cache_position(CachePosition{pos});
    for (auto& fd : fds_) {
      send_message(fd.get(),
                   make_message(MsgType::Rollback, request_id, payload));
    }
    for (auto& fd : fds_) {
      while (true) {
        const Message msg = recv_message(fd.get());
        if (msg.type == MsgType::RollbackAck &&
            msg.request_id == request_id) {
          break;
        }
        if (msg.type == MsgType::Error) {
          throw std::runtime_error(decode_error(msg.payload).message);
        }
        if (msg.type == MsgType::Ping) {
          send_simple(fd.get(), MsgType::Pong, msg.request_id);
          continue;
        }
        throw ProtocolError("unexpected message while rolling back workers");
      }
    }
  }

  Result read_result(uint32_t request_id) {
    UniqueFd& last = fds_.back();
    while (true) {
      const Message msg = recv_message(last.get());
      if (msg.type == MsgType::ResultToken) {
        if (msg.request_id != request_id) {
          throw ProtocolError("result request id mismatch");
        }
        const ResultToken token = decode_result_token(msg.payload);
        return Result{token.pos, token.token};
      }
      if (msg.type == MsgType::ResultLogits) {
        if (msg.request_id != request_id) {
          throw ProtocolError("result request id mismatch");
        }
        const ResultLogits logits = decode_result_logits(msg.payload);
        return Result{logits.pos, argmax(logits.logits)};
      }
      if (msg.type == MsgType::Error) {
        throw std::runtime_error(decode_error(msg.payload).message);
      }
      if (msg.type == MsgType::Ping) {
        send_simple(last.get(), MsgType::Pong, msg.request_id);
        continue;
      }
      throw ProtocolError(std::string("unexpected message from last worker: ") +
                          msg_type_name(msg.type));
    }
  }

  static int argmax(const std::vector<float>& logits) {
    float best = -INFINITY;
    int best_id = 0;
    for (std::size_t id = 0; id < logits.size(); ++id) {
      if (!std::isfinite(logits[id])) throw runtime_error("non-finite logit");
      if (logits[id] > best) {
        best = logits[id];
        best_id = static_cast<int>(id);
      }
    }
    return best_id;
  }

  std::vector<UniqueFd> fds_;
  std::vector<ShardInfo> info_;
  int layers_ = 0;
  int vocab_ = 0;
  int max_pos_ = 0;
  int threads_ = 1;
  int max_pos_cap_ = 0;
  int prefill_chunk_ = 0;
};

void print_chunks(const std::vector<int>& output) {
  for (int t : output) std::cout << "CHUNK " << t << "\n";
  std::cout << std::flush;
}

void run_serve(Cluster& cluster, const std::string& name, CpuModel* draft) {
  std::cout << "READY {"
            << "\"backend\":\"distributed\","
            << "\"kernel\":\"remote\","
            << "\"mode\":\"" << (draft ? "speculative" : "greedy") << "\","
            << "\"name\":\"" << name << "\","
            << "\"version\":\"" << littlebit::common::version() << "\","
            << "\"max_context\":" << cluster.max_pos() << ","
            << "\"vocab\":" << cluster.vocab() << ","
            << "\"layers\":" << cluster.layers() << ","
            << "\"threads\":" << cluster.threads()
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
    int id = 0;
    bool bad = false;
    while (iss >> id) {
      if (id < 0 || id >= cluster.vocab()) { bad = true; break; }
      prompt.push_back(id);
    }
    if (bad || prompt.empty() ||
        static_cast<int>(prompt.size()) >= cluster.max_pos()) {
      std::cout << "ERROR invalid prompt token count/range\n" << std::flush;
      continue;
    }

    try {
      const auto t0 = std::chrono::steady_clock::now();
      Stats stats;
      const std::vector<int> output = cluster.generate(
          prompt, max_tokens, &stats,
          [](int tok) { std::cout << "CHUNK " << tok << "\n" << std::flush; },
          draft);
      const auto t1 = std::chrono::steady_clock::now();

      const double total_ms =
          std::chrono::duration<double, std::milli>(t1 - t0).count();
      const double prompt_tok_s =
          stats.prompt_eval_ms > 0.0
              ? 1000.0 * stats.prompt_tokens / stats.prompt_eval_ms
              : 0.0;
      const int decoded =
          std::max(0, stats.completion_tokens - (output.empty() ? 0 : 1));
      const double decode_tok_s =
          stats.decode_ms > 0.0 ? 1000.0 * decoded / stats.decode_ms : 0.0;

      std::cout << std::fixed << std::setprecision(3);
      std::cout << "DONE {"
                << "\"prompt_tokens\":" << stats.prompt_tokens << ","
                << "\"completion_tokens\":" << stats.completion_tokens << ","
                << "\"prompt_eval_ms\":" << stats.prompt_eval_ms << ","
                << "\"prompt_tok_s\":" << prompt_tok_s << ","
                << "\"decode_ms\":" << stats.decode_ms << ","
                << "\"decode_tok_s\":" << decode_tok_s << ","
                << "\"draft_proposed\":" << stats.draft_proposed << ","
                << "\"draft_accepted\":" << stats.draft_accepted << ","
                << "\"draft_acceptance\":"
                << (stats.draft_proposed > 0
                        ? static_cast<double>(stats.draft_accepted) /
                              stats.draft_proposed
                        : 0.0)
                << ","
                << "\"target_only_fallbacks\":"
                << stats.target_only_fallbacks << ","
                << "\"draft_prefill_ms\":" << stats.draft_prefill_ms << ","
                << "\"draft_ms\":" << stats.draft_ms << ","
                << "\"verify_ms\":" << stats.verify_ms << ","
                << "\"total_ms\":" << total_ms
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
  std::string workers;
  std::string prompt_text;
  std::string draft_model_dir;
  std::string name = "coordinator";
  int gen = 1;
  int max_pos = 0;
  int draft_threads = 1;
  int prefill_chunk = 0;
  bool serve = false;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto value = [&]() -> std::string {
        if (++i >= argc) throw std::runtime_error("missing value for " + a);
        return argv[i];
      };
      if (a == "--workers") workers = value();
      else if (a == "--prompt") prompt_text = value();
      else if (a == "--gen") gen = std::stoi(value());
      else if (a == "--max-pos") {
        max_pos = std::stoi(value());
        if (max_pos <= 0) {
          throw std::invalid_argument("--max-pos must be positive");
        }
      }
      else if (a == "--draft-model-dir") draft_model_dir = value();
      else if (a == "--draft-threads") draft_threads = std::stoi(value());
      else if (a == "--prefill-chunk") {
        prefill_chunk = std::stoi(value());
        if (prefill_chunk < 0) {
          throw std::invalid_argument("--prefill-chunk must be nonnegative");
        }
      }
      else if (a == "--name") name = value();
      else if (a == "--serve") serve = true;
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else throw std::runtime_error("unknown arg: " + a);
    }
    if (workers.empty() || (!serve && prompt_text.empty())) {
      usage();
      return 2;
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    usage();
    return 2;
  }

  Cluster cluster;
  try {
    if (max_pos > 0) cluster.set_max_pos_cap(max_pos);
    cluster.set_prefill_chunk(prefill_chunk);
    std::vector<HostPort> endpoints;
    std::stringstream ss(workers);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (!item.empty()) endpoints.push_back(parse_host_port(item));
    }
    cluster.connect(endpoints, name);

    std::unique_ptr<CpuModel> draft;
    if (!draft_model_dir.empty()) {
      if (draft_threads <= 0) {
        throw std::invalid_argument("--draft-threads must be positive");
      }
      draft = std::make_unique<CpuModel>(
          qwen2_5_coder_0_5b(cluster.max_pos()), draft_model_dir, draft_threads);
    }

    if (serve) {
      run_serve(cluster, name, draft.get());
      cluster.shutdown_all();
      return 0;
    }

    const std::vector<int> prompt = parse_ids(prompt_text);
    if (prompt.empty()) throw std::runtime_error("empty --prompt");
    Stats stats;
    const std::vector<int> output =
        cluster.generate(prompt, gen, &stats, {}, draft.get());

    const int decoded =
        std::max(0, stats.completion_tokens - (output.empty() ? 0 : 1));
    std::cerr << "prefill_ms " << stats.prompt_eval_ms << "\n";
    std::cerr << "completion_tokens " << stats.completion_tokens << "\n";
    if (stats.decode_ms > 0.0) {
      std::cerr << "decode_ms_total " << stats.decode_ms << "\n";
      std::cerr << "decode_tok_per_s "
                << (1000.0 * decoded / stats.decode_ms) << "\n";
    }
    if (draft != nullptr) {
      std::cerr << "draft_proposed " << stats.draft_proposed << "\n";
      std::cerr << "draft_accepted " << stats.draft_accepted << "\n";
      std::cerr << "draft_acceptance "
                << (stats.draft_proposed > 0
                        ? static_cast<double>(stats.draft_accepted) /
                              stats.draft_proposed
                        : 0.0)
                << "\n";
      std::cerr << "draft_prefill_ms " << stats.draft_prefill_ms << "\n";
      std::cerr << "draft_ms " << stats.draft_ms << "\n";
      std::cerr << "verify_ms " << stats.verify_ms << "\n";
    }
    std::cout << "seq";
    for (int t : output) std::cout << " " << t;
    std::cout << "\n";

    cluster.shutdown_all();
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    try { cluster.shutdown_all(); } catch (...) {}
    return 1;
  }
  return 0;
}
