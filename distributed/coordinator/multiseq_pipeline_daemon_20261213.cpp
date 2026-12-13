// Persistent JSON-lines stdin/stdout daemon wrapping the verified depth-2
// continuous-batching pipeline scheduler (SRPF prefill + anti-starvation +
// reverse-order worker shutdown + mid-prefill/mid-decode cancellation).
// Leaves multiseq_scheduler_20261213.cpp and multiseq_pipeline_scheduler_20261213.cpp
// untouched.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

#include "backends/arm_cpu/multiseq_step_20261213.h"
#include "common/distributed/multiseq_protocol_20261213.h"
#include "common/distributed/socket.h"

namespace {

using namespace littlebit::distributed;
namespace ms = littlebit::distributed::multiseq;
using littlebit::cpu::SeqTokenRef;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

void usage() {
  std::cerr
      << "usage: multiseq-pipeline-daemon --replica H0:P0[,H1:P1,...] [options]\n"
      << "  --replica SPEC           comma-separated stage control endpoints "
         "(repeatable)\n"
      << "  --prefill-chunk N        max prompt tokens per slot per step "
         "(default 16)\n"
      << "  --max-batch-tokens M     max total tokens per microbatch step "
         "(default 16)\n"
      << "  --max-active-slots S     cap concurrent slots per replica (0=worker "
         "max)\n"
      << "  --pipeline-depth D       microbatches in flight per replica: 1 or 2 "
         "(default 2)\n"
      << "  --max-queue Q            max queued requests before 429 overload "
         "(default 32)\n"
      << "  --policy fifo|sjf        admission policy (default fifo)\n";
}

std::string json_escape(const std::string& s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x",
                        static_cast<unsigned char>(c));
          out += buf;
        } else {
          out.push_back(c);
        }
    }
  }
  return out;
}

std::vector<std::string> split_csv(const std::string& s) {
  std::vector<std::string> parts;
  std::stringstream ss(s);
  std::string tok;
  while (std::getline(ss, tok, ',')) {
    if (!tok.empty()) parts.push_back(tok);
  }
  return parts;
}

// Minimal line-protocol parser for daemon stdin commands:
//   SUBMIT <req_id> <max_tokens> <eos_csv> <tok0,tok1,...>
//   CANCEL <req_id>
//   STATS
//   SHUTDOWN
// Using a whitespace/CSV command protocol on stdin avoids pulling in a JSON
// parser in C++ while emitting strict JSON-lines on stdout.

struct RequestItem {
  std::string req_id;
  double arrive_ms = 0.0;
  int max_tokens = 32;
  std::vector<int> eos_tokens;
  std::vector<int> prompt;
};

class ReplicaClient {
 public:
  ReplicaClient(int id, const std::vector<std::string>& endpoints)
      : id_(id), endpoints_(endpoints) {}

  void connect() {
    if (endpoints_.empty()) throw std::invalid_argument("empty replica");
    fds_.reserve(endpoints_.size());
    infos_.reserve(endpoints_.size());
    for (const std::string& ep : endpoints_) {
      HostPort hp = parse_host_port(ep);
      UniqueFd fd(connect_tcp(hp.host, hp.port, 60, 250));
      ms::send_simple(fd.get(), ms::MsgType::Hello, ++req_seq_);
      ms::Message ack = ms::recv_message(fd.get());
      if (ack.type != ms::MsgType::HelloAck) {
        throw ProtocolError("expected HelloAck from worker " + ep);
      }
      infos_.push_back(ms::decode_shard_info(ack.payload));
      fds_.push_back(std::move(fd));
    }
    if (!infos_.front().owns_embed || !infos_.back().owns_head) {
      throw std::runtime_error("replica must start with embed and end with head");
    }
    max_slots_ = static_cast<int>(infos_.front().max_slots);
    max_pos_ = static_cast<int>(infos_.front().max_pos);
    vocab_ = static_cast<int>(infos_.front().vocab);
    for (const auto& info : infos_) {
      max_slots_ = std::min(max_slots_, static_cast<int>(info.max_slots));
      max_pos_ = std::min(max_pos_, static_cast<int>(info.max_pos));
    }
  }

  int id() const { return id_; }
  int max_slots() const { return max_slots_; }
  int max_pos() const { return max_pos_; }
  int vocab() const { return vocab_; }

  int alloc_slot() {
    int slot = -1;
    for (size_t i = 0; i < fds_.size(); ++i) {
      ms::send_simple(fds_[i].get(), ms::MsgType::AllocSlot, ++req_seq_);
      ms::Message ack = recv_control_ack(i, ms::MsgType::AllocSlotAck);
      const int s = ms::decode_slot_id(ack.payload).slot;
      if (i == 0) {
        slot = s;
      } else if (s != slot) {
        throw std::runtime_error("slot mismatch across replica stages");
      }
    }
    return slot;
  }

  void free_slot(int slot) {
    for (size_t i = 0; i < fds_.size(); ++i) {
      ms::send_message(
          fds_[i].get(),
          ms::make_message(ms::MsgType::FreeSlot, ++req_seq_,
                           ms::encode_slot_id({slot})));
      (void)recv_control_ack(i, ms::MsgType::Ack);
    }
  }

  uint32_t send_forward_batch(const std::vector<int>& tokens,
                              const std::vector<SeqTokenRef>& refs,
                              const std::vector<uint32_t>& head_rows) {
    ms::ForwardTokensBatchMsg msg;
    msg.tokens.assign(tokens.begin(), tokens.end());
    msg.refs = refs;
    msg.head_rows = head_rows;
    const uint32_t rid = ++req_seq_;
    ms::send_message(
        fds_.front().get(),
        ms::make_message(ms::MsgType::ForwardTokensBatch, rid,
                         ms::encode_forward_tokens_batch(msg)));
    return rid;
  }

  std::pair<uint32_t, std::vector<int>> recv_forward_result() {
    ms::Message res;
    if (!pending_results_.empty()) {
      res = std::move(pending_results_.front());
      pending_results_.pop_front();
    } else {
      res = ms::recv_message(fds_.back().get());
    }
    if (res.type == ms::MsgType::Error) {
      throw std::runtime_error("ForwardTokensBatch error: " +
                               decode_error(res.payload).message);
    }
    if (res.type != ms::MsgType::ResultTokensBatch) {
      throw ProtocolError("expected ResultTokensBatch");
    }
    auto decoded = ms::decode_result_tokens_batch(res.payload);
    return {res.request_id,
            std::vector<int>(decoded.tokens.begin(), decoded.tokens.end())};
  }

  void shutdown() {
    for (int i = static_cast<int>(fds_.size()) - 1; i >= 0; --i) {
      if (!fds_[i].valid()) continue;
      try {
        ms::send_simple(fds_[i].get(), ms::MsgType::Shutdown, ++req_seq_);
        (void)ms::recv_message(fds_[i].get());
      } catch (...) {
      }
      fds_[i].reset();
    }
  }

 private:
  ms::Message recv_control_ack(size_t stage_idx, ms::MsgType expected) {
    while (true) {
      ms::Message msg = ms::recv_message(fds_[stage_idx].get());
      if (msg.type == ms::MsgType::Error) {
        throw std::runtime_error("worker control error: " +
                                 decode_error(msg.payload).message);
      }
      if (stage_idx == fds_.size() - 1 &&
          msg.type == ms::MsgType::ResultTokensBatch) {
        pending_results_.push_back(std::move(msg));
        continue;
      }
      if (msg.type != expected) {
        throw ProtocolError("unexpected control ack type");
      }
      return msg;
    }
  }

  int id_ = 0;
  std::vector<std::string> endpoints_;
  std::vector<UniqueFd> fds_;
  std::vector<ms::MultiSeqShardInfo> infos_;
  std::deque<ms::Message> pending_results_;
  int max_slots_ = 1;
  int max_pos_ = 512;
  int vocab_ = 152064;
  uint32_t req_seq_ = 0;
};

struct ActiveSlot {
  RequestItem req;
  int slot = -1;
  int pos = 0;
  int prefill_idx = 0;
  int skipped_prefill_steps = 0;
  int pending_decode_tok = -1;
  double admit_ms = 0.0;
  double prefill_start_ms = -1.0;
  double prefill_done_ms = -1.0;
  double first_tok_ms = -1.0;
  double last_tok_ms = -1.0;
  std::vector<int> generated;
};

struct Lane {
  int lane_id = 0;
  int slot_cap = 1;
  bool in_flight = false;
  uint32_t inflight_req_id = 0;
  std::vector<ActiveSlot> active;
  std::vector<size_t> head_active_idx;
  std::vector<std::pair<size_t, int>> prefill_allocs;
};

struct SharedState {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<RequestItem> queue;
  std::unordered_set<std::string> cancelled_ids;
  bool shutting_down = false;
  bool sjf = false;
  int max_queue = 32;

  std::atomic<int> active_count{0};
  std::atomic<int64_t> total_completed{0};
  std::atomic<int64_t> total_cancelled{0};
  std::atomic<int64_t> total_errors{0};
  std::atomic<int64_t> total_gen_tokens{0};

  std::mutex out_mu;
  void emit_json(const std::string& line) {
    std::lock_guard<std::mutex> lk(out_mu);
    std::fwrite(line.data(), 1, line.size(), stdout);
    std::fputc('\n', stdout);
    std::fflush(stdout);
  }

  bool is_cancelled(const std::string& req_id) {
    std::lock_guard<std::mutex> lk(mu);
    return cancelled_ids.count(req_id) > 0;
  }

  void clear_cancelled(const std::string& req_id) {
    std::lock_guard<std::mutex> lk(mu);
    cancelled_ids.erase(req_id);
  }

  bool submit(RequestItem item, std::string& err_out) {
    {
      std::lock_guard<std::mutex> lk(mu);
      if (shutting_down) {
        err_out = "daemon is shutting down";
        return false;
      }
      if (static_cast<int>(queue.size()) >= max_queue) {
        err_out = "queue_full";
        return false;
      }
      queue.push_back(std::move(item));
    }
    cv.notify_one();
    return true;
  }

  // Returns true if removed directly from the waiting queue.
  bool cancel(const std::string& req_id, RequestItem& removed_item) {
    std::lock_guard<std::mutex> lk(mu);
    for (size_t i = 0; i < queue.size(); ++i) {
      if (queue[i].req_id == req_id) {
        removed_item = std::move(queue[i]);
        queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(i));
        return true;
      }
    }
    cancelled_ids.insert(req_id);
    return false;
  }

  void request_shutdown() {
    {
      std::lock_guard<std::mutex> lk(mu);
      shutting_down = true;
    }
    cv.notify_all();
  }

  size_t queued_count() {
    std::lock_guard<std::mutex> lk(mu);
    return queue.size();
  }

  bool try_pop(RequestItem& out) {
    std::lock_guard<std::mutex> lk(mu);
    if (queue.empty()) return false;
    size_t idx = 0;
    if (sjf) {
      for (size_t i = 1; i < queue.size(); ++i) {
        if (queue[i].prompt.size() < queue[idx].prompt.size()) idx = i;
      }
    }
    out = std::move(queue[idx]);
    queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(idx));
    return true;
  }

  bool wait_pop(RequestItem& out) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return !queue.empty() || shutting_down; });
    if (queue.empty()) return false;
    size_t idx = 0;
    if (sjf) {
      for (size_t i = 1; i < queue.size(); ++i) {
        if (queue[i].prompt.size() < queue[idx].prompt.size()) idx = i;
      }
    }
    out = std::move(queue[idx]);
    queue.erase(queue.begin() + static_cast<std::ptrdiff_t>(idx));
    return true;
  }
};

std::string format_int_array(const std::vector<int>& v) {
  std::string out = "[";
  for (size_t i = 0; i < v.size(); ++i) {
    if (i > 0) out.push_back(',');
    out += std::to_string(v[i]);
  }
  out.push_back(']');
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::vector<std::string>> replica_specs;
  int prefill_chunk = 16;
  int max_batch_tokens = 16;
  int max_active_slots_cap = 0;
  int pipeline_depth = 2;
  int max_queue = 32;
  std::string policy = "fifo";

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string("missing value for ") + flag);
      }
      return argv[++i];
    };
    if (a == "--replica") {
      replica_specs.push_back(split_csv(need("--replica")));
    } else if (a == "--prefill-chunk") {
      prefill_chunk = std::stoi(need("--prefill-chunk"));
    } else if (a == "--max-batch-tokens") {
      max_batch_tokens = std::stoi(need("--max-batch-tokens"));
    } else if (a == "--max-active-slots") {
      max_active_slots_cap = std::stoi(need("--max-active-slots"));
    } else if (a == "--pipeline-depth") {
      pipeline_depth = std::stoi(need("--pipeline-depth"));
    } else if (a == "--max-queue") {
      max_queue = std::stoi(need("--max-queue"));
    } else if (a == "--policy") {
      policy = need("--policy");
    } else if (a == "--help" || a == "-h") {
      usage();
      return 0;
    } else {
      std::cerr << "unknown argument: " << a << "\n";
      usage();
      return 2;
    }
  }

  try {
    if (replica_specs.empty()) {
      usage();
      return 2;
    }
    if (prefill_chunk <= 0 || max_batch_tokens <= 0 || max_queue <= 0 ||
        (pipeline_depth != 1 && pipeline_depth != 2)) {
      throw std::invalid_argument("invalid daemon parameters");
    }

    std::vector<std::unique_ptr<ReplicaClient>> replicas;
    for (size_t i = 0; i < replica_specs.size(); ++i) {
      auto rc = std::make_unique<ReplicaClient>(static_cast<int>(i),
                                                replica_specs[i]);
      rc->connect();
      replicas.push_back(std::move(rc));
    }

    const int max_pos = replicas.front()->max_pos();
    const int vocab = replicas.front()->vocab();
    const int slots_per_rep =
        (max_active_slots_cap > 0)
            ? std::min(max_active_slots_cap, replicas.front()->max_slots())
            : replicas.front()->max_slots();

    SharedState state;
    state.sjf = (policy == "sjf");
    state.max_queue = max_queue;
    const Clock::time_point t0 = Clock::now();

    // Emit ready event.
    {
      std::ostringstream oss;
      oss << "{\"event\":\"ready\",\"replicas\":" << replicas.size()
          << ",\"max_slots_per_replica\":" << slots_per_rep
          << ",\"pipeline_depth\":" << pipeline_depth
          << ",\"prefill_chunk\":" << prefill_chunk
          << ",\"max_batch_tokens\":" << max_batch_tokens
          << ",\"max_queue\":" << max_queue << ",\"max_pos\":" << max_pos
          << ",\"vocab\":" << vocab << "}";
      state.emit_json(oss.str());
    }

    // Spawn one scheduler loop thread per replica.
    std::vector<std::thread> workers;
    for (auto& rep_ptr : replicas) {
      workers.emplace_back([&, rep = rep_ptr.get()] {
        const int total_slot_cap =
            (max_active_slots_cap > 0)
                ? std::min(max_active_slots_cap, rep->max_slots())
                : rep->max_slots();
        const int eff_depth = std::min(pipeline_depth, total_slot_cap);

        std::vector<Lane> lanes(static_cast<size_t>(eff_depth));
        for (int d = 0; d < eff_depth; ++d) {
          lanes[static_cast<size_t>(d)].lane_id = d;
          lanes[static_cast<size_t>(d)].slot_cap =
              total_slot_cap / eff_depth +
              (d < (total_slot_cap % eff_depth) ? 1 : 0);
        }

        std::deque<int> inflight_lanes;

        auto drop_cancelled_in_lane = [&](Lane& lane) {
          std::vector<ActiveSlot> keep;
          for (ActiveSlot& as : lane.active) {
            if (state.is_cancelled(as.req.req_id)) {
              const char* phase =
                  (as.prefill_idx < static_cast<int>(as.req.prompt.size()))
                      ? "prefill"
                      : "decode";
              const double now = elapsed_ms(t0);
              rep->free_slot(as.slot);
              state.active_count.fetch_sub(1);
              state.total_cancelled.fetch_add(1);
              state.clear_cancelled(as.req.req_id);
              std::ostringstream oss;
              oss << "{\"event\":\"cancelled\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"phase\":\"" << phase
                  << "\",\"prompt_tokens\":" << as.req.prompt.size()
                  << ",\"completion_tokens\":" << as.generated.size()
                  << ",\"ts_ms\":" << now << "}";
              state.emit_json(oss.str());
            } else {
              keep.push_back(std::move(as));
            }
          }
          lane.active = std::move(keep);
        };

        auto admit_for_lane = [&](Lane& lane, bool block_if_empty) {
          while (static_cast<int>(lane.active.size()) < lane.slot_cap) {
            RequestItem next;
            if (block_if_empty && lane.active.empty()) {
              if (!state.wait_pop(next)) break;
            } else {
              if (!state.try_pop(next)) break;
            }
            if (state.is_cancelled(next.req_id)) {
              state.total_cancelled.fetch_add(1);
              state.clear_cancelled(next.req_id);
              std::ostringstream oss;
              oss << "{\"event\":\"cancelled\",\"req_id\":\""
                  << json_escape(next.req_id)
                  << "\",\"phase\":\"queued\",\"prompt_tokens\":"
                  << next.prompt.size() << ",\"completion_tokens\":0,\"ts_ms\":"
                  << elapsed_ms(t0) << "}";
              state.emit_json(oss.str());
              continue;
            }
            const int slot = rep->alloc_slot();
            if (slot < 0) {
              std::string dummy;
              state.submit(std::move(next), dummy);
              break;
            }
            ActiveSlot as;
            as.admit_ms = elapsed_ms(t0);
            as.req = std::move(next);
            as.slot = slot;
            state.active_count.fetch_add(1);
            {
              std::ostringstream oss;
              oss << "{\"event\":\"admit\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"replica\":" << rep->id()
                  << ",\"lane\":" << lane.lane_id << ",\"slot\":" << as.slot
                  << ",\"admit_ms\":" << as.admit_ms
                  << ",\"queue_ms\":" << (as.admit_ms - as.req.arrive_ms) << "}";
              state.emit_json(oss.str());
            }
            lane.active.push_back(std::move(as));
          }
        };

        auto dispatch_lane = [&](Lane& lane) {
          std::vector<int> batch_tokens;
          std::vector<SeqTokenRef> batch_refs;
          std::vector<uint32_t> head_rows;
          lane.head_active_idx.clear();
          lane.prefill_allocs.clear();

          int budget = max_batch_tokens;
          // Pass 1: decode tokens.
          for (size_t ai = 0; ai < lane.active.size(); ++ai) {
            ActiveSlot& as = lane.active[ai];
            if (as.prefill_idx >= static_cast<int>(as.req.prompt.size())) {
              batch_tokens.push_back(as.pending_decode_tok);
              batch_refs.push_back({as.slot, as.pos});
              as.pos += 1;
              head_rows.push_back(
                  static_cast<uint32_t>(batch_tokens.size() - 1));
              lane.head_active_idx.push_back(ai);
              budget = std::max(0, budget - 1);
            }
          }

          // Pass 2: SRPF chunked prefill with anti-starvation aging.
          constexpr int kStarveThreshold = 4;
          std::vector<size_t> prefill_order;
          for (size_t ai = 0; ai < lane.active.size(); ++ai) {
            if (lane.active[ai].prefill_idx <
                static_cast<int>(lane.active[ai].req.prompt.size())) {
              prefill_order.push_back(ai);
            }
          }
          std::sort(prefill_order.begin(), prefill_order.end(),
                    [&](size_t a, size_t b) {
                      const ActiveSlot& sa = lane.active[a];
                      const ActiveSlot& sb = lane.active[b];
                      const bool a_starved =
                          sa.skipped_prefill_steps >= kStarveThreshold;
                      const bool b_starved =
                          sb.skipped_prefill_steps >= kStarveThreshold;
                      if (a_starved != b_starved) return a_starved;
                      const int rem_a =
                          static_cast<int>(sa.req.prompt.size()) - sa.prefill_idx;
                      const int rem_b =
                          static_cast<int>(sb.req.prompt.size()) - sb.prefill_idx;
                      if (rem_a != rem_b) return rem_a < rem_b;
                      return sa.admit_ms < sb.admit_ms;
                    });

          const double dispatch_ms = elapsed_ms(t0);
          for (size_t ai : prefill_order) {
            ActiveSlot& as = lane.active[ai];
            if (budget <= 0 && !batch_tokens.empty()) {
              as.skipped_prefill_steps += 1;
              continue;
            }
            if (as.prefill_start_ms < 0.0) {
              as.prefill_start_ms = dispatch_ms;
              std::ostringstream oss;
              oss << "{\"event\":\"prefill_start\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"ts_ms\":" << dispatch_ms
                  << "}";
              state.emit_json(oss.str());
            }
            const int rem =
                static_cast<int>(as.req.prompt.size()) - as.prefill_idx;
            const int allow = (budget > 0) ? std::min(prefill_chunk, budget)
                                           : prefill_chunk;
            const int take = std::min(rem, allow);
            for (int k = 0; k < take; ++k) {
              batch_tokens.push_back(
                  as.req.prompt[static_cast<size_t>(as.prefill_idx + k)]);
              batch_refs.push_back({as.slot, as.pos});
              as.pos += 1;
            }
            as.prefill_idx += take;
            as.skipped_prefill_steps = 0;
            budget = std::max(0, budget - take);
            lane.prefill_allocs.push_back({ai, take});
            if (as.prefill_idx == static_cast<int>(as.req.prompt.size())) {
              head_rows.push_back(
                  static_cast<uint32_t>(batch_tokens.size() - 1));
              lane.head_active_idx.push_back(ai);
            }
          }

          lane.inflight_req_id =
              rep->send_forward_batch(batch_tokens, batch_refs, head_rows);
          lane.in_flight = true;
          inflight_lanes.push_back(lane.lane_id);
        };

        auto complete_oldest_inflight = [&]() {
          const int lid = inflight_lanes.front();
          inflight_lanes.pop_front();
          Lane& lane = lanes[static_cast<size_t>(lid)];
          auto [rid, next_toks] = rep->recv_forward_result();
          const double step_done_ms = elapsed_ms(t0);
          lane.in_flight = false;

          if (rid != lane.inflight_req_id) {
            throw std::runtime_error("out-of-order pipeline response");
          }
          if (next_toks.size() != lane.head_active_idx.size()) {
            throw std::runtime_error("ResultTokensBatch size mismatch");
          }

          for (const auto& pa : lane.prefill_allocs) {
            ActiveSlot& as = lane.active[pa.first];
            if (as.prefill_idx == static_cast<int>(as.req.prompt.size()) &&
                as.prefill_done_ms < 0.0) {
              as.prefill_done_ms = step_done_ms;
              std::ostringstream oss;
              oss << "{\"event\":\"prefill_done\",\"req_id\":\""
                  << json_escape(as.req.req_id)
                  << "\",\"ts_ms\":" << step_done_ms << "}";
              state.emit_json(oss.str());
            }
          }

          for (size_t k = 0; k < next_toks.size(); ++k) {
            ActiveSlot& as = lane.active[lane.head_active_idx[k]];
            const int tok = next_toks[k];
            if (as.generated.empty()) as.first_tok_ms = step_done_ms;
            as.last_tok_ms = step_done_ms;
            as.generated.push_back(tok);
            as.pending_decode_tok = tok;
            state.total_gen_tokens.fetch_add(1);

            if (!state.is_cancelled(as.req.req_id)) {
              std::ostringstream oss;
              oss << "{\"event\":\"token\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"token\":" << tok
                  << ",\"index\":" << (as.generated.size() - 1)
                  << ",\"ts_ms\":" << step_done_ms << "}";
              state.emit_json(oss.str());
            }
          }

          std::vector<ActiveSlot> keep;
          for (ActiveSlot& as : lane.active) {
            if (state.is_cancelled(as.req.req_id)) {
              const char* phase =
                  (as.prefill_idx < static_cast<int>(as.req.prompt.size()))
                      ? "prefill"
                      : "decode";
              rep->free_slot(as.slot);
              state.active_count.fetch_sub(1);
              state.total_cancelled.fetch_add(1);
              state.clear_cancelled(as.req.req_id);
              std::ostringstream oss;
              oss << "{\"event\":\"cancelled\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"phase\":\"" << phase
                  << "\",\"prompt_tokens\":" << as.req.prompt.size()
                  << ",\"completion_tokens\":" << as.generated.size()
                  << ",\"ts_ms\":" << step_done_ms << "}";
              state.emit_json(oss.str());
              continue;
            }
            const bool hit_eos =
                (!as.generated.empty() &&
                 std::find(as.req.eos_tokens.begin(), as.req.eos_tokens.end(),
                           as.generated.back()) != as.req.eos_tokens.end());
            const bool hit_len =
                (static_cast<int>(as.generated.size()) >= as.req.max_tokens);
            const bool hit_ctx = (as.pos >= max_pos);
            if (hit_eos || hit_len || hit_ctx) {
              const char* reason = hit_eos ? "stop" : "length";
              const double queue_ms = as.admit_ms - as.req.arrive_ms;
              const double ttft_ms = as.first_tok_ms - as.req.arrive_ms;
              const double complete_ms = as.last_tok_ms - as.req.arrive_ms;
              const double tpot_ms =
                  (as.generated.size() > 1)
                      ? (as.last_tok_ms - as.first_tok_ms) /
                            static_cast<double>(as.generated.size() - 1)
                      : 0.0;
              rep->free_slot(as.slot);
              state.active_count.fetch_sub(1);
              state.total_completed.fetch_add(1);
              std::ostringstream oss;
              oss << "{\"event\":\"done\",\"req_id\":\""
                  << json_escape(as.req.req_id) << "\",\"finish_reason\":\""
                  << reason << "\",\"replica\":" << rep->id()
                  << ",\"slot\":" << as.slot
                  << ",\"prompt_tokens\":" << as.req.prompt.size()
                  << ",\"completion_tokens\":" << as.generated.size()
                  << ",\"arrive_ms\":" << as.req.arrive_ms
                  << ",\"admit_ms\":" << as.admit_ms
                  << ",\"queue_ms\":" << queue_ms
                  << ",\"prefill_start_ms\":" << as.prefill_start_ms
                  << ",\"prefill_done_ms\":" << as.prefill_done_ms
                  << ",\"ttft_ms\":" << ttft_ms << ",\"tpot_ms\":" << tpot_ms
                  << ",\"complete_ms\":" << complete_ms
                  << ",\"token_ids\":" << format_int_array(as.generated) << "}";
              state.emit_json(oss.str());
            } else {
              keep.push_back(std::move(as));
            }
          }
          lane.active = std::move(keep);
        };

        while (true) {
          for (int d = 0; d < eff_depth; ++d) {
            Lane& lane = lanes[static_cast<size_t>(d)];
            if (lane.in_flight) continue;
            drop_cancelled_in_lane(lane);
            bool any_work = !inflight_lanes.empty();
            for (const auto& l : lanes) {
              if (!l.active.empty()) any_work = true;
            }
            const bool can_block = !any_work && d == 0;
            admit_for_lane(lane, can_block);
            if (!lane.active.empty()) {
              dispatch_lane(lane);
            }
          }
          if (inflight_lanes.empty()) break;
          complete_oldest_inflight();
        }
      });
    }

    // Stdin command loop.
    std::string line;
    while (std::getline(std::cin, line)) {
      if (line.empty()) continue;
      std::istringstream iss(line);
      std::string cmd;
      iss >> cmd;
      if (cmd == "SUBMIT") {
        RequestItem item;
        std::string eos_csv, tok_csv;
        if (!(iss >> item.req_id >> item.max_tokens >> eos_csv >> tok_csv)) {
          state.total_errors.fetch_add(1);
          state.emit_json(
              "{\"event\":\"error\",\"req_id\":\"\",\"code\":\"bad_command\","
              "\"status\":400,\"message\":\"malformed SUBMIT\"}");
          continue;
        }
        item.arrive_ms = elapsed_ms(t0);
        if (eos_csv != "-") {
          for (const auto& s : split_csv(eos_csv)) {
            item.eos_tokens.push_back(std::stoi(s));
          }
        }
        for (const auto& s : split_csv(tok_csv)) {
          item.prompt.push_back(std::stoi(s));
        }
        bool bad_tok = item.prompt.empty() ||
                       static_cast<int>(item.prompt.size()) >= max_pos ||
                       item.max_tokens <= 0;
        for (int t : item.prompt) {
          if (t < 0 || t >= vocab) bad_tok = true;
        }
        if (bad_tok) {
          state.total_errors.fetch_add(1);
          std::ostringstream oss;
          oss << "{\"event\":\"error\",\"req_id\":\""
              << json_escape(item.req_id)
              << "\",\"code\":\"invalid_request\",\"status\":400,"
                 "\"message\":\"invalid prompt length, token id, or max_tokens\"}";
          state.emit_json(oss.str());
          continue;
        }
        const std::string saved_req_id = item.req_id;
        std::string err;
        if (!state.submit(std::move(item), err)) {
          state.total_errors.fetch_add(1);
          const int status = (err == "queue_full") ? 429 : 503;
          std::ostringstream oss;
          oss << "{\"event\":\"error\",\"req_id\":\""
              << json_escape(saved_req_id) << "\",\"code\":\"" << err
              << "\",\"status\":" << status << ",\"message\":\"" << err << "\"}";
          state.emit_json(oss.str());
        }
      } else if (cmd == "CANCEL") {
        std::string req_id;
        if (iss >> req_id) {
          RequestItem removed;
          if (state.cancel(req_id, removed)) {
            state.total_cancelled.fetch_add(1);
            std::ostringstream oss;
            oss << "{\"event\":\"cancelled\",\"req_id\":\""
                << json_escape(req_id)
                << "\",\"phase\":\"queued\",\"prompt_tokens\":"
                << removed.prompt.size()
                << ",\"completion_tokens\":0,\"ts_ms\":" << elapsed_ms(t0)
                << "}";
            state.emit_json(oss.str());
          }
        }
      } else if (cmd == "STATS") {
        std::ostringstream oss;
        oss << "{\"event\":\"stats\",\"active\":" << state.active_count.load()
            << ",\"queued\":" << state.queued_count()
            << ",\"total_completed\":" << state.total_completed.load()
            << ",\"total_cancelled\":" << state.total_cancelled.load()
            << ",\"total_errors\":" << state.total_errors.load()
            << ",\"total_gen_tokens\":" << state.total_gen_tokens.load()
            << ",\"uptime_s\":" << (elapsed_ms(t0) / 1000.0) << "}";
        state.emit_json(oss.str());
      } else if (cmd == "SHUTDOWN") {
        break;
      }
    }

    state.request_shutdown();
    for (auto& w : workers) w.join();
    for (auto& rep : replicas) rep->shutdown();
    state.emit_json("{\"event\":\"bye\"}");
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[multiseq-pipeline-daemon] fatal: " << e.what() << "\n";
    return 1;
  }
}
