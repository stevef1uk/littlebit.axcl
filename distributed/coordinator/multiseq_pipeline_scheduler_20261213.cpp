// Isolated Milestone 4B experiment: two-microbatch pipeline overlap across
// 0:14 and 14:28 stages, built on top of the SRPF continuous-batching
// scheduler. Preserves multiseq_scheduler_20261213.cpp untouched.
//
// Each replica maintains `pipeline_depth` (1 or 2) microbatch lanes with
// disjoint KV-cache slots. Up to `pipeline_depth` microbatches can be in
// flight simultaneously: while stage 1 executes microbatch A (layers 14:28 +
// LM head), stage 0 executes microbatch B (layers 0:14).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <iostream>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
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
      << "usage: multiseq-pipeline-scheduler --replica H0:P0[,H1:P1,...] "
         "--requests FILE [options]\n"
      << "  --replica SPEC           comma-separated stage control endpoints "
         "(repeatable)\n"
      << "  --requests FILE          workload file: req_id arrive_ms max_tokens "
         "eos tok0 tok1 ...\n"
      << "  --prefill-chunk N        max prompt tokens per slot per step "
         "(default 16)\n"
      << "  --max-batch-tokens M     max total tokens per microbatch step "
         "(default 16)\n"
      << "  --max-active-slots S     cap concurrent slots per replica (0=worker "
         "max)\n"
      << "  --pipeline-depth D       microbatches in flight per replica: 1 or 2 "
         "(default 1)\n"
      << "  --policy fifo|sjf        admission policy (default fifo)\n";
}

struct RequestItem {
  int id = 0;
  double arrive_ms = 0.0;
  int max_tokens = 16;
  int eos_token = -1;
  std::vector<int> prompt;
};

struct RequestResult {
  int id = 0;
  int replica_id = 0;
  int slot = 0;
  int prompt_len = 0;
  double arrive_ms = 0.0;
  double admit_ms = 0.0;
  double queue_ms = 0.0;
  double ttft_ms = 0.0;
  double tpot_ms = 0.0;
  double complete_ms = 0.0;
  std::vector<int> generated;
};

std::vector<RequestItem> load_requests(const std::string& path) {
  std::ifstream in(path);
  if (!in) throw std::runtime_error("cannot open requests file: " + path);
  std::vector<RequestItem> items;
  std::string line;
  while (std::getline(in, line)) {
    const size_t first = line.find_first_not_of(" \t\r\n");
    if (first == std::string::npos || line[first] == '#') continue;
    std::istringstream iss(line);
    RequestItem item;
    if (!(iss >> item.id >> item.arrive_ms >> item.max_tokens >>
          item.eos_token)) {
      throw std::runtime_error("malformed request line: " + line);
    }
    int tok = 0;
    while (iss >> tok) item.prompt.push_back(tok);
    if (item.prompt.empty() || item.max_tokens <= 0) {
      throw std::runtime_error("invalid request in file");
    }
    items.push_back(std::move(item));
  }
  return items;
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
    for (const auto& info : infos_) {
      max_slots_ = std::min(max_slots_, static_cast<int>(info.max_slots));
    }
  }

  int id() const { return id_; }
  int max_slots() const { return max_slots_; }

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

  // Asynchronous pipeline dispatch: sends ForwardTokensBatch to stage 0 and
  // returns immediately so a second microbatch can be dispatched while stage 1
  // executes the first.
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

  // Receives the next ResultTokensBatch from the last stage (in FIFO dispatch
  // order), returning its request_id and decoded token predictions.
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
  // On the last stage, an already-completed in-flight ResultTokensBatch may
  // arrive on the control socket ahead of a FreeSlot/AllocSlot Ack. Buffer any
  // ResultTokensBatch messages in FIFO order so control and data never collide.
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
  uint32_t req_seq_ = 0;
};

struct SharedQueue {
  std::mutex mu;
  std::condition_variable cv;
  std::vector<RequestItem> ready;
  bool all_arrived = false;
  bool sjf = false;

  void push(RequestItem item) {
    {
      std::lock_guard<std::mutex> lk(mu);
      ready.push_back(std::move(item));
    }
    cv.notify_all();
  }

  void mark_done() {
    {
      std::lock_guard<std::mutex> lk(mu);
      all_arrived = true;
    }
    cv.notify_all();
  }

  bool try_pop(RequestItem& out) {
    std::lock_guard<std::mutex> lk(mu);
    if (ready.empty()) return false;
    size_t idx = 0;
    if (sjf) {
      for (size_t i = 1; i < ready.size(); ++i) {
        if (ready[i].prompt.size() < ready[idx].prompt.size()) idx = i;
      }
    }
    out = std::move(ready[idx]);
    ready.erase(ready.begin() + static_cast<std::ptrdiff_t>(idx));
    return true;
  }

  bool wait_pop(RequestItem& out) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&] { return !ready.empty() || all_arrived; });
    if (ready.empty()) return false;
    size_t idx = 0;
    if (sjf) {
      for (size_t i = 1; i < ready.size(); ++i) {
        if (ready[i].prompt.size() < ready[idx].prompt.size()) idx = i;
      }
    }
    out = std::move(ready[idx]);
    ready.erase(ready.begin() + static_cast<std::ptrdiff_t>(idx));
    return true;
  }
};

struct ActiveSlot {
  RequestItem req;
  int slot = -1;
  int pos = 0;
  int prefill_idx = 0;
  int skipped_prefill_steps = 0;
  int pending_decode_tok = -1;
  double actual_arrive_ms = 0.0;
  double admit_ms = 0.0;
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

double percentile(std::vector<double> vals, double p) {
  if (vals.empty()) return 0.0;
  std::sort(vals.begin(), vals.end());
  const double idx = p * static_cast<double>(vals.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(idx));
  const size_t hi = static_cast<size_t>(std::ceil(idx));
  const double frac = idx - static_cast<double>(lo);
  return vals[lo] * (1.0 - frac) + vals[hi] * frac;
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::vector<std::string>> replica_specs;
  std::string requests_path;
  int prefill_chunk = 16;
  int max_batch_tokens = 16;
  int max_active_slots_cap = 0;
  int pipeline_depth = 1;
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
    } else if (a == "--requests") {
      requests_path = need("--requests");
    } else if (a == "--prefill-chunk") {
      prefill_chunk = std::stoi(need("--prefill-chunk"));
    } else if (a == "--max-batch-tokens") {
      max_batch_tokens = std::stoi(need("--max-batch-tokens"));
    } else if (a == "--max-active-slots") {
      max_active_slots_cap = std::stoi(need("--max-active-slots"));
    } else if (a == "--pipeline-depth") {
      pipeline_depth = std::stoi(need("--pipeline-depth"));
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
    if (replica_specs.empty() || requests_path.empty()) {
      usage();
      return 2;
    }
    if (prefill_chunk <= 0 || max_batch_tokens <= 0 ||
        (pipeline_depth != 1 && pipeline_depth != 2)) {
      throw std::invalid_argument("invalid scheduler parameters");
    }

    auto requests = load_requests(requests_path);
    std::sort(requests.begin(), requests.end(),
              [](const RequestItem& a, const RequestItem& b) {
                return a.arrive_ms < b.arrive_ms;
              });

    std::vector<std::unique_ptr<ReplicaClient>> replicas;
    for (size_t i = 0; i < replica_specs.size(); ++i) {
      auto rc = std::make_unique<ReplicaClient>(static_cast<int>(i),
                                                replica_specs[i]);
      rc->connect();
      replicas.push_back(std::move(rc));
    }

    SharedQueue queue;
    queue.sjf = (policy == "sjf");

    std::mutex res_mu;
    std::vector<RequestResult> results;
    int total_steps = 0;

    const Clock::time_point t0 = Clock::now();

    std::thread feeder([&] {
      for (auto& req : requests) {
        const auto target =
            t0 + std::chrono::duration_cast<Clock::duration>(
                     std::chrono::duration<double, std::milli>(req.arrive_ms));
        if (target > Clock::now()) std::this_thread::sleep_until(target);
        req.arrive_ms = elapsed_ms(t0);
        queue.push(std::move(req));
      }
      queue.mark_done();
    });

    std::vector<std::thread> workers;
    for (auto& rep_ptr : replicas) {
      workers.emplace_back([&, rep = rep_ptr.get()] {
        const int total_slot_cap =
            (max_active_slots_cap > 0)
                ? std::min(max_active_slots_cap, rep->max_slots())
                : rep->max_slots();
        const int eff_depth = std::min(pipeline_depth, total_slot_cap);

        // Partition total_slot_cap evenly across `eff_depth` lanes so each
        // lane owns disjoint KV-cache slots.
        std::vector<Lane> lanes(static_cast<size_t>(eff_depth));
        for (int d = 0; d < eff_depth; ++d) {
          lanes[static_cast<size_t>(d)].lane_id = d;
          lanes[static_cast<size_t>(d)].slot_cap =
              total_slot_cap / eff_depth +
              (d < (total_slot_cap % eff_depth) ? 1 : 0);
        }

        std::deque<int> inflight_lanes;
        int local_steps = 0;

        auto admit_for_lane = [&](Lane& lane, bool block_if_empty) {
          while (static_cast<int>(lane.active.size()) < lane.slot_cap) {
            RequestItem next;
            if (block_if_empty && lane.active.empty()) {
              if (!queue.wait_pop(next)) break;
            } else {
              if (!queue.try_pop(next)) break;
            }
            const int slot = rep->alloc_slot();
            if (slot < 0) {
              queue.push(std::move(next));
              break;
            }
            ActiveSlot as;
            as.actual_arrive_ms = next.arrive_ms;
            as.admit_ms = elapsed_ms(t0);
            as.req = std::move(next);
            as.slot = slot;
            {
              std::lock_guard<std::mutex> lk(res_mu);
              std::printf(
                  "PREFILL_ADMIT replica=%d lane=%d req=%d slot=%d "
                  "prompt_len=%zu admit_ms=%.2f\n",
                  rep->id(), lane.lane_id, as.req.id, as.slot,
                  as.req.prompt.size(), as.admit_ms);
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

          for (size_t ai : prefill_order) {
            ActiveSlot& as = lane.active[ai];
            if (budget <= 0 && !batch_tokens.empty()) {
              as.skipped_prefill_steps += 1;
              continue;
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

          if (!lane.prefill_allocs.empty()) {
            std::lock_guard<std::mutex> lk(res_mu);
            for (const auto& pa : lane.prefill_allocs) {
              const ActiveSlot& as = lane.active[pa.first];
              std::printf(
                  "PREFILL_CHUNK step=%d replica=%d lane=%d req=%d slot=%d "
                  "take=%d progress=%d/%zu\n",
                  local_steps, rep->id(), lane.lane_id, as.req.id, as.slot,
                  pa.second, as.prefill_idx, as.req.prompt.size());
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
          ++local_steps;

          if (rid != lane.inflight_req_id) {
            throw std::runtime_error("out-of-order pipeline response");
          }
          if (next_toks.size() != lane.head_active_idx.size()) {
            throw std::runtime_error("ResultTokensBatch size mismatch");
          }

          if (!lane.prefill_allocs.empty()) {
            std::lock_guard<std::mutex> lk(res_mu);
            for (const auto& pa : lane.prefill_allocs) {
              const ActiveSlot& as = lane.active[pa.first];
              if (as.prefill_idx == static_cast<int>(as.req.prompt.size())) {
                std::printf(
                    "PREFILL_DONE replica=%d lane=%d req=%d slot=%d "
                    "done_ms=%.2f\n",
                    rep->id(), lane.lane_id, as.req.id, as.slot, step_done_ms);
              }
            }
          }

          for (size_t k = 0; k < next_toks.size(); ++k) {
            ActiveSlot& as = lane.active[lane.head_active_idx[k]];
            const int tok = next_toks[k];
            if (as.generated.empty()) as.first_tok_ms = step_done_ms;
            as.last_tok_ms = step_done_ms;
            as.generated.push_back(tok);
            as.pending_decode_tok = tok;
          }

          std::vector<ActiveSlot> keep;
          for (ActiveSlot& as : lane.active) {
            const bool hit_eos =
                (!as.generated.empty() && as.req.eos_token >= 0 &&
                 as.generated.back() == as.req.eos_token);
            const bool hit_len =
                (static_cast<int>(as.generated.size()) >= as.req.max_tokens);
            if (hit_eos || hit_len) {
              RequestResult rr;
              rr.id = as.req.id;
              rr.replica_id = rep->id();
              rr.slot = as.slot;
              rr.prompt_len = static_cast<int>(as.req.prompt.size());
              rr.arrive_ms = as.actual_arrive_ms;
              rr.admit_ms = as.admit_ms;
              rr.queue_ms = as.admit_ms - as.actual_arrive_ms;
              rr.ttft_ms = as.first_tok_ms - as.actual_arrive_ms;
              rr.complete_ms = as.last_tok_ms - as.actual_arrive_ms;
              if (as.generated.size() > 1) {
                rr.tpot_ms = (as.last_tok_ms - as.first_tok_ms) /
                             static_cast<double>(as.generated.size() - 1);
              }
              rr.generated = std::move(as.generated);
              rep->free_slot(as.slot);
              std::lock_guard<std::mutex> lk(res_mu);
              results.push_back(std::move(rr));
            } else {
              keep.push_back(std::move(as));
            }
          }
          lane.active = std::move(keep);
        };

        while (true) {
          // Try to fill and dispatch any idle lanes so up to `eff_depth`
          // microbatches are simultaneously in flight across the pipeline.
          for (int d = 0; d < eff_depth; ++d) {
            Lane& lane = lanes[static_cast<size_t>(d)];
            if (lane.in_flight) continue;
            const bool can_block = inflight_lanes.empty() && d == 0;
            admit_for_lane(lane, can_block);
            if (!lane.active.empty()) {
              dispatch_lane(lane);
            }
          }

          if (inflight_lanes.empty()) break;

          // Wait for the oldest in-flight microbatch to finish on stage 1;
          // immediately loop back to dispatch its next step while the other
          // lane is now running on stage 1!
          complete_oldest_inflight();
        }

        std::lock_guard<std::mutex> lk(res_mu);
        total_steps += local_steps;
      });
    }

    feeder.join();
    for (auto& w : workers) w.join();
    const double wall_s = elapsed_ms(t0) / 1000.0;

    for (auto& rep : replicas) rep->shutdown();

    std::sort(results.begin(), results.end(),
              [](const RequestResult& a, const RequestResult& b) {
                return a.id < b.id;
              });

    int total_gen = 0;
    std::vector<double> ttfts, tpots, completes, queues;
    for (const auto& r : results) {
      total_gen += static_cast<int>(r.generated.size());
      ttfts.push_back(r.ttft_ms);
      tpots.push_back(r.tpot_ms);
      completes.push_back(r.complete_ms);
      queues.push_back(r.queue_ms);

      std::printf(
          "REQ id=%d replica=%d slot=%d prompt_len=%d gen_len=%zu "
          "arrive_ms=%.2f admit_ms=%.2f queue_ms=%.2f ttft_ms=%.2f "
          "tpot_ms=%.2f complete_ms=%.2f tokens=",
          r.id, r.replica_id, r.slot, r.prompt_len, r.generated.size(),
          r.arrive_ms, r.admit_ms, r.queue_ms, r.ttft_ms, r.tpot_ms,
          r.complete_ms);
      for (size_t i = 0; i < r.generated.size(); ++i) {
        std::printf("%s%d", (i == 0 ? "" : ","), r.generated[i]);
      }
      std::printf("\n");
    }

    auto mean = [](const std::vector<double>& v) {
      if (v.empty()) return 0.0;
      double s = 0.0;
      for (double x : v) s += x;
      return s / static_cast<double>(v.size());
    };

    std::printf(
        "SUMMARY total_reqs=%zu total_gen_tokens=%d wall_s=%.4f "
        "agg_tok_s=%.3f mean_queue_ms=%.2f mean_ttft_ms=%.2f p95_ttft_ms=%.2f "
        "mean_tpot_ms=%.2f mean_complete_ms=%.2f p95_complete_ms=%.2f "
        "total_steps=%d\n",
        results.size(), total_gen, wall_s,
        (wall_s > 0.0 ? static_cast<double>(total_gen) / wall_s : 0.0),
        mean(queues), mean(ttfts), percentile(ttfts, 0.95), mean(tpots),
        mean(completes), percentile(completes, 0.95), total_steps);
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[multiseq-pipeline-scheduler] fatal: " << e.what() << "\n";
    return 1;
  }
}
