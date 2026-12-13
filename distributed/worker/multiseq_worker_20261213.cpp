// Isolated Milestone 3 multi-sequence distributed worker.
// Wraps MultiSeqCpuShard over TCP; does not modify littlebit-worker.

#include <sys/select.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#include "backends/arm_cpu/model.h"
#include "backends/arm_cpu/multiseq_shard_20261213.h"
#include "common/distributed/multiseq_protocol_20261213.h"
#include "common/distributed/socket.h"

namespace {

using namespace littlebit::distributed;
namespace ms = littlebit::distributed::multiseq;
using littlebit::cpu::ModelConfig;
using littlebit::cpu::model_config_from_name;
using littlebit::cpu::MultiSeqCpuShard;
using littlebit::cpu::MultiSeqShardOptions;
using littlebit::cpu::ShardOptions;

void usage() {
  std::cerr
      << "usage: multiseq-worker --model-dir DIR --layers B:E --listen H:P"
      << " [options]\n"
      << "  --embed              embed tokens at this stage (layer 0 only)\n"
      << "  --head               apply final norm + LM head (last layer only)\n"
      << "  --next H:P           downstream worker data endpoint\n"
      << "  --data-listen H:P    listen for upstream worker data\n"
      << "  --threads N          intra-op threads (default 4)\n"
      << "  --max-pos N          KV cache length (default 512)\n"
      << "  --max-slots N        concurrent sequence slots (default 4)\n"
      << "  --model-config NAME  model config (default qwen2_5_coder_7b)\n"
      << "  --name NAME          log prefix\n";
}

ms::MultiSeqShardInfo make_info(const ModelConfig& cfg,
                                const MultiSeqShardOptions& opts) {
  ms::MultiSeqShardInfo info;
  info.layer_begin = static_cast<uint32_t>(opts.base.layer_begin);
  info.layer_end = static_cast<uint32_t>(opts.base.layer_end);
  info.owns_embed = opts.base.owns_embed ? 1u : 0u;
  info.owns_head = opts.base.owns_head ? 1u : 0u;
  info.hidden = static_cast<uint32_t>(cfg.hidden);
  info.layers = static_cast<uint32_t>(cfg.layers);
  info.vocab = static_cast<uint32_t>(cfg.vocab);
  info.max_pos = static_cast<uint32_t>(cfg.max_pos);
  info.max_slots = static_cast<uint32_t>(opts.max_slots);
  info.threads = static_cast<uint32_t>(opts.base.threads);
  return info;
}

class MultiSeqWorker {
 public:
  MultiSeqWorker(const ModelConfig& cfg, const std::string& model_dir,
                 const MultiSeqShardOptions& opts, const std::string& name,
                 const HostPort& control_bind, const HostPort& data_bind,
                 const std::string& next)
      : cfg_(cfg),
        opts_(opts),
        name_(name),
        info_(make_info(cfg, opts)),
        control_bind_(control_bind),
        data_bind_(data_bind),
        next_(next),
        shard_(cfg, model_dir, opts) {}

  int run() {
    control_listen_.reset(listen_tcp(control_bind_.host, control_bind_.port));
    if (opts_.base.layer_begin > 0) {
      if (data_bind_.port == 0) {
        throw std::runtime_error("non-first worker requires --data-listen");
      }
      data_listen_.reset(listen_tcp(data_bind_.host, data_bind_.port));
    }

    log("listening on " + control_bind_.host + ":" +
        std::to_string(control_bind_.port));
    control_.reset(accept_tcp(control_listen_.get()));
    handshake_control();
    setup_data_links();
    log("ready layers [" + std::to_string(opts_.base.layer_begin) + "," +
        std::to_string(opts_.base.layer_end) + ") max_slots=" +
        std::to_string(opts_.max_slots));
    serve();
    log("stopped");
    return 0;
  }

 private:
  void log(const std::string& msg) const {
    std::cerr << "[multiseq-worker " << name_ << "] " << msg << "\n";
  }

  void send_error(int fd, uint32_t req_id, int32_t code,
                  const std::string& message) {
    ErrorInfo err{code, message};
    ms::send_message(fd, ms::make_message(ms::MsgType::Error, req_id,
                                          encode_error(err)));
  }

  void handshake_control() {
    const ms::Message msg = ms::recv_message(control_.get());
    if (msg.type != ms::MsgType::Hello) {
      throw ProtocolError("expected Hello on control connection");
    }
    ms::send_message(control_.get(),
                     ms::make_message(ms::MsgType::HelloAck, msg.request_id,
                                      ms::encode_shard_info(info_)));
  }

  void setup_data_links() {
    if (!next_.empty()) {
      const HostPort hp = parse_host_port(next_);
      next_fd_.reset(connect_tcp(hp.host, hp.port, 60, 250));
      ms::send_simple(next_fd_.get(), ms::MsgType::Hello, 0);
      const ms::Message ack = ms::recv_message(next_fd_.get());
      if (ack.type != ms::MsgType::HelloAck) {
        throw ProtocolError("expected HelloAck from downstream worker");
      }
      log("connected downstream data -> " + next_);
    }
    if (data_listen_.valid()) {
      prev_fd_.reset(accept_tcp(data_listen_.get()));
      const ms::Message hello = ms::recv_message(prev_fd_.get());
      if (hello.type != ms::MsgType::Hello) {
        throw ProtocolError("expected Hello from upstream worker");
      }
      ms::send_message(prev_fd_.get(),
                       ms::make_message(ms::MsgType::HelloAck, hello.request_id,
                                        ms::encode_shard_info(info_)));
      log("accepted upstream data connection");
    }
  }

  void handle_stage_output(uint32_t req_id, const std::vector<float>& hidden,
                           const std::vector<littlebit::cpu::SeqTokenRef>& refs,
                           const std::vector<uint32_t>& head_rows) {
    if (opts_.base.owns_head) {
      ms::ResultTokensBatchMsg res;
      if (!head_rows.empty()) {
        const int H = cfg_.hidden;
        std::vector<float> head_in(head_rows.size() * static_cast<size_t>(H));
        for (size_t i = 0; i < head_rows.size(); ++i) {
          const uint32_t row = head_rows[i];
          if (row >= refs.size()) {
            throw std::out_of_range("head_row out of range");
          }
          std::memcpy(head_in.data() + i * static_cast<size_t>(H),
                      hidden.data() + static_cast<size_t>(row) * H,
                      static_cast<size_t>(H) * sizeof(float));
        }
        auto toks = shard_.head_tokens_batch(
            head_in.data(), static_cast<int>(head_rows.size()));
        res.tokens.assign(toks.begin(), toks.end());
      }
      ms::send_message(
          control_.get(),
          ms::make_message(ms::MsgType::ResultTokensBatch, req_id,
                           ms::encode_result_tokens_batch(res)));
      return;
    }

    if (!next_fd_.valid()) {
      throw std::logic_error("non-head worker missing --next");
    }
    ms::ForwardHiddenBatchMsg fwd;
    fwd.dim = static_cast<uint32_t>(cfg_.hidden);
    fwd.refs = refs;
    fwd.head_rows = head_rows;
    fwd.hidden = hidden;
    ms::send_message(next_fd_.get(),
                     ms::make_message(ms::MsgType::ForwardHiddenBatch, req_id,
                                      ms::encode_forward_hidden_batch(fwd)));
  }

  bool handle_control_message(const ms::Message& msg) {
    try {
      switch (msg.type) {
        case ms::MsgType::AllocSlot: {
          const int slot = shard_.allocate_slot();
          ms::send_message(
              control_.get(),
              ms::make_message(ms::MsgType::AllocSlotAck, msg.request_id,
                               ms::encode_slot_id({slot})));
          return true;
        }
        case ms::MsgType::FreeSlot: {
          const auto s = ms::decode_slot_id(msg.payload);
          shard_.free_slot(s.slot);
          ms::send_simple(control_.get(), ms::MsgType::Ack, msg.request_id);
          return true;
        }
        case ms::MsgType::RollbackSlot: {
          const auto rb = ms::decode_rollback_slot(msg.payload);
          shard_.rollback_slot(rb.slot, rb.new_pos);
          ms::send_simple(control_.get(), ms::MsgType::Ack, msg.request_id);
          return true;
        }
        case ms::MsgType::ResetAll: {
          shard_.reset_all();
          ms::send_simple(control_.get(), ms::MsgType::Ack, msg.request_id);
          return true;
        }
        case ms::MsgType::ForwardTokensBatch: {
          const auto req = ms::decode_forward_tokens_batch(msg.payload);
          std::vector<int> ids(req.tokens.begin(), req.tokens.end());
          auto hidden = shard_.forward_tokens_batch(ids, req.refs);
          handle_stage_output(msg.request_id, hidden, req.refs, req.head_rows);
          return true;
        }
        case ms::MsgType::Shutdown: {
          ms::send_simple(control_.get(), ms::MsgType::Bye, msg.request_id);
          return false;
        }
        default:
          send_error(control_.get(), msg.request_id, 3,
                     "unexpected control message");
          return true;
      }
    } catch (const std::exception& e) {
      send_error(control_.get(), msg.request_id, 4, e.what());
      return true;
    }
  }

  void handle_data_message(const ms::Message& msg) {
    if (msg.type != ms::MsgType::ForwardHiddenBatch) {
      throw ProtocolError("unexpected data message");
    }
    try {
      const auto req = ms::decode_forward_hidden_batch(msg.payload);
      auto hidden = shard_.forward_hidden_batch(req.hidden.data(), req.refs);
      handle_stage_output(msg.request_id, hidden, req.refs, req.head_rows);
    } catch (const std::exception& e) {
      send_error(control_.get(), msg.request_id, 5, e.what());
    }
  }

  void serve() {
    bool running = true;
    while (running) {
      fd_set rfds;
      FD_ZERO(&rfds);
      FD_SET(control_.get(), &rfds);
      int max_fd = control_.get();
      if (prev_fd_.valid()) {
        FD_SET(prev_fd_.get(), &rfds);
        max_fd = std::max(max_fd, prev_fd_.get());
      }
      const int rc = ::select(max_fd + 1, &rfds, nullptr, nullptr, nullptr);
      if (rc < 0) {
        if (errno == EINTR) continue;
        throw SocketError("select() failed");
      }
      if (FD_ISSET(control_.get(), &rfds)) {
        const ms::Message msg = ms::recv_message(control_.get());
        running = handle_control_message(msg);
      }
      if (running && prev_fd_.valid() && FD_ISSET(prev_fd_.get(), &rfds)) {
        const ms::Message msg = ms::recv_message(prev_fd_.get());
        handle_data_message(msg);
      }
    }
  }

  ModelConfig cfg_;
  MultiSeqShardOptions opts_;
  std::string name_;
  ms::MultiSeqShardInfo info_;
  HostPort control_bind_;
  HostPort data_bind_;
  std::string next_;

  MultiSeqCpuShard shard_;
  UniqueFd control_listen_;
  UniqueFd data_listen_;
  UniqueFd control_;
  UniqueFd prev_fd_;
  UniqueFd next_fd_;
};

}  // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string layers_arg;
  std::string listen_arg;
  std::string data_listen_arg;
  std::string next_arg;
  std::string model_cfg_name = "qwen2_5_coder_7b";
  std::string name = "worker";
  MultiSeqShardOptions opts;
  opts.base.threads = 4;
  opts.max_slots = 4;
  int max_pos = 512;

  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need = [&](const char* flag) -> std::string {
      if (i + 1 >= argc) {
        throw std::invalid_argument(std::string("missing value for ") + flag);
      }
      return argv[++i];
    };
    if (a == "--model-dir") {
      model_dir = need("--model-dir");
    } else if (a == "--layers") {
      layers_arg = need("--layers");
    } else if (a == "--listen") {
      listen_arg = need("--listen");
    } else if (a == "--data-listen") {
      data_listen_arg = need("--data-listen");
    } else if (a == "--next") {
      next_arg = need("--next");
    } else if (a == "--embed") {
      opts.base.owns_embed = true;
    } else if (a == "--head") {
      opts.base.owns_head = true;
    } else if (a == "--threads") {
      opts.base.threads = std::stoi(need("--threads"));
    } else if (a == "--max-pos") {
      max_pos = std::stoi(need("--max-pos"));
    } else if (a == "--max-slots") {
      opts.max_slots = std::stoi(need("--max-slots"));
    } else if (a == "--model-config") {
      model_cfg_name = need("--model-config");
    } else if (a == "--name") {
      name = need("--name");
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
    if (model_dir.empty() || layers_arg.empty() || listen_arg.empty()) {
      usage();
      return 2;
    }
    const size_t colon = layers_arg.find(':');
    if (colon == std::string::npos) {
      throw std::invalid_argument("--layers must be B:E");
    }
    opts.base.layer_begin = std::stoi(layers_arg.substr(0, colon));
    opts.base.layer_end = std::stoi(layers_arg.substr(colon + 1));

    ModelConfig cfg = model_config_from_name(model_cfg_name, max_pos);

    HostPort control_bind = parse_host_port(listen_arg);
    HostPort data_bind;
    if (!data_listen_arg.empty()) {
      data_bind = parse_host_port(data_listen_arg);
    }

    MultiSeqWorker worker(cfg, model_dir, opts, name, control_bind, data_bind,
                          next_arg);
    return worker.run();
  } catch (const std::exception& e) {
    std::cerr << "[multiseq-worker " << name << "] fatal: " << e.what() << "\n";
    return 1;
  }
}
