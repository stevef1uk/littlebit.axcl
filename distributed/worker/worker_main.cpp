#include <sys/select.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/distributed/protocol.h"
#include "common/distributed/socket.h"
#include "model.h"
#include "shard.h"

using namespace littlebit::distributed;
using littlebit::cpu::CpuShard;
using littlebit::cpu::ModelConfig;
using littlebit::cpu::model_config_from_name;
using littlebit::cpu::ShardOptions;

namespace {

void usage() {
  std::cerr
      << "usage: littlebit-worker --model-dir DIR --layers B:E --listen H:P"
      << " [options]\n"
      << "  --embed              embed tokens at this stage (layer 0 only)\n"
      << "  --head               apply final norm + LM head (last layer only)\n"
      << "  --next H:P           downstream worker data endpoint\n"
      << "  --data-listen H:P    listen for upstream worker data\n"
      << "  --threads N          intra-op threads (default 1)\n"
      << "  --max-pos N          KV cache length (default 4096)\n"
      << "  --model-config NAME model config (default qwen2_5_coder_0_5b)\n"
      << "  --name NAME          log prefix\n";
}

ShardInfo make_info(const ModelConfig& cfg, const ShardOptions& opts) {
  ShardInfo info;
  info.layer_begin = static_cast<uint32_t>(opts.layer_begin);
  info.layer_end = static_cast<uint32_t>(opts.layer_end);
  info.owns_embed = opts.owns_embed ? 1u : 0u;
  info.owns_head = opts.owns_head ? 1u : 0u;
  info.hidden = static_cast<uint32_t>(cfg.hidden);
  info.inter = static_cast<uint32_t>(cfg.inter);
  info.layers = static_cast<uint32_t>(cfg.layers);
  info.q_heads = static_cast<uint32_t>(cfg.q_heads);
  info.kv_heads = static_cast<uint32_t>(cfg.kv_heads);
  info.head_dim = static_cast<uint32_t>(cfg.head_dim);
  info.vocab = static_cast<uint32_t>(cfg.vocab);
  info.max_pos = static_cast<uint32_t>(cfg.max_pos);
  info.threads = static_cast<uint32_t>(opts.threads);
  info.rope_theta = cfg.rope_theta;
  info.rms_eps = cfg.rms_eps;
  return info;
}

class Worker {
 public:
  Worker(const ModelConfig& cfg, const std::string& model_dir,
         const ShardOptions& opts, const std::string& name,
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
    if (opts_.layer_begin > 0) {
      if (data_bind_.port == 0) {
        throw std::runtime_error("non-first worker requires --data-listen");
      }
      data_listen_.reset(listen_tcp(data_bind_.host, data_bind_.port));
    }

    control_.reset(accept_tcp(control_listen_.get()));
    log("control connected");
    handshake_control();
    setup_data_links();
    log("ready layers [" + std::to_string(opts_.layer_begin) + "," +
        std::to_string(opts_.layer_end) + ")");
    serve();
    log("stopped");
    return 0;
  }

 private:
  void log(const std::string& message) const {
    std::cerr << "[worker " << name_ << "] " << message << "\n";
  }

  void handshake_control() {
    const Message msg = recv_message(control_.get());
    if (msg.type != MsgType::Hello) {
      throw ProtocolError("expected HELLO on control connection");
    }
    Hello hello;
    try {
      hello = decode_hello(msg.payload);
    } catch (const std::exception& e) {
      send_error(control_.get(), msg.request_id, 1, e.what());
      throw;
    }
    if (hello.role != kRoleCoordinator) {
      send_error(control_.get(), msg.request_id, 2, "expected coordinator");
      throw ProtocolError("control peer is not the coordinator");
    }
    log("coordinator hello from " + hello.name);
    send_message(control_.get(),
                 make_message(MsgType::HelloAck, msg.request_id,
                              encode_shard_info(info_)));
  }

  void setup_data_links() {
    if (!next_.empty()) {
      const HostPort target = parse_host_port(next_);
      downstream_.reset(connect_tcp(target.host, target.port, 240, 250));
      downstream_fd_ = downstream_.get();
      send_message(downstream_.get(),
                   make_message(MsgType::Hello, 0,
                                encode_hello(Hello{kRolePrevious, name_})));
      const Message ack = recv_message(downstream_.get());
      if (ack.type == MsgType::Error) {
        throw ProtocolError("downstream error: " +
                            decode_error(ack.payload).message);
      }
      if (ack.type != MsgType::HelloAck) {
        throw ProtocolError("expected HELLO_ACK from downstream");
      }
      const ShardInfo next = decode_shard_info(ack.payload);
      if (next.layer_begin != static_cast<uint32_t>(opts_.layer_end)) {
        throw ProtocolError("downstream layer range does not continue ours");
      }
      if (next.layers != static_cast<uint32_t>(cfg_.layers) ||
          next.hidden != static_cast<uint32_t>(cfg_.hidden)) {
        throw ProtocolError("downstream model config mismatch");
      }
      log("connected to downstream " + next_);
    } else {
      downstream_fd_ = control_.get();
    }

    if (opts_.layer_begin > 0) {
      upstream_.reset(accept_tcp(data_listen_.get()));
      const Message hello = recv_message(upstream_.get());
      if (hello.type != MsgType::Hello) {
        throw ProtocolError("expected HELLO from upstream worker");
      }
      const Hello decoded = decode_hello(hello.payload);
      if (decoded.role != kRolePrevious) {
        throw ProtocolError("data peer is not a previous-stage worker");
      }
      send_message(upstream_.get(),
                   make_message(MsgType::HelloAck, hello.request_id,
                                encode_shard_info(info_)));
      log("accepted upstream " + decoded.name);
    }
  }

  void serve() {
    running_ = true;
    while (running_) {
      fd_set readfds;
      FD_ZERO(&readfds);
      int max_fd = control_.get();
      FD_SET(control_.get(), &readfds);
      if (upstream_.valid()) {
        FD_SET(upstream_.get(), &readfds);
        max_fd = std::max(max_fd, upstream_.get());
      }
      const int ready = ::select(max_fd + 1, &readfds, nullptr, nullptr, nullptr);
      if (ready < 0) {
        throw SocketError("select failed");
      }
      try {
        if (FD_ISSET(control_.get(), &readfds)) {
          handle(control_.get(), recv_message(control_.get()), true);
        }
        if (running_ && upstream_.valid() &&
            FD_ISSET(upstream_.get(), &readfds)) {
          handle(upstream_.get(), recv_message(upstream_.get()), false);
        }
      } catch (const std::exception& e) {
        // A peer closing during shutdown is normal; stop without failing.
        log(std::string("connection closed: ") + e.what());
        running_ = false;
      }
    }
  }

  void handle(int fd, const Message& msg, bool control) {
    try {
      switch (msg.type) {
        case MsgType::Reset:
          shard_.reset();
          send_simple(fd, MsgType::ResetAck, msg.request_id);
          break;
        case MsgType::Rollback: {
          if (!control) {
            throw ProtocolError("rollback is only valid on control connection");
          }
          const CachePosition position = decode_cache_position(msg.payload);
          shard_.rollback(static_cast<int>(position.pos));
          send_simple(fd, MsgType::RollbackAck, msg.request_id);
          break;
        }
        case MsgType::ForwardTokens: {
          if (!opts_.owns_embed) {
            throw ProtocolError("tokens reached a shard without embeddings");
          }
          ForwardTokens f = decode_forward_tokens(msg.payload);
          std::vector<int> tokens;
          tokens.reserve(f.tokens.size());
          for (int32_t t : f.tokens) tokens.push_back(t);
          const std::vector<float> hidden =
              shard_.forward_tokens(tokens, static_cast<int>(f.pos_start));
          finish(hidden, f.pos_start, msg.request_id, msg.flags);
          break;
        }
        case MsgType::ForwardHidden: {
          ForwardHidden f = decode_forward_hidden(msg.payload);
          if (f.dim != static_cast<uint32_t>(cfg_.hidden)) {
            throw ProtocolError("hidden dimension mismatch");
          }
          const std::vector<float> hidden =
              shard_.forward_hidden(f.hidden.data(),
                                    static_cast<int>(f.hidden.size() / f.dim),
                                    static_cast<int>(f.pos_start));
          finish(hidden, f.pos_start, msg.request_id, msg.flags);
          break;
        }
        case MsgType::Ping:
          send_simple(fd, MsgType::Pong, msg.request_id);
          break;
        case MsgType::Shutdown:
          send_simple(fd, MsgType::Bye, msg.request_id);
          running_ = false;
          break;
        case MsgType::Error:
          log("peer error: " + decode_error(msg.payload).message);
          break;
        default:
          throw ProtocolError(std::string("unexpected ") +
                              (control ? "control" : "data") + " message " +
                              msg_type_name(msg.type));
      }
    } catch (const std::exception& e) {
      log(std::string("request failed: ") + e.what());
      send_error(control_.get(), msg.request_id, 3, e.what());
      if (dynamic_cast<const SocketError*>(&e) != nullptr) running_ = false;
    }
  }

  static int argmax_token(const std::vector<float>& logits) {
    float best = -INFINITY;
    int best_id = 0;
    for (std::size_t id = 0; id < logits.size(); ++id) {
      if (!std::isfinite(logits[id])) throw ProtocolError("non-finite logit");
      if (logits[id] > best) {
        best = logits[id];
        best_id = static_cast<int>(id);
      }
    }
    return best_id;
  }

  void finish(const std::vector<float>& hidden, uint32_t pos_start,
              uint32_t request_id, uint32_t flags) {
    const int n =
        static_cast<int>(hidden.size() / static_cast<size_t>(cfg_.hidden));
    if (n <= 0) throw ProtocolError("empty stage output");
    if (opts_.owns_head) {
      if ((flags & kFlagWantTokenBatch) != 0) {
        const std::vector<int> predicted =
            shard_.head_tokens(hidden.data(), n);
        ResultTokens result;
        result.pos_start = pos_start;
        result.tokens.reserve(predicted.size());
        for (int token : predicted) {
          result.tokens.push_back(static_cast<int32_t>(token));
        }
        send_message(control_.get(),
                     make_message(MsgType::ResultTokens, request_id,
                                  encode_result_tokens(result)));
        return;
      }
      const float* last =
          hidden.data() + static_cast<size_t>(n - 1) * cfg_.hidden;
      const uint32_t result_pos = pos_start + static_cast<uint32_t>(n - 1);
      const std::vector<float>& logits = shard_.head_logits(last);
      if ((flags & kFlagWantToken) != 0) {
        const ResultToken result{result_pos, argmax_token(logits)};
        send_message(control_.get(),
                     make_message(MsgType::ResultToken, request_id,
                                  encode_result_token(result)));
        return;
      }
      const ResultLogits result{result_pos, logits};
      send_message(control_.get(),
                   make_message(MsgType::ResultLogits, request_id,
                                encode_result_logits(result)));
      return;
    }
    if (downstream_fd_ < 0) throw ProtocolError("no downstream connection");
    ForwardHidden out;
    out.pos_start = pos_start;
    out.dim = static_cast<uint32_t>(cfg_.hidden);
    out.hidden = hidden;
    Message msg = make_message(MsgType::ForwardHidden, request_id,
                               encode_forward_hidden(out));
    msg.flags = flags;
    send_message(downstream_fd_, msg);
  }

  void send_error(int fd, uint32_t request_id, int code,
                  const std::string& message) {
    try {
      send_message(fd, make_message(MsgType::Error, request_id,
                                    encode_error(ErrorInfo{code, message})));
    } catch (const std::exception&) {
    }
  }

  ModelConfig cfg_;
  ShardOptions opts_;
  std::string name_;
  ShardInfo info_;
  HostPort control_bind_;
  HostPort data_bind_;
  std::string next_;

  UniqueFd control_listen_;
  UniqueFd data_listen_;
  UniqueFd control_;
  UniqueFd upstream_;
  UniqueFd downstream_;
  int downstream_fd_ = -1;
  bool running_ = false;

  CpuShard shard_;
};

} // namespace

int main(int argc, char** argv) {
  std::string model_dir;
  std::string layers;
  std::string listen;
  std::string data_listen;
  std::string next;
  std::string model_config = "qwen2_5_coder_0_5b";
  std::string name = "shard";
  int threads = 1;
  int max_pos = 4096;
  bool embed = false;
  bool head = false;

  try {
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      auto value = [&]() -> std::string {
        if (++i >= argc) throw std::runtime_error("missing value for " + a);
        return argv[i];
      };
      if (a == "--model-dir") model_dir = value();
      else if (a == "--layers") layers = value();
      else if (a == "--listen") listen = value();
      else if (a == "--data-listen") data_listen = value();
      else if (a == "--next") next = value();
      else if (a == "--threads") threads = std::stoi(value());
      else if (a == "--max-pos") max_pos = std::stoi(value());
      else if (a == "--model-config") model_config = value();
      else if (a == "--name") name = value();
      else if (a == "--embed") embed = true;
      else if (a == "--head") head = true;
      else if (a == "-h" || a == "--help") { usage(); return 0; }
      else throw std::runtime_error("unknown arg: " + a);
    }
    if (model_dir.empty() || layers.empty() || listen.empty()) {
      usage();
      return 2;
    }
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    usage();
    return 2;
  }

  try {
    const std::size_t colon = layers.find(':');
    if (colon == std::string::npos) {
      throw std::runtime_error("--layers must be BEGIN:END");
    }
    ShardOptions opts;
    opts.layer_begin = std::stoi(layers.substr(0, colon));
    opts.layer_end = std::stoi(layers.substr(colon + 1));
    opts.owns_embed = embed;
    opts.owns_head = head;
    opts.threads = threads;

    const ModelConfig cfg = model_config_from_name(model_config, max_pos);
    if (opts.owns_embed && opts.layer_begin != 0) {
      throw std::runtime_error("--embed requires layer range starting at 0");
    }
    if (opts.owns_head && opts.layer_end != cfg.layers) {
      throw std::runtime_error("--head requires layer range ending at " +
                               std::to_string(cfg.layers));
    }

    const HostPort control_bind = parse_host_port(listen);
    HostPort data_bind;
    if (!data_listen.empty()) data_bind = parse_host_port(data_listen);

    Worker worker(cfg, model_dir, opts, name, control_bind, data_bind, next);
    return worker.run();
  } catch (const std::exception& e) {
    std::cerr << "error: " << e.what() << "\n";
    return 1;
  }
}
