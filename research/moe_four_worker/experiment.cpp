#include "experiment.h"
#include "child_cleanup.h"

#include "common/distributed/moe_routing.h"
#include "common/distributed/socket.h"

#include <dirent.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#if !defined(__linux__) || !defined(MSG_NOSIGNAL)
#error "This experiment requires Linux and MSG_NOSIGNAL"
#endif

#ifdef __linux__
#include <sys/prctl.h>
#include <sys/syscall.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace moe_experiment {
namespace {

using littlebit::distributed::MoeRoutePlan;
using littlebit::distributed::UniqueFd;
using Clock = std::chrono::steady_clock;
using Deadline = Clock::time_point;

constexpr std::uint32_t kMagic = 0x31454f4d; // "MOE1" in little endian
constexpr std::uint32_t kNoExpert = std::numeric_limits<std::uint32_t>::max();
constexpr std::size_t kMaxRoutes = kMaxTokens * kMaxTopK;
constexpr std::size_t kMaxPayload = kMaxTokens * (8 + 4 * kMaxHidden);
static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559,
              "tensor protocol requires IEEE 754 binary32");

void require(bool condition, const char* message) {
  if (!condition) throw std::runtime_error(message);
}

void put_u32(std::vector<std::uint8_t>& out, std::uint32_t value) {
  for (unsigned shift = 0; shift < 32; shift += 8)
    out.push_back(static_cast<std::uint8_t>(value >> shift));
}

void overwrite_u32(std::vector<std::uint8_t>& bytes, std::size_t pos,
                   std::uint32_t value) {
  require(pos <= bytes.size() && bytes.size() - pos >= 4, "truncated integer");
  for (unsigned i = 0; i < 4; ++i)
    bytes[pos + i] = static_cast<std::uint8_t>(value >> (8 * i));
}

std::uint32_t get_u32(const std::vector<std::uint8_t>& bytes, std::size_t pos) {
  require(pos <= bytes.size() && bytes.size() - pos >= 4, "truncated integer");
  std::uint32_t value = 0;
  for (unsigned i = 0; i < 4; ++i)
    value |= static_cast<std::uint32_t>(bytes[pos + i]) << (8 * i);
  return value;
}

std::int32_t signed_bits(std::uint32_t bits) {
  std::int32_t value;
  static_assert(sizeof(value) == sizeof(bits), "32-bit integer required");
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

std::uint32_t unsigned_bits(std::int32_t value) {
  std::uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

std::uint32_t float_bits(float value) {
  std::uint32_t bits;
  static_assert(sizeof(value) == sizeof(bits), "32-bit float required");
  std::memcpy(&bits, &value, sizeof(bits));
  return bits;
}

float bits_float(std::uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

bool tensor_type(Type type) {
  return type == Type::TensorWork || type == Type::TensorResult;
}

void validate_header(const std::vector<std::uint8_t>& bytes) {
  require(bytes.size() >= kHeaderBytes, "truncated header");
  require(get_u32(bytes, 0) == kMagic, "bad magic");
  require(get_u32(bytes, 4) == kVersion, "unsupported version");
  const auto type = get_u32(bytes, 8);
  require(type >= static_cast<std::uint32_t>(Type::Work) &&
          type <= static_cast<std::uint32_t>(Type::TensorResult), "unknown message type");
  require(get_u32(bytes, 12) != 0, "invalid experiment id");
  require(get_u32(bytes, 20) < kWorkers, "invalid worker id");
  const auto expert = get_u32(bytes, 24);
  const auto count = get_u32(bytes, 28);
  const auto size = get_u32(bytes, 32);
  const auto width = get_u32(bytes, 40);
  const bool tensor = tensor_type(static_cast<Type>(type));
  require(tensor ? width > 0 && width <= kMaxHidden : width == 0,
          "invalid tensor width");
  require(count <= kMaxTokens && size <= kMaxPayload &&
          size == count * (tensor ? 8 + 4 * width : kRecordBytes),
          "invalid payload length");
  require(get_u32(bytes, 36) == 0, "non-success or invalid status");
  if (type == static_cast<std::uint32_t>(Type::Stop) ||
      type == static_cast<std::uint32_t>(Type::Stopped)) {
    require(expert == kNoExpert && get_u32(bytes, 16) == 0 && count == 0,
            "invalid stop message");
  } else {
    require(expert < kMaxExperts && get_u32(bytes, 16) == expert + 1,
            "invalid expert or request id");
    if (type == static_cast<std::uint32_t>(Type::Deferred) ||
        type == static_cast<std::uint32_t>(Type::Resume))
      require(count == 0, "invalid test control message");
  }
}

void wait_ready(int fd, short events, Deadline deadline) {
  for (;;) {
    const auto now = Clock::now();
    require(now < deadline, "worker response timeout");
    const auto remaining = std::chrono::ceil<std::chrono::milliseconds>(
        deadline - now).count();
    const int milliseconds = static_cast<int>(std::max<std::int64_t>(1, remaining));
    pollfd item{fd, events, 0};
    const int rc = ::poll(&item, 1, milliseconds);
    if (rc < 0 && errno == EINTR) continue;
    if (rc < 0) throw std::runtime_error("poll failed: " + std::string(std::strerror(errno)));
    if (rc == 0) continue;
    require(!(item.revents & POLLNVAL), "invalid socket");
    if (item.revents & (events | POLLHUP | POLLERR)) return;
  }
}

void transfer(int fd, std::uint8_t* data, std::size_t size, bool sending,
              Deadline deadline) {
  std::size_t done = 0;
  while (done < size) {
    wait_ready(fd, sending ? POLLOUT : POLLIN, deadline);
    const ssize_t n = sending
        ? ::send(fd, data + done, size - done, MSG_DONTWAIT | MSG_NOSIGNAL)
        : ::recv(fd, data + done, size - done, MSG_DONTWAIT);
    if (n > 0) {
      done += static_cast<std::size_t>(n);
    } else if (n == 0) {
      throw std::runtime_error("worker connection closed");
    } else if (errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
      if (errno == ECONNRESET || errno == EPIPE)
        throw std::runtime_error("worker connection closed: " + std::string(std::strerror(errno)));
      throw std::runtime_error("socket transfer failed: " + std::string(std::strerror(errno)));
    }
  }
}

void send_bytes(int fd, std::vector<std::uint8_t> bytes, Deadline deadline) {
  transfer(fd, bytes.data(), bytes.size(), true, deadline);
}

Frame receive_frame(int fd, Deadline deadline) {
  std::vector<std::uint8_t> bytes(kHeaderBytes);
  transfer(fd, bytes.data(), bytes.size(), false, deadline);
  validate_header(bytes);
  const auto payload = get_u32(bytes, 32);
  bytes.resize(kHeaderBytes + payload);
  if (payload) transfer(fd, bytes.data() + kHeaderBytes, payload, false, deadline);
  return decode_frame(bytes);
}

MoeRoutePlan make_plan(const Input& in) {
  require(in.experiment != 0, "invalid experiment id");
  require(in.tokens.size() <= kMaxTokens && !in.owners.empty() &&
          in.owners.size() <= kMaxExperts, "input exceeds limits");
  require(in.top_k > 0 && in.top_k <= kMaxTopK &&
          in.top_k <= in.owners.size(), "invalid top-k");
  require(in.timeout_ms >= 10 && in.timeout_ms <= 30000, "invalid timeout");
  for (auto value : in.tokens)
    require(value >= -10000 && value <= 10000, "synthetic input out of range");
  const bool tensor = in.hidden_size != 0;
  if (tensor) {
    require(in.hidden_size <= kMaxHidden && in.intermediate_size > 0 &&
            in.intermediate_size <= kMaxIntermediate &&
            in.activations.size() == in.tokens.size() * in.hidden_size,
            "invalid tensor dimensions");
    for (float value : in.activations)
      require(std::isfinite(value), "non-finite activation");
    std::vector<bool> experts(in.owners.size(), false);
    const std::size_t matrix_size =
        static_cast<std::size_t>(in.hidden_size) * in.intermediate_size;
    for (const auto& weight : in.weights) {
      require(weight.expert < in.owners.size() && !experts[weight.expert] &&
              weight.gate.size() == matrix_size && weight.up.size() == matrix_size &&
              weight.down.size() == matrix_size, "invalid expert weights");
      experts[weight.expert] = true;
      for (const auto* matrix : {&weight.gate, &weight.up, &weight.down})
        for (float value : *matrix)
          require(std::isfinite(value), "non-finite expert weight");
    }
  } else {
    require(in.intermediate_size == 0 && in.activations.empty() && in.weights.empty(),
            "invalid scalar input");
  }
  auto plan = littlebit::distributed::plan_moe_routes(
      in.logits, in.tokens.size(), in.owners.size(), in.top_k, in.owners, kWorkers);
  if (tensor) {
    for (const auto& route : plan.routes) {
      const auto it = std::find_if(in.weights.begin(), in.weights.end(),
                                   [&](const ExpertWeights& value) {
                                     return value.expert == route.expert;
                                   });
      require(it != in.weights.end(), "missing routed expert weights");
    }
  }
  return plan;
}

std::int32_t expert_value(std::int32_t value, std::uint32_t expert,
                          std::uint32_t token) {
  return value * 2 + static_cast<std::int32_t>(expert * 17 + token);
}

std::vector<float> expert_tensor(const Input& in, std::uint32_t expert,
                                 const float* activation) {
  const auto it = std::find_if(in.weights.begin(), in.weights.end(),
                               [&](const ExpertWeights& value) {
                                 return value.expert == expert;
                               });
  require(it != in.weights.end(), "missing expert weights");
  const auto hidden = static_cast<std::size_t>(in.hidden_size);
  const auto intermediate = static_cast<std::size_t>(in.intermediate_size);
  std::vector<float> result(hidden);
  expert_compute(it->gate.data(), it->up.data(), it->down.data(), activation,
                 hidden, intermediate, result.data());
  return result;
}

void expert_compute_impl(const float* gate_weights, const float* up_weights,
                         const float* down_weights, const float* activation,
                         std::size_t hidden, std::size_t intermediate, float* result) {
  std::vector<float> gated(intermediate);
  for (std::size_t row = 0; row < intermediate; ++row) {
    float gate = 0.0f;
    float up = 0.0f;
    for (std::size_t col = 0; col < hidden; ++col) {
      gate += gate_weights[row * hidden + col] * activation[col];
      up += up_weights[row * hidden + col] * activation[col];
    }
    gated[row] = (gate / (1.0f + std::exp(-std::clamp(gate, -80.0f, 80.0f)))) * up;
  }
  for (std::size_t row = 0; row < hidden; ++row) {
    float value = 0.0f;
    for (std::size_t col = 0; col < intermediate; ++col)
      value += down_weights[row * intermediate + col] * gated[col];
    require(std::isfinite(value), "non-finite expert result");
    result[row] = value;
  }
}

std::vector<float> combine(const Input& in, const MoeRoutePlan& plan,
                           const std::vector<std::int32_t>& values) {
  require(values.size() == plan.routes.size(), "missing route values");
  std::vector<float> out(in.tokens.size(), 0.0f);
  for (std::size_t i = 0; i < plan.routes.size(); ++i) {
    const auto& route = plan.routes[i];
    out[route.token] += route.weight * static_cast<float>(values[i]);
  }
  return out;
}

bool close_except(int keep) {
#if defined(__linux__) && defined(SYS_close_range)
  const bool low = keep == 0 ||
      ::syscall(SYS_close_range, 0u, static_cast<unsigned>(keep - 1), 0u) == 0;
  const bool high = ::syscall(SYS_close_range, static_cast<unsigned>(keep) + 1u,
                              UINT_MAX, 0u) == 0;
  if (low && high) return true;
#endif
  for (const char* path : {"/proc/self/fd", "/dev/fd"}) {
    DIR* directory = ::opendir(path);
    if (!directory) continue;
    bool ok = true;
    bool saw_socket = false;
    bool saw_directory = false;
    for (;;) {
      errno = 0;
      const dirent* entry = ::readdir(directory);
      if (!entry) {
        if (errno != 0) ok = false;
        break;
      }
      char* end = nullptr;
      errno = 0;
      const long value = std::strtol(entry->d_name, &end, 10);
      if (errno != 0 || end == entry->d_name || *end != '\0' ||
          value < 0 || value > INT_MAX) continue;
      const int fd = static_cast<int>(value);
      if (fd == keep) saw_socket = true;
      if (fd == ::dirfd(directory)) saw_directory = true;
      if (fd != keep && fd != ::dirfd(directory) &&
          ::close(fd) < 0 && errno != EBADF) {
        ok = false;
        break;
      }
    }
    if (::closedir(directory) != 0) ok = false;
    return ok && saw_socket && saw_directory;
  }
  return false;
}

bool set_parent_death(pid_t parent) {
#ifdef __linux__
  if (::prctl(PR_SET_PDEATHSIG, SIGKILL) != 0) return false;
#endif
  return ::getppid() == parent;
}

void worker_loop(int fd, std::uint32_t rank, const Input& in,
                 const MoeRoutePlan& plan, FaultInjection fault) {
  std::vector<bool> seen_experts(in.owners.size(), false);
  std::vector<bool> seen_routes(kMaxRoutes, false);
  bool injected = false;
  for (;;) {
    const auto deadline = Clock::now() + std::chrono::seconds(60);
    Frame frame = receive_frame(fd, deadline);
    require(frame.experiment == in.experiment && frame.worker == rank,
            "worker received wrong experiment or worker");
    if (frame.type == Type::Stop) {
      for (std::size_t expert = 0; expert < in.owners.size(); ++expert)
        require(in.owners[expert] != rank || seen_experts[expert],
                "stop before all owned experts");
      if (fault.kind == Fault::ExtraAfterStop && fault.worker == rank) {
        Frame extra{Type::Result, in.experiment, 1, rank, 0, 0, {}};
        send_bytes(fd, encode_frame(extra), deadline);
      }
      frame.type = Type::Stopped;
      send_bytes(fd, encode_frame(frame), deadline);
      return;
    }
    const bool tensor = in.hidden_size != 0;
    require(frame.type == (tensor ? Type::TensorWork : Type::Work) &&
            frame.width == in.hidden_size && frame.expert < in.owners.size() &&
            in.owners[frame.expert] == rank && !seen_experts[frame.expert],
            "worker received unexpected expert");
    require(frame.records.size() == plan.expert_offsets[frame.expert + 1] -
            plan.expert_offsets[frame.expert], "worker received incomplete expert batch");
    std::vector<bool> seen_tokens(in.tokens.size(), false);
    for (const auto& record : frame.records) {
      require(record.route < plan.routes.size() &&
              !seen_routes[record.route] && record.token < in.tokens.size() &&
              !seen_tokens[record.token] &&
              plan.routes[record.route].expert == frame.expert &&
              plan.routes[record.route].token == record.token,
              "invalid or duplicate work record");
      if (tensor) {
        require(record.tensor.size() == in.hidden_size, "invalid work tensor");
        for (std::size_t col = 0; col < in.hidden_size; ++col)
          require(float_bits(record.tensor[col]) ==
                  float_bits(in.activations[record.token * in.hidden_size + col]),
                  "altered work tensor");
      } else {
        require(record.value == in.tokens[record.token], "invalid work value");
      }
      seen_tokens[record.token] = true;
    }
    seen_experts[frame.expert] = true;
    for (auto& record : frame.records) {
      seen_routes[record.route] = true;
      if (tensor)
        record.tensor = expert_tensor(in, frame.expert, record.tensor.data());
      else
        record.value = expert_value(record.value, frame.expert, record.token);
    }
    frame.type = tensor ? Type::TensorResult : Type::Result;
    const bool inject = !injected && rank == fault.worker &&
                        fault.kind != Fault::None && !frame.records.empty();
    if (inject) {
      injected = true;
      if (fault.kind == Fault::Exit) ::_exit(23);
      if (fault.kind == Fault::Timeout) {
        if (fault.notify_fd >= 0) {
          Frame deferred{Type::Deferred, frame.experiment, frame.request, rank,
                         frame.expert, 0, {}};
          send_bytes(fd, encode_frame(deferred), deadline);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(in.timeout_ms + 1000));
      }
      if (fault.kind == Fault::Missing) frame.records.pop_back();
      if (fault.kind == Fault::WrongResultValue) {
        if (tensor) frame.records.front().tensor.front() += 1.0f;
        else ++frame.records.front().value;
      }
      if (fault.kind == Fault::Reorder) {
        Frame deferred{Type::Deferred, frame.experiment, frame.request, rank,
                       frame.expert, 0, {}};
        send_bytes(fd, encode_frame(deferred), deadline);
        const auto resume = receive_frame(fd, deadline);
        require(resume.type == Type::Resume && resume.experiment == frame.experiment &&
                resume.request == frame.request && resume.worker == rank &&
                resume.expert == frame.expert, "invalid test resume");
      }
    }
    auto encoded = encode_frame(frame);
    if (inject && fault.kind == Fault::Duplicate) {
      if (frame.records.size() == 1) {
        frame.records.push_back(frame.records.front());
        frame.records.back().route = (frame.records.front().route + 1) % kMaxRoutes;
        encoded = encode_frame(frame);
      }
      const auto record_bytes = tensor ? 8 + 4 * frame.width : kRecordBytes;
      std::copy_n(encoded.begin() + kHeaderBytes, 4,
                  encoded.begin() + kHeaderBytes + record_bytes);
    }
    if (inject && fault.kind == Fault::WrongOwner)
      encoded[20] = static_cast<std::uint8_t>((rank + 1) % kWorkers);
    if (inject && fault.kind == Fault::UnexpectedRoute) {
      encoded[kHeaderBytes] = 0xff;
      encoded[kHeaderBytes + 1] = 0x01;
      encoded[kHeaderBytes + 2] = 0;
      encoded[kHeaderBytes + 3] = 0;
    }
    send_bytes(fd, std::move(encoded), deadline);
  }
}

using FrameHandler = std::function<bool(std::uint32_t, const Frame&)>;

void collect_frames(const std::array<int, kWorkers>& sockets,
                    std::array<bool, kWorkers> active,
                    const std::array<Deadline, kWorkers>& deadlines,
                    const FrameHandler& handle) {
  std::array<std::vector<std::uint8_t>, kWorkers> buffers;
  std::array<bool, kWorkers> headers{};
  for (auto& bytes : buffers) bytes.resize(kHeaderBytes);
  std::array<std::size_t, kWorkers> used{};
  while (std::any_of(active.begin(), active.end(), [](bool value) { return value; })) {
    std::array<pollfd, kWorkers> items{};
    Deadline earliest = Deadline::max();
    for (std::size_t rank = 0; rank < kWorkers; ++rank) {
      items[rank] = {active[rank] ? sockets[rank] : -1, POLLIN, 0};
      if (active[rank]) earliest = std::min(earliest, deadlines[rank]);
    }
    const auto now = Clock::now();
    const int timeout = now >= earliest ? 0 : static_cast<int>(
        std::chrono::ceil<std::chrono::milliseconds>(earliest - now).count());
    const int ready = ::poll(items.data(), items.size(), timeout);
    if (ready < 0 && errno == EINTR) continue;
    if (ready < 0)
      throw std::runtime_error("poll failed: " + std::string(std::strerror(errno)));
    for (std::uint32_t rank = 0; rank < kWorkers; ++rank) {
      if (!active[rank]) continue;
      require(!(items[rank].revents & POLLNVAL), "invalid socket");
      if (!(items[rank].revents & (POLLIN | POLLHUP | POLLERR))) continue;
      auto& bytes = buffers[rank];
      for (;;) {
        const ssize_t count = ::recv(sockets[rank], bytes.data() + used[rank],
                                     bytes.size() - used[rank], MSG_DONTWAIT);
        if (count > 0) {
          used[rank] += static_cast<std::size_t>(count);
          if (used[rank] != bytes.size()) continue;
          if (!headers[rank]) {
            validate_header(bytes);
            headers[rank] = true;
            bytes.resize(kHeaderBytes + get_u32(bytes, 32));
            if (used[rank] != bytes.size()) continue;
          }
          const auto frame = decode_frame(bytes);
          active[rank] = !handle(rank, frame);
          used[rank] = 0;
          headers[rank] = false;
          bytes.resize(kHeaderBytes);
          break;
        }
        if (count == 0) throw std::runtime_error("worker connection closed");
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        if (errno == ECONNRESET)
          throw std::runtime_error("worker connection closed: " +
                                   std::string(std::strerror(errno)));
        throw std::runtime_error("socket receive failed: " +
                                 std::string(std::strerror(errno)));
      }
    }
    bool expired = false;
    std::array<pollfd, kWorkers> expired_items{};
    for (std::size_t rank = 0; rank < kWorkers; ++rank) {
      const bool is_expired = active[rank] && Clock::now() >= deadlines[rank];
      expired |= is_expired;
      expired_items[rank] = {is_expired ? sockets[rank] : -1, POLLIN, 0};
    }
    if (expired) {
      const int pending = ::poll(expired_items.data(), expired_items.size(), 0);
      if (pending < 0 && errno == EINTR) continue;
      if (pending < 0)
        throw std::runtime_error("poll failed: " + std::string(std::strerror(errno)));
      if (pending == 0) throw std::runtime_error("worker response timeout");
    }
  }
}

class Workers {
 public:
  Workers() { pids_.fill(-1); }
  Workers(const Workers&) = delete;
  Workers& operator=(const Workers&) = delete;
  ~Workers() {
    if (!cleanup()) std::cerr << "worker cleanup incomplete\n";
  }

  bool cleanup() {
    for (auto& fd : sockets_) fd.reset();
    bool complete = true;
    for (auto& pid : pids_) {
      if (!stop_child(pid, false)) complete = false;
    }
    return complete;
  }

  void start(const Input& in, const MoeRoutePlan& plan, FaultInjection fault) {
    const pid_t parent_pid = ::getpid();
    for (std::uint32_t rank = 0; rank < kWorkers; ++rank) {
      int fds[2];
      if (::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0)
        throw std::runtime_error("socketpair failed: " + std::string(std::strerror(errno)));
      UniqueFd parent(fds[0]);
      UniqueFd child(fds[1]);
      const pid_t pid = ::fork();
      if (pid < 0) throw std::runtime_error("fork failed: " + std::string(std::strerror(errno)));
      if (pid == 0) {
        if (!set_parent_death(parent_pid) || !close_except(child.get())) ::_exit(1);
        try {
          if (fault.kind == Fault::CheckFd) {
            require(fault.inspect_fd >= 0, "missing isolation test descriptor");
            errno = 0;
            require(::fcntl(fault.inspect_fd, F_GETFD) < 0 && errno == EBADF,
                    "worker inherited unrelated descriptor");
          }
          worker_loop(child.get(), rank, in, plan, fault);
          ::_exit(0);
        } catch (const std::exception&) {
          ::_exit(1);
        }
      }
      pids_[rank] = pid;
      sockets_[rank] = std::move(parent);
      child.reset();
      if (fault.notify_fd >= 0) {
        if (rank == fault.pause_before_notice) {
          send_bytes(fault.notify_fd, {2},
                     Clock::now() + std::chrono::milliseconds(in.timeout_ms));
          std::this_thread::sleep_for(std::chrono::milliseconds(in.timeout_ms + 1000));
        }
        require(rank != fault.fail_after_notices, "injected startup notification failure");
        std::vector<std::uint8_t> notice;
        put_u32(notice, rank);
        put_u32(notice, static_cast<std::uint32_t>(pid));
        send_bytes(fault.notify_fd, std::move(notice),
                   Clock::now() + std::chrono::milliseconds(in.timeout_ms));
      }
    }
  }

  int socket(std::size_t rank) const { return sockets_[rank].get(); }
  void finish(const Input& in, Metrics* metrics) {
    const auto deadline = Clock::now() + std::chrono::milliseconds(in.timeout_ms);
    std::array<int, kWorkers> fds{};
    std::array<bool, kWorkers> active{};
    std::array<Deadline, kWorkers> deadlines{};
    for (std::uint32_t rank = 0; rank < kWorkers; ++rank) {
      fds[rank] = socket(rank);
      active[rank] = true;
      deadlines[rank] = deadline;
      auto bytes = encode_frame({Type::Stop, in.experiment, 0, rank, kNoExpert, 0, {}});
      if (metrics) {
        metrics->sent_bytes += bytes.size();
        ++metrics->sent_frames;
      }
      send_bytes(socket(rank), std::move(bytes), deadline);
    }
    collect_frames(fds, active, deadlines, [&](std::uint32_t rank, const Frame& ack) {
      require(ack.type == Type::Stopped && ack.experiment == in.experiment &&
              ack.worker == rank, "unexpected shutdown response");
      if (metrics) {
        metrics->received_bytes += kHeaderBytes;
        ++metrics->received_frames;
      }
      return true;
    });
    for (std::size_t rank = 0; rank < kWorkers; ++rank) {
      auto& pid = pids_[rank];
      int status = 0;
      for (;;) {
        const pid_t result = ::waitpid(pid, &status, WNOHANG);
        if (result == pid) {
          pid = -1;
          require(WIFEXITED(status) && WEXITSTATUS(status) == 0, "worker failed");
          break;
        }
        if (result < 0 && errno == EINTR) continue;
        if (result < 0) {
          if (errno == ECHILD) pid = -1;
          throw std::runtime_error("waitpid failed");
        }
        require(Clock::now() < deadline, "worker shutdown timeout");
        ::poll(nullptr, 0, 1);
      }
      std::uint8_t trailing;
      const ssize_t count = ::recv(socket(rank), &trailing, 1, MSG_DONTWAIT);
      require(count == 0, "unexpected trailing worker data");
      sockets_[rank].reset();
    }
  }

 private:
  std::array<UniqueFd, kWorkers> sockets_;
  std::array<pid_t, kWorkers> pids_;
};

} // namespace

void expert_compute(const float* gate, const float* up, const float* down,
                    const float* activation, std::size_t hidden,
                    std::size_t intermediate, float* output) {
  require(gate && up && down && activation && output && hidden > 0 &&
          hidden <= kMaxHidden && intermediate > 0 && intermediate <= kMaxIntermediate,
          "invalid expert dimensions");
  expert_compute_impl(gate, up, down, activation, hidden, intermediate, output);
}

std::vector<std::uint8_t> encode_frame(const Frame& frame) {
  require(frame.records.size() <= kMaxTokens, "too many records");
  const bool tensor = tensor_type(frame.type);
  require(tensor ? frame.width > 0 && frame.width <= kMaxHidden : frame.width == 0,
          "invalid tensor width");
  const std::size_t record_bytes = tensor ? 8 + 4 * frame.width : kRecordBytes;
  std::vector<std::uint8_t> out;
  out.reserve(kHeaderBytes + frame.records.size() * record_bytes);
  put_u32(out, kMagic);
  put_u32(out, kVersion);
  put_u32(out, static_cast<std::uint32_t>(frame.type));
  put_u32(out, frame.experiment);
  put_u32(out, frame.request);
  put_u32(out, frame.worker);
  put_u32(out, frame.expert);
  put_u32(out, static_cast<std::uint32_t>(frame.records.size()));
  put_u32(out, static_cast<std::uint32_t>(frame.records.size() * record_bytes));
  put_u32(out, frame.status);
  put_u32(out, frame.width);
  for (const auto& record : frame.records) {
    put_u32(out, record.route);
    put_u32(out, record.token);
    if (tensor) {
      require(record.tensor.size() == frame.width, "invalid tensor record");
      for (float value : record.tensor) {
        require(std::isfinite(value), "non-finite tensor value");
        put_u32(out, float_bits(value));
      }
    } else {
      require(record.tensor.empty(), "unexpected tensor record");
      put_u32(out, unsigned_bits(record.value));
    }
  }
  (void)decode_frame(out);
  return out;
}

Frame decode_frame(const std::vector<std::uint8_t>& bytes) {
  validate_header(bytes);
  const auto count = get_u32(bytes, 28);
  require(bytes.size() == kHeaderBytes + get_u32(bytes, 32), "truncated or trailing payload");
  Frame frame{static_cast<Type>(get_u32(bytes, 8)), get_u32(bytes, 12),
              get_u32(bytes, 16), get_u32(bytes, 20), get_u32(bytes, 24),
              get_u32(bytes, 36), {}};
  frame.width = get_u32(bytes, 40);
  const bool tensor = tensor_type(frame.type);
  const std::size_t record_bytes = tensor ? 8 + 4 * frame.width : kRecordBytes;
  std::vector<bool> seen(kMaxRoutes, false);
  for (std::uint32_t i = 0; i < count; ++i) {
    const auto pos = kHeaderBytes + i * record_bytes;
    Record record{get_u32(bytes, pos), get_u32(bytes, pos + 4), 0};
    if (tensor) {
      record.tensor.reserve(frame.width);
      for (std::uint32_t col = 0; col < frame.width; ++col) {
        const float value = bits_float(get_u32(bytes, pos + 8 + col * 4));
        require(std::isfinite(value), "non-finite tensor value");
        record.tensor.push_back(value);
      }
    } else {
      record.value = signed_bits(get_u32(bytes, pos + 8));
    }
    require(record.route < kMaxRoutes && !seen[record.route] &&
            record.token < kMaxTokens, "invalid or duplicate route");
    seen[record.route] = true;
    frame.records.push_back(record);
  }
  return frame;
}

std::vector<float> reference(const Input& in) {
  const auto plan = make_plan(in);
  if (in.hidden_size != 0) {
    std::vector<float> output(in.activations.size(), 0.0f);
    for (const auto& route : plan.routes) {
      const auto offset = route.token * in.hidden_size;
      const auto value = expert_tensor(in, static_cast<std::uint32_t>(route.expert),
                                       in.activations.data() + offset);
      for (std::size_t col = 0; col < in.hidden_size; ++col)
        output[offset + col] += route.weight * value[col];
    }
    return output;
  }
  std::vector<std::int32_t> values;
  values.reserve(plan.routes.size());
  for (const auto& route : plan.routes)
    values.push_back(expert_value(in.tokens[route.token],
                                  static_cast<std::uint32_t>(route.expert),
                                  static_cast<std::uint32_t>(route.token)));
  return combine(in, plan, values);
}

std::vector<float> run(const Input& in, FaultInjection fault,
                       std::vector<std::uint32_t>* completion_order,
                       Metrics* metrics, std::vector<float>* route_values) {
  const auto plan_begin = Clock::now();
  const auto plan = make_plan(in);
  if (metrics) {
    *metrics = {};
    metrics->plan_seconds = std::chrono::duration<double>(Clock::now() - plan_begin).count();
  }
  require(!route_values || in.hidden_size != 0, "route values require tensor mode");
  require(fault.worker < kWorkers, "invalid fault worker");
  struct sigaction action{};
  require(::sigaction(SIGCHLD, nullptr, &action) == 0 &&
          action.sa_handler == SIG_DFL && !(action.sa_flags & SA_NOCLDWAIT),
          "experiment requires default SIGCHLD handling");
  std::array<std::vector<std::uint32_t>, kWorkers> experts;
  for (std::size_t expert = 0; expert < in.owners.size(); ++expert)
    experts[in.owners[expert]].push_back(static_cast<std::uint32_t>(expert));
  Workers workers;
  workers.start(in, plan, fault);
  std::vector<std::int32_t> values(plan.routes.size());
  std::vector<float> tensor_values(plan.routes.size() * in.hidden_size);
  std::vector<bool> seen(plan.routes.size(), false);
  std::vector<std::uint32_t> order;
  std::array<std::size_t, kWorkers> next{};
  bool injected_work = false;
  for (;;) {
    std::array<bool, kWorkers> active{};
    std::array<Deadline, kWorkers> deadlines{};
    std::array<int, kWorkers> fds{};
    std::array<std::uint32_t, kWorkers> round_experts{};
    bool any = false;
    for (std::uint32_t rank = 0; rank < kWorkers; ++rank) {
      fds[rank] = workers.socket(rank);
      if (next[rank] == experts[rank].size()) continue;
      any = active[rank] = true;
      const auto expert = experts[rank][next[rank]];
      round_experts[rank] = expert;
      Frame work{in.hidden_size ? Type::TensorWork : Type::Work,
                 in.experiment, expert + 1, rank, expert, 0, {}};
      work.width = in.hidden_size;
      for (std::size_t i = plan.expert_offsets[expert];
           i < plan.expert_offsets[expert + 1]; ++i) {
        const auto token = plan.routes[i].token;
        Record record{static_cast<std::uint32_t>(i),
                      static_cast<std::uint32_t>(token), in.tokens[token]};
        if (in.hidden_size) {
          const auto begin = in.activations.begin() + token * in.hidden_size;
          record.tensor.assign(begin, begin + in.hidden_size);
        }
        work.records.push_back(std::move(record));
      }
      deadlines[rank] = Clock::now() + std::chrono::milliseconds(in.timeout_ms);
      const auto send_begin = Clock::now();
      auto bytes = encode_frame(work);
      const bool inject = !injected_work && rank == fault.worker &&
                          !work.records.empty() &&
                          (fault.kind == Fault::BadWorkVersion ||
                           fault.kind == Fault::WrongWorkOwner ||
                           fault.kind == Fault::WrongWorkExpert ||
                           fault.kind == Fault::WrongWorkRoute ||
                           fault.kind == Fault::WrongWorkToken ||
                           fault.kind == Fault::WrongWorkValue ||
                           fault.kind == Fault::TruncatedWork);
      if (inject) {
        injected_work = true;
        if (fault.kind == Fault::BadWorkVersion) bytes[4] = kVersion + 1;
        if (fault.kind == Fault::WrongWorkOwner)
          bytes[20] = static_cast<std::uint8_t>((rank + 1) % kWorkers);
        if (fault.kind == Fault::WrongWorkExpert) {
          std::size_t other = 0;
          while (other < in.owners.size() && in.owners[other] == rank) ++other;
          require(other < in.owners.size(), "fault requires another owner");
          bytes[16] = static_cast<std::uint8_t>(other + 1);
          bytes[24] = static_cast<std::uint8_t>(other);
        }
        if (fault.kind == Fault::WrongWorkRoute) {
          std::size_t other = 0;
          while (other < plan.routes.size() && plan.routes[other].expert == expert) ++other;
          require(other < plan.routes.size(), "fault requires another routed expert");
          overwrite_u32(bytes, kHeaderBytes, static_cast<std::uint32_t>(other));
        }
        if (fault.kind == Fault::WrongWorkToken) {
          require(in.tokens.size() > 1, "fault requires another token");
          overwrite_u32(bytes, kHeaderBytes + 4,
                        (work.records.front().token + 1) % in.tokens.size());
        }
        if (fault.kind == Fault::WrongWorkValue)
          bytes[kHeaderBytes + 8] ^= 1;
        if (fault.kind == Fault::TruncatedWork) bytes.resize(kHeaderBytes + 1);
      }
      if (metrics) {
        metrics->sent_bytes += bytes.size();
        ++metrics->sent_frames;
      }
      send_bytes(workers.socket(rank), std::move(bytes), deadlines[rank]);
      if (metrics)
        metrics->encode_send_seconds +=
            std::chrono::duration<double>(Clock::now() - send_begin).count();
      if (inject && fault.kind == Fault::TruncatedWork)
        require(::shutdown(workers.socket(rank), SHUT_WR) == 0, "shutdown failed");
    }
    if (!any) break;
    bool deferred = false;
    std::array<bool, kWorkers> peer_done{};
    bool resumed = false;
    auto maybe_resume = [&] {
      if (fault.kind != Fault::Reorder || !deferred || resumed) return;
      for (std::size_t rank = 0; rank < kWorkers; ++rank) {
        if (!active[rank] || rank == fault.worker) continue;
        const auto expert = round_experts[rank];
        if (plan.expert_offsets[expert] != plan.expert_offsets[expert + 1] &&
            !peer_done[rank]) return;
      }
      const auto rank = fault.worker;
      const auto expert = experts[rank][next[rank]];
      auto bytes = encode_frame({Type::Resume, in.experiment, expert + 1,
                                 rank, expert, 0, {}});
      if (metrics) {
        metrics->sent_bytes += bytes.size();
        ++metrics->sent_frames;
      }
      send_bytes(fds[rank], std::move(bytes), deadlines[rank]);
      resumed = true;
    };
    const auto collect_begin = Clock::now();
    collect_frames(fds, active, deadlines, [&](std::uint32_t rank, const Frame& result) {
      if (metrics) {
        metrics->received_bytes += kHeaderBytes + result.records.size() *
            (tensor_type(result.type) ? 8 + 4 * result.width : kRecordBytes);
        ++metrics->received_frames;
      }
      const auto expert = experts[rank][next[rank]];
      if (result.type == Type::Deferred) {
        require((fault.kind == Fault::Reorder ||
                 (fault.kind == Fault::Timeout && fault.notify_fd >= 0)) &&
                rank == fault.worker && !deferred &&
                result.experiment == in.experiment && result.request == expert + 1 &&
                result.worker == rank && result.expert == expert,
                "unexpected deferred response");
        deferred = true;
        if (fault.kind == Fault::Timeout)
          send_bytes(fault.notify_fd, {1}, deadlines[rank]);
        else
          maybe_resume();
        return false;
      }
      require(result.type == (in.hidden_size ? Type::TensorResult : Type::Result) &&
              result.width == in.hidden_size && result.experiment == in.experiment &&
              result.request == expert + 1 && result.worker == rank &&
              result.expert == expert && in.owners[expert] == rank,
              "unexpected response identity");
      require(result.records.size() == plan.expert_offsets[expert + 1] -
              plan.expert_offsets[expert], "missing or extra route results");
      for (const auto& record : result.records) {
        const auto id = record.route;
        require(id < plan.routes.size() && !seen[id] &&
                plan.routes[id].expert == expert &&
                plan.routes[id].token == record.token &&
                (in.hidden_size || record.value ==
                 expert_value(in.tokens[record.token], expert, record.token)),
                "unexpected or duplicate route result");
        seen[id] = true;
        if (in.hidden_size) {
          std::copy(record.tensor.begin(), record.tensor.end(),
                    tensor_values.begin() + id * in.hidden_size);
        } else {
          values[id] = record.value;
        }
      }
      ++next[rank];
      order.push_back(rank);
      if (rank != fault.worker && !result.records.empty()) peer_done[rank] = true;
      maybe_resume();
      return true;
    });
    if (metrics)
      metrics->collect_seconds +=
          std::chrono::duration<double>(Clock::now() - collect_begin).count();
  }
  require(std::all_of(seen.begin(), seen.end(), [](bool value) { return value; }),
          "missing route results");
  const auto shutdown_begin = Clock::now();
  workers.finish(in, metrics);
  if (metrics)
    metrics->shutdown_seconds =
        std::chrono::duration<double>(Clock::now() - shutdown_begin).count();
  if (completion_order) *completion_order = std::move(order);
  const auto aggregation_begin = Clock::now();
  if (in.hidden_size) {
    std::vector<float> output(in.activations.size(), 0.0f);
    for (std::size_t i = 0; i < plan.routes.size(); ++i) {
      const auto& route = plan.routes[i];
      for (std::size_t col = 0; col < in.hidden_size; ++col)
        output[route.token * in.hidden_size + col] +=
            route.weight * tensor_values[i * in.hidden_size + col];
    }
    if (route_values) *route_values = std::move(tensor_values);
    if (metrics)
      metrics->aggregation_seconds =
          std::chrono::duration<double>(Clock::now() - aggregation_begin).count();
    return output;
  }
  auto output = combine(in, plan, values);
  if (metrics)
    metrics->aggregation_seconds =
        std::chrono::duration<double>(Clock::now() - aggregation_begin).count();
  return output;
}

} // namespace moe_experiment
