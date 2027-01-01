#include "experiment.h"
#include "child_cleanup.h"

#include "common/distributed/socket.h"

#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#ifdef __linux__
#include <sys/prctl.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace moe_experiment;
using littlebit::distributed::UniqueFd;

void check(bool value, const char* message) {
  if (!value) throw std::runtime_error(message);
}

template <typename F>
void rejects(F action, const std::string& expected) {
  try {
    action();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(expected) != std::string::npos) return;
    throw std::runtime_error("unexpected error: " + std::string(e.what()) +
                             "; expected: " + expected);
  }
  throw std::runtime_error("expected rejection: " + expected);
}

Input example(const std::vector<std::size_t>& owners) {
  Input in;
  in.tokens = {2, -3, 5, 7};
  in.owners = owners;
  in.top_k = 2;
  in.timeout_ms = 2000;
  in.logits = {
      8, 7, 0, 0, 0, 0, 0, 0,
      8, 7, 0, 0, 0, 0, 0, 0,
      0, 0, 8, 7, 0, 0, 0, 0,
      0, 0, 0, 0, 8, 7, 0, 0,
  };
  return in;
}

void parity(const Input& input) {
  check(run(input) == reference(input), "distributed output differs from reference");
}

void write_u32(std::vector<std::uint8_t>& bytes, std::size_t offset,
               std::uint32_t value) {
  for (unsigned i = 0; i < 4; ++i)
    bytes[offset + i] = static_cast<std::uint8_t>(value >> (8 * i));
}

void protocol_tests() {
  const Frame frame{Type::Work, 1, 1, 0, 0, 0, {{0, 0, -4}, {1, 1, 7}}};
  const auto good = encode_frame(frame);
  const auto decoded = decode_frame(good);
  check(decoded.records.size() == 2 && decoded.records[0].value == -4,
        "protocol round trip failed");

  auto bytes = good;
  bytes.resize(kHeaderBytes - 1);
  rejects([&] { (void)decode_frame(bytes); }, "truncated header");
  bytes = good;
  bytes.pop_back();
  rejects([&] { (void)decode_frame(bytes); }, "truncated or trailing payload");
  bytes = good;
  bytes.push_back(0);
  rejects([&] { (void)decode_frame(bytes); }, "truncated or trailing payload");
  bytes = good;
  write_u32(bytes, 0, 0);
  rejects([&] { (void)decode_frame(bytes); }, "bad magic");
  bytes = good;
  write_u32(bytes, 4, kVersion + 1);
  rejects([&] { (void)decode_frame(bytes); }, "unsupported version");
  bytes = good;
  write_u32(bytes, 8, 999);
  rejects([&] { (void)decode_frame(bytes); }, "unknown message type");
  bytes = good;
  write_u32(bytes, 20, kWorkers);
  rejects([&] { (void)decode_frame(bytes); }, "invalid worker id");
  bytes = good;
  write_u32(bytes, 24, kMaxExperts);
  rejects([&] { (void)decode_frame(bytes); }, "invalid expert or request id");
  bytes = good;
  write_u32(bytes, 28, kMaxTokens + 1);
  rejects([&] { (void)decode_frame(bytes); }, "invalid payload length");
  bytes = good;
  write_u32(bytes, 32, kRecordBytes);
  rejects([&] { (void)decode_frame(bytes); }, "invalid payload length");
  bytes = good;
  write_u32(bytes, 32, 0xffffffffu);
  rejects([&] { (void)decode_frame(bytes); }, "invalid payload length");
  bytes = good;
  write_u32(bytes, 36, 1);
  rejects([&] { (void)decode_frame(bytes); }, "non-success or invalid status");
  bytes = good;
  std::copy_n(bytes.begin() + kHeaderBytes, 4,
              bytes.begin() + kHeaderBytes + kRecordBytes);
  rejects([&] { (void)decode_frame(bytes); }, "invalid or duplicate route");

  Frame tensor{Type::TensorWork, 1, 1, 0, 0, 0, {{0, 0, 0, {1.5f, -2.0f}}}};
  tensor.width = 2;
  bytes = encode_frame(tensor);
  check(decode_frame(bytes).records.at(0).tensor == std::vector<float>({1.5f, -2.0f}),
        "tensor protocol round trip failed");
  auto invalid = bytes;
  write_u32(invalid, 40, kMaxHidden + 1);
  rejects([&] { (void)decode_frame(invalid); }, "invalid tensor width");
  invalid = bytes;
  invalid.pop_back();
  rejects([&] { (void)decode_frame(invalid); }, "truncated or trailing payload");
  invalid = bytes;
  write_u32(invalid, kHeaderBytes + 8, 0x7fc00000);
  rejects([&] { (void)decode_frame(invalid); }, "non-finite tensor value");
}

void tensor_tests() {
  Input in;
  in.tokens = {0, 0};
  in.owners = {0, 1};
  in.top_k = 2;
  in.logits = {0, 0, 0, 0};
  in.hidden_size = 2;
  in.intermediate_size = 1;
  in.activations = {1, 2, -0.5f, 1.25f};
  in.weights = {
      {0, {1, 0}, {0, 1}, {1, 2}},
      {1, {0, 1}, {1, 0}, {3, -1}},
  };
  std::vector<float> expected;
  for (std::size_t token = 0; token < 2; ++token) {
    const double x = in.activations[2 * token];
    const double y = in.activations[2 * token + 1];
    const double a = x * y / (1.0 + std::exp(-x));
    const double b = y * x / (1.0 + std::exp(-y));
    expected.push_back(static_cast<float>((a + 3 * b) / 2));
    expected.push_back(static_cast<float>((2 * a - b) / 2));
  }
  const auto baseline = reference(in);
  Metrics metrics;
  std::vector<float> route_values;
  const auto actual = run(in, {}, nullptr, &metrics, &route_values);
  check(actual.size() == expected.size(), "wrong tensor output size");
  for (std::size_t i = 0; i < actual.size(); ++i)
    check(std::fabs(actual[i] - expected[i]) < 0.000001f &&
          std::fabs(baseline[i] - expected[i]) < 0.000001f,
          "tensor output differs from independent calculation");
  check(metrics.sent_frames == 6 && metrics.received_frames == 6 &&
        metrics.sent_bytes == 328 && metrics.received_bytes == 328,
        "tensor communication accounting wrong");
  const float first_expert = 2.0f / (1.0f + std::exp(-1.0f));
  float direct[2] = {};
  expert_compute(in.weights[0].gate.data(), in.weights[0].up.data(),
                 in.weights[0].down.data(), in.activations.data(), 2, 1, direct);
  check(route_values.size() == 8 &&
        std::fabs(route_values[0] - first_expert) < 0.000001f &&
        std::fabs(route_values[1] - 2 * first_expert) < 0.000001f &&
        direct[0] == route_values[0] && direct[1] == route_values[1],
        "returned per-route tensor is incorrect");
  rejects([&] { expert_compute(nullptr, direct, direct, direct, 2, 1, direct); },
          "invalid expert dimensions");
  std::vector<std::uint32_t> order;
  check(run(in, {Fault::Reorder, 0}, &order) == baseline &&
        !order.empty() && order.front() == 1, "tensor response reordering changed output");
  rejects([&] { (void)run(in, {Fault::Duplicate, 0}); }, "duplicate route");
  rejects([&] { (void)run(in, {Fault::Missing, 0}); }, "missing or extra");
  rejects([&] { (void)run(in, {Fault::WrongOwner, 0}); }, "response identity");
  check(run(in, {Fault::WrongResultValue, 0}) != baseline,
        "reference did not detect an incorrect tensor result");
  rejects([&] { (void)run(in, {Fault::WrongWorkValue, 0}); }, "connection closed");
  auto invalid = in;
  invalid.activations.pop_back();
  rejects([&] { (void)run(invalid); }, "invalid tensor dimensions");
  invalid = in;
  invalid.weights.pop_back();
  rejects([&] { (void)run(invalid); }, "missing routed expert weights");
  invalid = in;
  invalid.weights[0].gate[0] = std::numeric_limits<float>::quiet_NaN();
  rejects([&] { (void)run(invalid); }, "non-finite expert weight");
  invalid = in;
  invalid.tokens.clear();
  invalid.activations.clear();
  invalid.logits.clear();
  invalid.weights.clear();
  check(run(invalid).empty() && reference(invalid).empty(), "empty tensor batch failed");

  Input large;
  large.tokens.assign(32, 0);
  large.owners = {0};
  large.top_k = 1;
  large.logits.assign(32, 0);
  large.hidden_size = kMaxHidden;
  large.intermediate_size = 1;
  large.activations.assign(32 * kMaxHidden, 0.25f);
  large.weights = {{0, std::vector<float>(kMaxHidden, 0),
                    std::vector<float>(kMaxHidden, 0),
                    std::vector<float>(kMaxHidden, 0)}};
  check(run(large) == reference(large), "large tensor payload differs from reference");
}

void hand_calculated_tests() {
  Input top_one;
  top_one.tokens = {2, -3, 5, 7};
  top_one.owners = {2, 0, 3, 1};
  top_one.top_k = 1;
  top_one.logits = {
      0, 0, 0, 1,
      0, 0, 1, 0,
      1, 0, 0, 0,
      0, 1, 0, 0,
  };
  const std::vector<float> one_expected{55, 29, 12, 34};
  check(reference(top_one) == one_expected, "top-one reference vector wrong");
  check(run(top_one) == one_expected, "top-one distributed vector wrong");

  Input ties;
  ties.tokens = {1, -2, 4};
  ties.owners = {3, 1, 0, 2};
  ties.top_k = 2;
  ties.logits = {
      1, 1, 0, 0,
      0, 0, 1, 1,
      1, 0, 1, 0,
  };
  const std::vector<float> tied_expected{10.5f, 39.5f, 27.0f};
  check(reference(ties) == tied_expected, "tied reference vector wrong");
  check(run(ties) == tied_expected, "tied distributed vector wrong");
  std::vector<std::uint32_t> order;
  check(run(ties, {Fault::Reorder, 0}, &order) == tied_expected,
        "reordered tied vector wrong");
  check(!order.empty() && order.front() != 0, "tied responses were not reordered");

  Input unequal;
  unequal.tokens = {3};
  unequal.owners = {1, 0};
  unequal.top_k = 2;
  unequal.logits = {0.6931471805599453f, 0.0f};
  const float unequal_expected = 35.0f / 3.0f;
  check(std::fabs(reference(unequal).at(0) - unequal_expected) < 0.00001f,
        "unequal-weight reference vector wrong");
  check(std::fabs(run(unequal).at(0) - unequal_expected) < 0.00001f,
        "unequal-weight distributed vector wrong");

  check(std::numeric_limits<float>::is_iec559 &&
        std::numeric_limits<float>::digits == 24 && std::fegetround() == FE_TONEAREST,
        "order-sensitive vector requires IEEE binary32 round-to-nearest");
  // The three experts produce -1000, 20 and 1040, each weighted by float(1/3).
  volatile float a = -333.333343505859375f;
  volatile float b = 6.66666698455810546875f;
  volatile float c = 346.66668701171875f;
  volatile float forward_first = a + b;
  volatile float forward = forward_first + c;
  volatile float reverse_first = c + a;
  volatile float reverse = reverse_first + b;
  check(forward == 20.0f && reverse == 20.000011444091796875f &&
        forward != reverse, "reference vector is not order-sensitive");

  Input sensitive;
  sensitive.tokens = {-500};
  sensitive.owners.assign(121, 3);
  sensitive.owners[0] = 0;
  sensitive.owners[60] = 1;
  sensitive.owners[120] = 2;
  sensitive.logits.assign(121, -1.0f);
  sensitive.logits[0] = 0;
  sensitive.logits[60] = 0;
  sensitive.logits[120] = 0;
  sensitive.top_k = 3;
  const std::vector<float> fixed_expected{20.0f};
  check(reference(sensitive) == fixed_expected, "fixed-order reference wrong");
  check(run(sensitive) == fixed_expected, "fixed-order distributed result wrong");
  std::vector<std::uint32_t> sensitive_order;
  check(run(sensitive, {Fault::Reorder, 1}, &sensitive_order) == fixed_expected,
        "reordered result did not use fixed aggregation order");
  const auto first = std::find(sensitive_order.begin(), sensitive_order.end(), 0);
  const auto held = std::find(sensitive_order.begin(), sensitive_order.end(), 1);
  const auto third = std::find(sensitive_order.begin(), sensitive_order.end(), 2);
  check(first != sensitive_order.end() && held != sensitive_order.end() &&
        third != sensitive_order.end() && first < held && third < held,
        "order-sensitive responses were not reversed");
}

#ifdef __linux__
class Subreaper {
 public:
  Subreaper() {
    if (::prctl(PR_GET_CHILD_SUBREAPER, &old_) != 0 ||
        ::prctl(PR_SET_CHILD_SUBREAPER, 1) != 0)
      throw std::runtime_error("cannot set test subreaper");
  }
  ~Subreaper() {
    if (::prctl(PR_SET_CHILD_SUBREAPER, old_) != 0)
      std::cerr << "cannot restore test subreaper\n";
  }
 private:
  int old_ = 0;
};

class ChildCleanup {
 public:
  ChildCleanup() {
    struct sigaction action{};
    if (::sigaction(SIGCHLD, nullptr, &action) != 0 ||
        action.sa_handler != SIG_DFL || (action.sa_flags & SA_NOCLDWAIT))
      throw std::runtime_error("test cleanup requires default SIGCHLD handling");
    if (!children(baseline_, baseline_count_))
      throw std::runtime_error("cannot record existing child processes");
    if (baseline_count_ != 0)
      throw std::runtime_error("test cleanup requires no pre-existing children");
  }
  pid_t coordinator = -1;
  std::array<pid_t, kWorkers> workers{{-1, -1, -1, -1}};
  std::size_t expected_unreported = 0;
  std::size_t observed_unreported = 0;

  ~ChildCleanup() {
    if (!cleanup()) std::cerr << "test child cleanup incomplete\n";
  }

  bool cleanup() {
    bool complete = stop_child(coordinator, true);
    if (coordinator > 0) {
      for (auto worker : workers)
        if (worker > 0) std::cerr << "worker PID " << worker << " remains under coordinator\n";
      return false;
    }
    std::array<pid_t, 128> current{};
    std::size_t count = 0;
    if (!children(current, count)) complete = false;
    for (std::size_t i = 0; i < count; ++i) {
      const auto pid = current[i];
      if (std::find(baseline_.begin(), baseline_.begin() + baseline_count_, pid) !=
          baseline_.begin() + baseline_count_) continue;
      if (std::find(workers.begin(), workers.end(), pid) != workers.end()) continue;
      std::cerr << "unreported adopted child PID " << pid << '\n';
      ++observed_unreported;
      pid_t unknown = pid;
      if (!stop_child(unknown, true)) complete = false;
    }
    for (auto& worker : workers)
      if (!stop_child(worker, true)) complete = false;
    return complete && observed_unreported <= expected_unreported;
  }

 private:
  static bool children(std::array<pid_t, 128>& out, std::size_t& count) {
    char path[80];
    const int length = std::snprintf(path, sizeof(path), "/proc/self/task/%ld/children",
                                     static_cast<long>(::getpid()));
    if (length < 0 || static_cast<std::size_t>(length) >= sizeof(path)) return false;
    std::FILE* file = std::fopen(path, "r");
    if (!file) {
      std::cerr << "cannot inspect adopted test children: " << std::strerror(errno) << '\n';
      return false;
    }
    count = 0;
    long value = 0;
    int result = 0;
    while ((result = std::fscanf(file, "%ld", &value)) == 1) {
      if (count == out.size() || value <= 0 ||
          value > std::numeric_limits<pid_t>::max()) {
        std::fclose(file);
        std::cerr << "invalid or excessive adopted child PIDs\n";
        return false;
      }
      out[count++] = static_cast<pid_t>(value);
    }
    const bool ok = result == EOF && !std::ferror(file);
    if (std::fclose(file) != 0 || !ok) {
      std::cerr << "cannot read adopted test children\n";
      return false;
    }
    return true;
  }

  std::array<pid_t, 128> baseline_{};
  std::size_t baseline_count_ = 0;
};

std::array<std::uint32_t, 2> receive_notice(
    int fd, std::chrono::steady_clock::time_point deadline) {
  std::array<std::uint8_t, 8> bytes{};
  std::size_t received = 0;
  while (received < bytes.size()) {
    check(std::chrono::steady_clock::now() < deadline, "worker PID notification timeout");
    pollfd item{fd, POLLIN, 0};
    const int ready = ::poll(&item, 1, 50);
    if (ready < 0 && errno == EINTR) continue;
    check(ready >= 0, "worker PID notification poll failed");
    if (ready == 0) continue;
    const ssize_t count = ::recv(fd, bytes.data() + received,
                                 bytes.size() - received, 0);
    if (count < 0 && errno == EINTR) continue;
    check(count > 0, "worker PID notification closed");
    received += static_cast<std::size_t>(count);
  }
  std::array<std::uint32_t, 2> notice{};
  for (unsigned i = 0; i < 4; ++i) {
    notice[0] |= static_cast<std::uint32_t>(bytes[i]) << (8 * i);
    notice[1] |= static_cast<std::uint32_t>(bytes[i + 4]) << (8 * i);
  }
  return notice;
}

void parent_death_test() {
  Subreaper subreaper;
  ChildCleanup cleanup;
  int sockets[2];
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0)
    throw std::runtime_error("test socketpair failed");
  UniqueFd reader(sockets[0]);
  UniqueFd writer(sockets[1]);
  cleanup.coordinator = ::fork();
  if (cleanup.coordinator < 0) throw std::runtime_error("test fork failed");
  if (cleanup.coordinator == 0) {
    reader.reset();
    try {
      auto input = example({0, 1, 2, 3, 0, 1, 2, 3});
      input.timeout_ms = 10000;
      (void)run(input, {Fault::Timeout, 0, writer.get()});
      ::_exit(0);
    } catch (const std::exception&) {
      ::_exit(1);
    }
  }
  writer.reset();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  for (std::size_t expected_rank = 0; expected_rank < kWorkers; ++expected_rank) {
    const auto notice = receive_notice(reader.get(), deadline);
    const auto rank = notice[0];
    const auto raw_pid = notice[1];
    check(rank == expected_rank && raw_pid > 0 &&
          raw_pid <= static_cast<std::uint32_t>(std::numeric_limits<pid_t>::max()),
          "invalid worker PID notification");
    const pid_t worker = static_cast<pid_t>(raw_pid);
    check(worker != ::getpid() && worker != cleanup.coordinator &&
          std::find(cleanup.workers.begin(), cleanup.workers.end(), worker) ==
              cleanup.workers.end(), "duplicate or invalid worker PID");
    cleanup.workers[rank] = worker;
  }
  for (;;) {
    check(std::chrono::steady_clock::now() < deadline, "worker readiness timeout");
    pollfd item{reader.get(), POLLIN, 0};
    const int ready = ::poll(&item, 1, 50);
    if (ready < 0 && errno == EINTR) continue;
    check(ready >= 0, "worker readiness poll failed");
    if (ready == 0) continue;
    std::uint8_t marker = 0;
    check(::recv(reader.get(), &marker, 1, 0) == 1 && marker == 1,
          "worker readiness notification failed");
    break;
  }
  check(::kill(cleanup.coordinator, SIGKILL) == 0, "cannot terminate coordinator");
  int status = 0;
  check(reap_until(cleanup.coordinator,
                   std::chrono::steady_clock::now() + std::chrono::seconds(5),
                   &status) == ReapResult::Reaped, "cannot reap coordinator");
  const auto exit_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  for (std::size_t rank = 0; rank < cleanup.workers.size(); ++rank) {
    auto& worker = cleanup.workers[rank];
    check(reap_until(worker, exit_deadline, &status) == ReapResult::Reaped,
          "worker survived coordinator termination");
    if (rank == 0)
      check(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL,
            "sleeping worker did not receive parent-death signal");
  }
  check(cleanup.cleanup(), "parent-death cleanup incomplete");
  check(cleanup.cleanup(), "repeated parent-death cleanup failed");
}

void notification_failure_test() {
  Subreaper subreaper;
  ChildCleanup cleanup;
  int sockets[2];
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0)
    throw std::runtime_error("test socketpair failed");
  UniqueFd reader(sockets[0]);
  UniqueFd writer(sockets[1]);
  reader.reset();
  const auto input = example({0, 1, 2, 3, 0, 1, 2, 3});
  rejects([&] { (void)run(input, {Fault::None, 0, writer.get()}); },
          "connection closed");
  check(cleanup.cleanup(), "child remained after startup notification failure");

  int partial[2];
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, partial) != 0)
    throw std::runtime_error("partial notification socketpair failed");
  UniqueFd partial_reader(partial[0]);
  UniqueFd partial_writer(partial[1]);
  rejects([&] { (void)run(input, {Fault::None, 0, partial_writer.get(), -1, 2}); },
          "injected startup notification failure");
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
  const auto first = receive_notice(partial_reader.get(), deadline);
  const auto second = receive_notice(partial_reader.get(), deadline);
  check(first[0] == 0 && second[0] == 1 && first[1] > 0 && second[1] > 0 &&
        first[1] != second[1], "partial startup notices invalid");
  check(cleanup.cleanup(), "children remained after partial startup");
  check(cleanup.cleanup(), "repeated startup cleanup failed");
}

void partial_parent_death_test() {
  Subreaper subreaper;
  ChildCleanup cleanup;
  cleanup.expected_unreported = 1;
  int sockets[2];
  if (::socketpair(AF_UNIX, SOCK_STREAM, 0, sockets) != 0)
    throw std::runtime_error("partial parent-death socketpair failed");
  UniqueFd reader(sockets[0]);
  UniqueFd writer(sockets[1]);
  cleanup.coordinator = ::fork();
  if (cleanup.coordinator < 0) throw std::runtime_error("test fork failed");
  if (cleanup.coordinator == 0) {
    reader.reset();
    try {
      auto input = example({0, 1, 2, 3, 0, 1, 2, 3});
      input.timeout_ms = 10000;
      (void)run(input, {Fault::None, 0, writer.get(), -1, kWorkers, 2});
      ::_exit(0);
    } catch (const std::exception&) {
      ::_exit(1);
    }
  }
  writer.reset();
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  for (std::size_t rank = 0; rank < 2; ++rank) {
    const auto notice = receive_notice(reader.get(), deadline);
    check(notice[0] == rank && notice[1] > 0 &&
          notice[1] <= static_cast<std::uint32_t>(std::numeric_limits<pid_t>::max()),
          "invalid partial worker PID notification");
    const pid_t worker = static_cast<pid_t>(notice[1]);
    check(worker != ::getpid() && worker != cleanup.coordinator &&
          std::find(cleanup.workers.begin(), cleanup.workers.end(), worker) ==
              cleanup.workers.end(), "duplicate or invalid partial worker PID");
    cleanup.workers[rank] = worker;
  }
  for (;;) {
    check(std::chrono::steady_clock::now() < deadline, "partial startup timeout");
    pollfd item{reader.get(), POLLIN, 0};
    const int ready = ::poll(&item, 1, 50);
    if (ready < 0 && errno == EINTR) continue;
    check(ready >= 0, "partial startup poll failed");
    if (ready == 0) continue;
    std::uint8_t marker = 0;
    check(::recv(reader.get(), &marker, 1, 0) == 1 && marker == 2,
          "partial startup marker missing");
    break;
  }
  check(::kill(cleanup.coordinator, SIGKILL) == 0, "cannot terminate coordinator");
  check(reap_until(cleanup.coordinator,
                   std::chrono::steady_clock::now() + std::chrono::seconds(5)) ==
            ReapResult::Reaped, "cannot reap partial coordinator");
  check(cleanup.cleanup() && cleanup.observed_unreported == 1,
        "unreported worker was not discovered and cleaned");
  check(cleanup.cleanup(), "repeated partial cleanup failed");
}
#endif

void execution_tests() {
  const auto balanced = example({0, 1, 2, 3, 0, 1, 2, 3});
  parity(balanced);
  parity(example({0, 0, 0, 0, 0, 1, 2, 3}));
  parity(example({3, 3, 3, 3, 3, 3, 3, 3}));

  auto empty = balanced;
  empty.tokens.clear();
  empty.logits.clear();
  parity(empty);
  check(run(empty).empty(), "empty input should return empty output");

  Input known;
  known.tokens = {3};
  known.owners = {0, 1, 2, 3};
  known.top_k = 2;
  known.logits = {0, 0, -1, -1};
  check(reference(known) == std::vector<float>{14.5f}, "reference calculation wrong");
  check(run(known) == std::vector<float>{14.5f}, "known output wrong");

  const auto first = run(balanced);
  check(first == run(balanced) && first == reference(balanced),
        "repeated execution changed output");

  std::vector<std::uint32_t> order;
  check(run(balanced, {Fault::Reorder, 0}, &order) == reference(balanced),
        "reordered output differs");
  check(!order.empty() && order.front() != 0, "worker responses were not reordered");

  int probe[2];
  if (::pipe(probe) != 0) throw std::runtime_error("descriptor test pipe failed");
  UniqueFd probe_read(probe[0]);
  UniqueFd probe_write(probe[1]);
  check(run(balanced, {Fault::CheckFd, 0, -1, probe_read.get()}) == reference(balanced),
        "worker inherited unrelated read descriptor");
  check(run(balanced, {Fault::CheckFd, 0, -1, probe_write.get()}) == reference(balanced),
        "worker inherited unrelated write descriptor");

  Input maximum;
  maximum.tokens.assign(kMaxTokens, 1);
  maximum.owners.resize(kMaxExperts);
  maximum.logits.resize(kMaxTokens * kMaxExperts);
  maximum.top_k = kMaxTopK;
  for (std::size_t expert = 0; expert < kMaxExperts; ++expert) {
    maximum.owners[expert] = expert % kWorkers;
    for (std::size_t token = 0; token < kMaxTokens; ++token)
      maximum.logits[token * kMaxExperts + expert] = static_cast<float>(expert);
  }
  parity(maximum);

  {
    ChildCleanup cleanup;
    const auto rejected_and_clean = [&](auto action, const std::string& expected) {
      rejects(action, expected);
      check(cleanup.cleanup(), "failed experiment left child processes");
    };
    rejected_and_clean([&] { (void)run(balanced, {Fault::Duplicate, 0}); }, "duplicate route");
    rejected_and_clean([&] { (void)run(balanced, {Fault::Missing, 0}); }, "missing or extra");
    rejected_and_clean([&] { (void)run(balanced, {Fault::WrongOwner, 0}); }, "response identity");
    rejected_and_clean([&] { (void)run(balanced, {Fault::UnexpectedRoute, 0}); }, "route result");
    rejected_and_clean([&] { (void)run(balanced, {Fault::Exit, 0}); }, "connection closed");
    rejected_and_clean([&] { (void)run(balanced, {Fault::BadWorkVersion, 0}); }, "connection closed");
    rejected_and_clean([&] { (void)run(balanced, {Fault::WrongWorkOwner, 0}); }, "connection closed");
    rejected_and_clean([&] { (void)run(balanced, {Fault::WrongWorkExpert, 0}); }, "connection closed");
    rejected_and_clean([&] { (void)run(balanced, {Fault::WrongWorkRoute, 0}); }, "connection closed");
    rejected_and_clean([&] { (void)run(balanced, {Fault::WrongWorkToken, 0}); }, "connection closed");
    rejected_and_clean([&] { (void)run(balanced, {Fault::WrongWorkValue, 0}); }, "connection closed");
    rejected_and_clean([&] { (void)run(balanced, {Fault::WrongResultValue, 0}); }, "route result");
    rejected_and_clean([&] { (void)run(balanced, {Fault::TruncatedWork, 0}); }, "connection closed");
    rejected_and_clean([&] { (void)run(balanced, {Fault::ExtraAfterStop, 0}); }, "shutdown response");

    auto timed = balanced;
    timed.timeout_ms = 200;
    rejected_and_clean([&] { (void)run(timed, {Fault::Timeout, 0}); }, "timeout");
  }
  parity(balanced);
#ifdef __linux__
  parent_death_test();
  notification_failure_test();
  partial_parent_death_test();
#endif
}

} // namespace

int main() {
  try {
    protocol_tests();
    tensor_tests();
    hand_calculated_tests();
    execution_tests();
    std::cout << "synthetic MoE experiment tests passed\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "synthetic MoE experiment test failed: " << e.what() << '\n';
    return 1;
  }
}
