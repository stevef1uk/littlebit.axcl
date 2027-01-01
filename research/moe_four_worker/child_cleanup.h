#pragma once

#include <poll.h>
#include <signal.h>
#include <sys/types.h>
#include <sys/wait.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <iostream>

namespace moe_experiment {

enum class ReapResult { Reaped, Alive, Error };

inline ReapResult reap_until(pid_t& pid, std::chrono::steady_clock::time_point deadline,
                             int* exit_status = nullptr) {
  if (pid <= 0) return ReapResult::Reaped;
  for (;;) {
    int status = 0;
    const pid_t result = ::waitpid(pid, &status, WNOHANG);
    if (result == pid) {
      pid = -1;
      if (exit_status) *exit_status = status;
      return ReapResult::Reaped;
    }
    if (result < 0) {
      if (errno == EINTR && std::chrono::steady_clock::now() < deadline) continue;
      std::cerr << "cannot verify or reap child PID " << pid << ": "
                << std::strerror(errno) << '\n';
      return ReapResult::Error;
    }
    if (std::chrono::steady_clock::now() >= deadline) return ReapResult::Alive;
    ::poll(nullptr, 0, 5);
  }
}

inline bool stop_child(pid_t& pid, bool send_term) {
  if (pid <= 0) return true;
  auto state = reap_until(pid, std::chrono::steady_clock::now() +
                               std::chrono::milliseconds(10));
  if (state == ReapResult::Reaped) return true;
  if (state == ReapResult::Error) return false;
  if (send_term && ::kill(pid, SIGTERM) < 0 && errno != ESRCH)
    std::cerr << "cannot signal child PID " << pid << ": " << std::strerror(errno) << '\n';
  state = reap_until(pid, std::chrono::steady_clock::now() + std::chrono::milliseconds(200));
  if (state == ReapResult::Reaped) return true;
  if (state == ReapResult::Error) return false;
  if (::kill(pid, SIGKILL) < 0 && errno != ESRCH)
    std::cerr << "cannot terminate child PID " << pid << ": " << std::strerror(errno) << '\n';
  state = reap_until(pid, std::chrono::steady_clock::now() + std::chrono::seconds(2));
  if (state == ReapResult::Reaped) return true;
  if (state == ReapResult::Alive)
    std::cerr << "child PID " << pid << " survived cleanup deadline\n";
  return false;
}

} // namespace moe_experiment
