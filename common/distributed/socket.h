#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>

namespace littlebit::distributed {

struct UniqueFd {
  int fd = -1;

  UniqueFd() = default;
  explicit UniqueFd(int value) : fd(value) {}
  ~UniqueFd();

  UniqueFd(const UniqueFd&) = delete;
  UniqueFd& operator=(const UniqueFd&) = delete;

  UniqueFd(UniqueFd&& other) noexcept;
  UniqueFd& operator=(UniqueFd&& other) noexcept;

  int get() const { return fd; }
  bool valid() const { return fd >= 0; }
  int release();
  void reset(int value = -1);
};

struct SocketError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

struct HostPort {
  std::string host;
  unsigned short port = 0;
};

HostPort parse_host_port(const std::string& text);

int listen_tcp(const std::string& bind_host, unsigned short port,
               int backlog = 8);

int accept_tcp(int listen_fd, std::string* peer = nullptr);

// Connects to host:port, retrying up to `attempts` times.
int connect_tcp(const std::string& host, unsigned short port, int attempts = 1,
                int delay_ms = 500);

void set_timeouts(int fd, int recv_ms, int send_ms);

void send_all(int fd, const void* data, std::size_t size);
void recv_all(int fd, void* data, std::size_t size);

} // namespace littlebit::distributed
