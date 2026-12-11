#include "socket.h"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstring>
#include <stdexcept>
#include <thread>

namespace littlebit::distributed {

namespace {

std::string errno_text(const char* what) {
  return std::string(what) + ": " + std::strerror(errno);
}

void configure_stream(int fd) {
  int one = 1;
  ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

} // namespace

HostPort parse_host_port(const std::string& text) {
  const std::size_t colon = text.rfind(':');
  if (colon == std::string::npos) {
    throw SocketError("expected HOST:PORT, got '" + text + "'");
  }
  HostPort out;
  out.host = text.substr(0, colon);
  const std::string port_text = text.substr(colon + 1);
  int port = 0;
  try {
    std::size_t used = 0;
    port = std::stoi(port_text, &used);
    if (used != port_text.size()) throw std::invalid_argument("trailing");
  } catch (const std::exception&) {
    throw SocketError("invalid port in '" + text + "'");
  }
  if (port <= 0 || port > 65535) {
    throw SocketError("port out of range in '" + text + "'");
  }
  out.port = static_cast<unsigned short>(port);
  return out;
}

UniqueFd::~UniqueFd() { reset(); }

UniqueFd::UniqueFd(UniqueFd&& other) noexcept : fd(other.fd) { other.fd = -1; }

UniqueFd& UniqueFd::operator=(UniqueFd&& other) noexcept {
  if (this != &other) {
    reset(other.fd);
    other.fd = -1;
  }
  return *this;
}

int UniqueFd::release() {
  const int value = fd;
  fd = -1;
  return value;
}

void UniqueFd::reset(int value) {
  if (fd >= 0) ::close(fd);
  fd = value;
}

int listen_tcp(const std::string& bind_host, unsigned short port, int backlog) {
  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_PASSIVE;

  const std::string service = std::to_string(port);
  addrinfo* result = nullptr;
  const char* host = bind_host.empty() ? nullptr : bind_host.c_str();
  const int gai = ::getaddrinfo(host, service.c_str(), &hints, &result);
  if (gai != 0) {
    throw SocketError("getaddrinfo(listen): " + std::string(::gai_strerror(gai)));
  }

  int listen_fd = -1;
  for (addrinfo* ai = result; ai != nullptr; ai = ai->ai_next) {
    const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
    if (fd < 0) continue;
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    if (::bind(fd, ai->ai_addr, ai->ai_addrlen) == 0 &&
        ::listen(fd, backlog) == 0) {
      listen_fd = fd;
      break;
    }
    ::close(fd);
  }
  ::freeaddrinfo(result);

  if (listen_fd < 0) {
    throw SocketError(errno_text("listen"));
  }
  return listen_fd;
}

int accept_tcp(int listen_fd, std::string* peer) {
  sockaddr_storage addr{};
  socklen_t len = sizeof(addr);
  const int fd = ::accept(listen_fd, reinterpret_cast<sockaddr*>(&addr), &len);
  if (fd < 0) throw SocketError(errno_text("accept"));
  configure_stream(fd);
  if (peer != nullptr) {
    char host[NI_MAXHOST] = {};
    char serv[NI_MAXSERV] = {};
    if (::getnameinfo(reinterpret_cast<sockaddr*>(&addr), len, host,
                      sizeof(host), serv, sizeof(serv),
                      NI_NUMERICHOST | NI_NUMERICSERV) == 0) {
      *peer = std::string(host) + ":" + serv;
    }
  }
  return fd;
}

int connect_tcp(const std::string& host, unsigned short port, int attempts,
                int delay_ms) {
  if (attempts < 1) attempts = 1;
  const std::string service = std::to_string(port);
  std::string last_error = "connect failed";

  for (int attempt = 0; attempt < attempts; ++attempt) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* result = nullptr;
    const int gai =
        ::getaddrinfo(host.c_str(), service.c_str(), &hints, &result);
    if (gai != 0) {
      last_error = "getaddrinfo(connect): " + std::string(::gai_strerror(gai));
    } else {
      for (addrinfo* ai = result; ai != nullptr; ai = ai->ai_next) {
        const int fd = ::socket(ai->ai_family, ai->ai_socktype, ai->ai_protocol);
        if (fd < 0) continue;
        if (::connect(fd, ai->ai_addr, ai->ai_addrlen) == 0) {
          configure_stream(fd);
          ::freeaddrinfo(result);
          return fd;
        }
        last_error = errno_text("connect");
        ::close(fd);
      }
      ::freeaddrinfo(result);
    }
    if (attempt + 1 < attempts) {
      std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
    }
  }
  throw SocketError(last_error);
}

void set_timeouts(int fd, int recv_ms, int send_ms) {
  timeval tv{};
  tv.tv_sec = recv_ms / 1000;
  tv.tv_usec = (recv_ms % 1000) * 1000;
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  tv.tv_sec = send_ms / 1000;
  tv.tv_usec = (send_ms % 1000) * 1000;
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

void send_all(int fd, const void* data, std::size_t size) {
  const auto* p = static_cast<const char*>(data);
  std::size_t sent = 0;
  while (sent < size) {
    const ssize_t n = ::send(fd, p + sent, size - sent, MSG_NOSIGNAL);
    if (n > 0) {
      sent += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    throw SocketError(errno_text("send"));
  }
}

void recv_all(int fd, void* data, std::size_t size) {
  auto* p = static_cast<char*>(data);
  std::size_t got = 0;
  while (got < size) {
    const ssize_t n = ::recv(fd, p + got, size - got, 0);
    if (n > 0) {
      got += static_cast<std::size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n == 0) throw SocketError("connection closed");
    throw SocketError(errno_text("recv"));
  }
}

} // namespace littlebit::distributed
