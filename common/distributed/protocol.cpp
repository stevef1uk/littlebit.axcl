#include "protocol.h"

#include <array>
#include <cstring>
#include <limits>

#include "socket.h"

namespace littlebit::distributed {

namespace {

void put_u16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

void put_i32(std::vector<uint8_t>& out, int32_t v) {
  put_u32(out, static_cast<uint32_t>(v));
}

void put_f32(std::vector<uint8_t>& out, float v) {
  uint32_t bits = 0;
  static_assert(sizeof(bits) == sizeof(v), "float size");
  std::memcpy(&bits, &v, sizeof(bits));
  put_u32(out, bits);
}

void put_bytes(std::vector<uint8_t>& out, const void* data, std::size_t size) {
  if (size == 0) return;
  const auto* p = static_cast<const uint8_t*>(data);
  out.insert(out.end(), p, p + size);
}

uint16_t get_u16(const uint8_t* p) {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t get_u32(const uint8_t* p) {
  return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

class Writer {
 public:
  void u16(uint16_t v) { put_u16(buf_, v); }
  void u32(uint32_t v) { put_u32(buf_, v); }
  void i32(int32_t v) { put_i32(buf_, v); }
  void f32(float v) { put_f32(buf_, v); }
  void str(const std::string& s) {
    u32(static_cast<uint32_t>(s.size()));
    put_bytes(buf_, s.data(), s.size());
  }
  void raw(const void* data, std::size_t size) { put_bytes(buf_, data, size); }
  std::vector<uint8_t> finish() { return std::move(buf_); }

 private:
  std::vector<uint8_t> buf_;
};

class Reader {
 public:
  explicit Reader(const std::vector<uint8_t>& data) : data_(data) {}

  void need(std::size_t bytes) {
    if (bytes > data_.size() - offset_) {
      throw ProtocolError("truncated payload");
    }
  }
  uint16_t u16() {
    need(2);
    const uint16_t v = get_u16(data_.data() + offset_);
    offset_ += 2;
    return v;
  }
  uint32_t u32() {
    need(4);
    const uint32_t v = get_u32(data_.data() + offset_);
    offset_ += 4;
    return v;
  }
  int32_t i32() { return static_cast<int32_t>(u32()); }
  float f32() {
    const uint32_t bits = u32();
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  }
  std::string str() {
    const uint32_t size = u32();
    need(size);
    std::string out(reinterpret_cast<const char*>(data_.data() + offset_),
                    size);
    offset_ += size;
    return out;
  }
  void floats(std::vector<float>& out, std::size_t count) {
    need(count * sizeof(float));
    out.resize(count);
    if (count > 0) {
      std::memcpy(out.data(), data_.data() + offset_, count * sizeof(float));
      offset_ += count * sizeof(float);
    }
  }
  void ints(std::vector<int32_t>& out, std::size_t count) {
    need(count * sizeof(int32_t));
    out.resize(count);
    for (std::size_t i = 0; i < count; ++i) {
      out[i] = static_cast<int32_t>(get_u32(data_.data() + offset_));
      offset_ += 4;
    }
  }
  void finish() const {
    if (offset_ != data_.size()) throw ProtocolError("trailing payload bytes");
  }

 private:
  const std::vector<uint8_t>& data_;
  std::size_t offset_ = 0;
};

} // namespace

const char* msg_type_name(MsgType type) {
  switch (type) {
    case MsgType::Hello: return "HELLO";
    case MsgType::HelloAck: return "HELLO_ACK";
    case MsgType::Reset: return "RESET";
    case MsgType::ResetAck: return "RESET_ACK";
    case MsgType::ForwardTokens: return "FORWARD_TOKENS";
    case MsgType::ForwardHidden: return "FORWARD_HIDDEN";
    case MsgType::ResultLogits: return "RESULT_LOGITS";
    case MsgType::Error: return "ERROR";
    case MsgType::Shutdown: return "SHUTDOWN";
    case MsgType::Bye: return "BYE";
    case MsgType::Ping: return "PING";
    case MsgType::Pong: return "PONG";
    case MsgType::ResultToken: return "RESULT_TOKEN";
    case MsgType::Rollback: return "ROLLBACK";
    case MsgType::RollbackAck: return "ROLLBACK_ACK";
    case MsgType::ResultTokens: return "RESULT_TOKENS";
  }
  return "UNKNOWN";
}

bool is_known_msg_type(uint16_t value) {
  return value <= static_cast<uint16_t>(MsgType::ResultTokens);
}

uint32_t crc32(const void* data, std::size_t size) {
  static const std::array<uint32_t, 256> table = [] {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256; ++i) {
      uint32_t c = i;
      for (int k = 0; k < 8; ++k) {
        c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
      }
      t[i] = c;
    }
    return t;
  }();

  const auto* p = static_cast<const uint8_t*>(data);
  uint32_t c = 0xFFFFFFFFu;
  for (std::size_t i = 0; i < size; ++i) {
    c = table[(c ^ p[i]) & 0xFFu] ^ (c >> 8);
  }
  return c ^ 0xFFFFFFFFu;
}

std::vector<uint8_t> encode_hello(const Hello& value) {
  Writer w;
  w.u32(value.role);
  w.str(value.name);
  return w.finish();
}

Hello decode_hello(const std::vector<uint8_t>& payload) {
  Reader r(payload);
  Hello value;
  value.role = r.u32();
  value.name = r.str();
  r.finish();
  return value;
}

std::vector<uint8_t> encode_shard_info(const ShardInfo& value) {
  Writer w;
  w.u32(value.layer_begin);
  w.u32(value.layer_end);
  w.u32(value.owns_embed);
  w.u32(value.owns_head);
  w.u32(value.hidden);
  w.u32(value.inter);
  w.u32(value.layers);
  w.u32(value.q_heads);
  w.u32(value.kv_heads);
  w.u32(value.head_dim);
  w.u32(value.vocab);
  w.u32(value.max_pos);
  w.u32(value.threads);
  w.f32(value.rope_theta);
  w.f32(value.rms_eps);
  return w.finish();
}

ShardInfo decode_shard_info(const std::vector<uint8_t>& payload) {
  Reader r(payload);
  ShardInfo value;
  value.layer_begin = r.u32();
  value.layer_end = r.u32();
  value.owns_embed = r.u32();
  value.owns_head = r.u32();
  value.hidden = r.u32();
  value.inter = r.u32();
  value.layers = r.u32();
  value.q_heads = r.u32();
  value.kv_heads = r.u32();
  value.head_dim = r.u32();
  value.vocab = r.u32();
  value.max_pos = r.u32();
  value.threads = r.u32();
  value.rope_theta = r.f32();
  value.rms_eps = r.f32();
  r.finish();
  return value;
}

std::vector<uint8_t> encode_forward_tokens(const ForwardTokens& value) {
  Writer w;
  w.u32(value.pos_start);
  w.u32(static_cast<uint32_t>(value.tokens.size()));
  for (int32_t token : value.tokens) w.i32(token);
  return w.finish();
}

ForwardTokens decode_forward_tokens(const std::vector<uint8_t>& payload) {
  Reader r(payload);
  ForwardTokens value;
  value.pos_start = r.u32();
  const uint32_t count = r.u32();
  if (count == 0 || count > kMaxPayloadBytes / sizeof(int32_t)) {
    throw ProtocolError("invalid token count");
  }
  r.ints(value.tokens, count);
  r.finish();
  return value;
}

std::vector<uint8_t> encode_forward_hidden(const ForwardHidden& value) {
  if (value.dim == 0 || value.hidden.size() % value.dim != 0) {
    throw ProtocolError("invalid hidden shape");
  }
  Writer w;
  w.u32(value.pos_start);
  w.u32(value.dim);
  w.u32(static_cast<uint32_t>(value.hidden.size() / value.dim));
  w.raw(value.hidden.data(), value.hidden.size() * sizeof(float));
  return w.finish();
}

ForwardHidden decode_forward_hidden(const std::vector<uint8_t>& payload) {
  Reader r(payload);
  ForwardHidden value;
  value.pos_start = r.u32();
  value.dim = r.u32();
  const uint32_t count = r.u32();
  if (value.dim == 0 || count == 0) {
    throw ProtocolError("invalid hidden shape");
  }
  const uint64_t elems =
      static_cast<uint64_t>(value.dim) * static_cast<uint64_t>(count);
  if (elems > kMaxPayloadBytes / sizeof(float)) {
    throw ProtocolError("hidden payload too large");
  }
  r.floats(value.hidden, static_cast<std::size_t>(elems));
  r.finish();
  return value;
}

std::vector<uint8_t> encode_result_logits(const ResultLogits& value) {
  Writer w;
  w.u32(value.pos);
  w.u32(static_cast<uint32_t>(value.logits.size()));
  w.raw(value.logits.data(), value.logits.size() * sizeof(float));
  return w.finish();
}

ResultLogits decode_result_logits(const std::vector<uint8_t>& payload) {
  Reader r(payload);
  ResultLogits value;
  value.pos = r.u32();
  const uint32_t count = r.u32();
  if (count == 0 || count > kMaxPayloadBytes / sizeof(float)) {
    throw ProtocolError("invalid logits count");
  }
  r.floats(value.logits, count);
  r.finish();
  return value;
}

std::vector<uint8_t> encode_result_token(const ResultToken& value) {
  Writer w;
  w.u32(value.pos);
  w.i32(value.token);
  return w.finish();
}

ResultToken decode_result_token(const std::vector<uint8_t>& payload) {
  Reader r(payload);
  ResultToken value;
  value.pos = r.u32();
  value.token = r.i32();
  r.finish();
  return value;
}

std::vector<uint8_t> encode_result_tokens(const ResultTokens& value) {
  if (value.tokens.empty() ||
      value.tokens.size() > kMaxPayloadBytes / sizeof(int32_t)) {
    throw ProtocolError("invalid result token count");
  }
  Writer w;
  w.u32(value.pos_start);
  w.u32(static_cast<uint32_t>(value.tokens.size()));
  for (int32_t token : value.tokens) w.i32(token);
  return w.finish();
}

ResultTokens decode_result_tokens(const std::vector<uint8_t>& payload) {
  Reader r(payload);
  ResultTokens value;
  value.pos_start = r.u32();
  const uint32_t count = r.u32();
  if (count == 0 || count > kMaxPayloadBytes / sizeof(int32_t)) {
    throw ProtocolError("invalid result token count");
  }
  r.ints(value.tokens, count);
  r.finish();
  return value;
}

std::vector<uint8_t> encode_cache_position(const CachePosition& value) {
  Writer w;
  w.u32(value.pos);
  return w.finish();
}

CachePosition decode_cache_position(const std::vector<uint8_t>& payload) {
  Reader r(payload);
  CachePosition value;
  value.pos = r.u32();
  r.finish();
  return value;
}

std::vector<uint8_t> encode_error(const ErrorInfo& value) {
  Writer w;
  w.i32(value.code);
  w.str(value.message);
  return w.finish();
}

ErrorInfo decode_error(const std::vector<uint8_t>& payload) {
  Reader r(payload);
  ErrorInfo value;
  value.code = r.i32();
  value.message = r.str();
  r.finish();
  return value;
}

Message make_message(MsgType type, uint32_t request_id,
                     std::vector<uint8_t> payload) {
  if (payload.size() > kMaxPayloadBytes) {
    throw ProtocolError("payload exceeds protocol limit");
  }
  Message message;
  message.type = type;
  message.request_id = request_id;
  message.payload = std::move(payload);
  return message;
}

void send_message(int fd, const Message& message) {
  if (!is_known_msg_type(static_cast<uint16_t>(message.type))) {
    throw ProtocolError("refusing to send unknown message type");
  }
  if (message.payload.size() > kMaxPayloadBytes) {
    throw ProtocolError("payload exceeds protocol limit");
  }

  std::vector<uint8_t> header;
  header.reserve(kHeaderBytes);
  put_u32(header, kMagic);
  put_u16(header, kProtocolVersion);
  put_u16(header, static_cast<uint16_t>(message.type));
  put_u32(header, message.flags);
  put_u32(header, message.request_id);
  put_u32(header, static_cast<uint32_t>(message.payload.size()));
  put_u32(header, crc32(message.payload.data(), message.payload.size()));

  send_all(fd, header.data(), header.size());
  if (!message.payload.empty()) {
    send_all(fd, message.payload.data(), message.payload.size());
  }
}

Message recv_message(int fd, uint32_t max_payload) {
  uint8_t header[kHeaderBytes];
  recv_all(fd, header, sizeof(header));

  const uint32_t magic = get_u32(header + 0);
  const uint16_t version = get_u16(header + 4);
  const uint16_t type = get_u16(header + 6);
  const uint32_t flags = get_u32(header + 8);
  const uint32_t request_id = get_u32(header + 12);
  const uint32_t payload_size = get_u32(header + 16);
  const uint32_t expected_crc = get_u32(header + 20);

  if (magic != kMagic) throw ProtocolError("bad frame magic");
  if (version != kProtocolVersion) throw ProtocolError("unsupported protocol version");
  if (!is_known_msg_type(type)) throw ProtocolError("unknown message type");
  if (payload_size > max_payload) throw ProtocolError("payload exceeds limit");

  Message message;
  message.type = static_cast<MsgType>(type);
  message.flags = flags;
  message.request_id = request_id;
  message.payload.resize(payload_size);
  if (payload_size != 0) {
    recv_all(fd, message.payload.data(), payload_size);
  }
  if (crc32(message.payload.data(), payload_size) != expected_crc) {
    throw ProtocolError("payload checksum mismatch");
  }
  return message;
}

void send_simple(int fd, MsgType type, uint32_t request_id) {
  send_message(fd, make_message(type, request_id));
}

} // namespace littlebit::distributed
