#include "common/distributed/multiseq_protocol_20261213.h"

#include <cstring>

#include "common/distributed/socket.h"

namespace littlebit::distributed::multiseq {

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
  uint32_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  put_u32(out, u);
}

struct Reader {
  const uint8_t* data = nullptr;
  size_t size = 0;
  size_t pos = 0;

  void need(size_t n) const {
    if (pos + n > size) throw ProtocolError("truncated multiseq payload");
  }

  uint16_t u16() {
    need(2);
    uint16_t v = static_cast<uint16_t>(data[pos]) |
                 (static_cast<uint16_t>(data[pos + 1]) << 8);
    pos += 2;
    return v;
  }

  uint32_t u32() {
    need(4);
    uint32_t v = static_cast<uint32_t>(data[pos]) |
                 (static_cast<uint32_t>(data[pos + 1]) << 8) |
                 (static_cast<uint32_t>(data[pos + 2]) << 16) |
                 (static_cast<uint32_t>(data[pos + 3]) << 24);
    pos += 4;
    return v;
  }

  int32_t i32() {
    uint32_t u = u32();
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
  }

  void done() const {
    if (pos != size) throw ProtocolError("trailing bytes in multiseq payload");
  }
};

}  // namespace

std::vector<uint8_t> encode_shard_info(const MultiSeqShardInfo& v) {
  std::vector<uint8_t> out;
  out.reserve(40);
  put_u32(out, v.layer_begin);
  put_u32(out, v.layer_end);
  put_u32(out, v.owns_embed);
  put_u32(out, v.owns_head);
  put_u32(out, v.hidden);
  put_u32(out, v.layers);
  put_u32(out, v.vocab);
  put_u32(out, v.max_pos);
  put_u32(out, v.max_slots);
  put_u32(out, v.threads);
  return out;
}

MultiSeqShardInfo decode_shard_info(const std::vector<uint8_t>& p) {
  Reader r{p.data(), p.size(), 0};
  MultiSeqShardInfo v;
  v.layer_begin = r.u32();
  v.layer_end = r.u32();
  v.owns_embed = r.u32();
  v.owns_head = r.u32();
  v.hidden = r.u32();
  v.layers = r.u32();
  v.vocab = r.u32();
  v.max_pos = r.u32();
  v.max_slots = r.u32();
  v.threads = r.u32();
  r.done();
  return v;
}

std::vector<uint8_t> encode_slot_id(const SlotIdMsg& v) {
  std::vector<uint8_t> out;
  out.reserve(4);
  put_i32(out, v.slot);
  return out;
}

SlotIdMsg decode_slot_id(const std::vector<uint8_t>& p) {
  Reader r{p.data(), p.size(), 0};
  SlotIdMsg v;
  v.slot = r.i32();
  r.done();
  return v;
}

std::vector<uint8_t> encode_rollback_slot(const RollbackSlotMsg& v) {
  std::vector<uint8_t> out;
  out.reserve(8);
  put_i32(out, v.slot);
  put_i32(out, v.new_pos);
  return out;
}

RollbackSlotMsg decode_rollback_slot(const std::vector<uint8_t>& p) {
  Reader r{p.data(), p.size(), 0};
  RollbackSlotMsg v;
  v.slot = r.i32();
  v.new_pos = r.i32();
  r.done();
  return v;
}

std::vector<uint8_t> encode_forward_tokens_batch(
    const ForwardTokensBatchMsg& v) {
  if (v.tokens.size() != v.refs.size()) {
    throw ProtocolError("tokens and refs size mismatch");
  }
  const uint32_t n = static_cast<uint32_t>(v.tokens.size());
  const uint32_t h = static_cast<uint32_t>(v.head_rows.size());
  std::vector<uint8_t> out;
  out.reserve(8 + static_cast<size_t>(n) * 12 + static_cast<size_t>(h) * 4);
  put_u32(out, n);
  put_u32(out, h);
  for (int32_t tok : v.tokens) put_i32(out, tok);
  for (const auto& ref : v.refs) {
    put_i32(out, ref.slot);
    put_i32(out, ref.pos);
  }
  for (uint32_t row : v.head_rows) put_u32(out, row);
  return out;
}

ForwardTokensBatchMsg decode_forward_tokens_batch(
    const std::vector<uint8_t>& p) {
  Reader r{p.data(), p.size(), 0};
  const uint32_t n = r.u32();
  const uint32_t h = r.u32();
  ForwardTokensBatchMsg v;
  v.tokens.resize(n);
  v.refs.resize(n);
  v.head_rows.resize(h);
  for (uint32_t i = 0; i < n; ++i) v.tokens[i] = r.i32();
  for (uint32_t i = 0; i < n; ++i) {
    v.refs[i].slot = r.i32();
    v.refs[i].pos = r.i32();
  }
  for (uint32_t i = 0; i < h; ++i) v.head_rows[i] = r.u32();
  r.done();
  return v;
}

std::vector<uint8_t> encode_forward_hidden_batch(
    const ForwardHiddenBatchMsg& v) {
  const uint32_t n = static_cast<uint32_t>(v.refs.size());
  const uint32_t h = static_cast<uint32_t>(v.head_rows.size());
  if (v.hidden.size() != static_cast<size_t>(n) * v.dim) {
    throw ProtocolError("hidden size mismatch");
  }
  const size_t hidden_bytes = v.hidden.size() * sizeof(float);
  std::vector<uint8_t> out;
  out.reserve(12 + static_cast<size_t>(n) * 8 + static_cast<size_t>(h) * 4 +
              hidden_bytes);
  put_u32(out, v.dim);
  put_u32(out, n);
  put_u32(out, h);
  for (const auto& ref : v.refs) {
    put_i32(out, ref.slot);
    put_i32(out, ref.pos);
  }
  for (uint32_t row : v.head_rows) put_u32(out, row);
  const size_t off = out.size();
  out.resize(off + hidden_bytes);
  if (hidden_bytes > 0) {
    std::memcpy(out.data() + off, v.hidden.data(), hidden_bytes);
  }
  return out;
}

ForwardHiddenBatchMsg decode_forward_hidden_batch(
    const std::vector<uint8_t>& p) {
  Reader r{p.data(), p.size(), 0};
  ForwardHiddenBatchMsg v;
  v.dim = r.u32();
  const uint32_t n = r.u32();
  const uint32_t h = r.u32();
  v.refs.resize(n);
  v.head_rows.resize(h);
  for (uint32_t i = 0; i < n; ++i) {
    v.refs[i].slot = r.i32();
    v.refs[i].pos = r.i32();
  }
  for (uint32_t i = 0; i < h; ++i) v.head_rows[i] = r.u32();
  const size_t count = static_cast<size_t>(n) * v.dim;
  const size_t bytes = count * sizeof(float);
  r.need(bytes);
  v.hidden.resize(count);
  if (bytes > 0) {
    std::memcpy(v.hidden.data(), r.data + r.pos, bytes);
    r.pos += bytes;
  }
  r.done();
  return v;
}

std::vector<uint8_t> encode_result_tokens_batch(const ResultTokensBatchMsg& v) {
  std::vector<uint8_t> out;
  out.reserve(4 + v.tokens.size() * 4);
  put_u32(out, static_cast<uint32_t>(v.tokens.size()));
  for (int32_t t : v.tokens) put_i32(out, t);
  return out;
}

ResultTokensBatchMsg decode_result_tokens_batch(const std::vector<uint8_t>& p) {
  Reader r{p.data(), p.size(), 0};
  const uint32_t n = r.u32();
  ResultTokensBatchMsg v;
  v.tokens.resize(n);
  for (uint32_t i = 0; i < n; ++i) v.tokens[i] = r.i32();
  r.done();
  return v;
}

Message make_message(MsgType type, uint32_t request_id,
                     std::vector<uint8_t> payload) {
  Message m;
  m.type = type;
  m.request_id = request_id;
  m.payload = std::move(payload);
  return m;
}

void send_message(int fd, const Message& msg) {
  if (msg.payload.size() > kMaxPayloadBytes) {
    throw ProtocolError("multiseq payload exceeds max size");
  }
  std::vector<uint8_t> hdr;
  hdr.reserve(kHeaderBytes);
  put_u32(hdr, kMagic);
  put_u16(hdr, kVersion);
  put_u16(hdr, static_cast<uint16_t>(msg.type));
  put_u32(hdr, msg.flags);
  put_u32(hdr, msg.request_id);
  put_u32(hdr, static_cast<uint32_t>(msg.payload.size()));
  put_u32(hdr, crc32(msg.payload.data(), msg.payload.size()));
  send_all(fd, hdr.data(), hdr.size());
  if (!msg.payload.empty()) {
    send_all(fd, msg.payload.data(), msg.payload.size());
  }
}

Message recv_message(int fd, uint32_t max_payload) {
  uint8_t hdr[kHeaderBytes];
  recv_all(fd, hdr, sizeof(hdr));
  Reader r{hdr, sizeof(hdr), 0};
  const uint32_t magic = r.u32();
  const uint16_t ver = r.u16();
  const uint16_t type = r.u16();
  const uint32_t flags = r.u32();
  const uint32_t req_id = r.u32();
  const uint32_t len = r.u32();
  const uint32_t expected_crc = r.u32();
  if (magic != kMagic) throw ProtocolError("bad multiseq magic");
  if (ver != kVersion) throw ProtocolError("unsupported multiseq version");
  if (len > max_payload) throw ProtocolError("multiseq payload too large");
  Message m;
  m.type = static_cast<MsgType>(type);
  m.flags = flags;
  m.request_id = req_id;
  m.payload.resize(len);
  if (len > 0) recv_all(fd, m.payload.data(), len);
  const uint32_t actual_crc = crc32(m.payload.data(), m.payload.size());
  if (actual_crc != expected_crc) {
    throw ProtocolError("multiseq CRC32 mismatch");
  }
  return m;
}

void send_simple(int fd, MsgType type, uint32_t request_id) {
  send_message(fd, make_message(type, request_id));
}

}  // namespace littlebit::distributed::multiseq
