#ifdef NDEBUG
#undef NDEBUG
#endif
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <sys/socket.h>
#include <unistd.h>

#include "common/distributed/protocol.h"
#include "common/distributed/socket.h"

using namespace littlebit::distributed;

namespace {

struct Pair {
  int a = -1;
  int b = -1;
  Pair() {
    int fds[2] = {-1, -1};
    const int rc = ::socketpair(AF_UNIX, SOCK_STREAM, 0, fds);
    assert(rc == 0);
    (void)rc;
    a = fds[0];
    b = fds[1];
  }
  ~Pair() {
    if (a >= 0) ::close(a);
    if (b >= 0) ::close(b);
  }
};

void test_crc() {
  const char* text = "123456789";
  assert(crc32(text, std::strlen(text)) == 0xCBF43926u);
  assert(crc32(nullptr, 0) == 0u);
  std::cout << "crc32 OK\n";
}

template <typename T>
void roundtrip(const T& value, std::vector<uint8_t> (*encode)(const T&),
               T (*decode)(const std::vector<uint8_t>&), MsgType type) {
  Pair pair;
  Message sent = make_message(type, 42, encode(value));
  send_message(pair.a, sent);
  Message got = recv_message(pair.b);
  assert(got.type == type);
  assert(got.request_id == 42);
  assert(got.flags == 0);
  (void)decode(got.payload);
}

void test_payloads() {
  roundtrip<Hello>(Hello{kRolePrevious, "worker-1"}, encode_hello, decode_hello,
                   MsgType::Hello);

  ShardInfo info;
  info.layer_begin = 8;
  info.layer_end = 16;
  info.owns_embed = 0;
  info.owns_head = 1;
  info.hidden = 896;
  info.inter = 4864;
  info.layers = 24;
  info.q_heads = 14;
  info.kv_heads = 2;
  info.head_dim = 64;
  info.vocab = 151936;
  info.max_pos = 4096;
  info.threads = 4;
  info.rope_theta = 1000000.0f;
  info.rms_eps = 1e-6f;
  roundtrip<ShardInfo>(info, encode_shard_info, decode_shard_info,
                       MsgType::HelloAck);
  const ShardInfo decoded =
      decode_shard_info(encode_shard_info(info));
  assert(decoded.layer_end == 16);
  assert(decoded.owns_head == 1);
  assert(decoded.rope_theta == 1000000.0f);

  ForwardTokens tokens;
  tokens.pos_start = 7;
  tokens.tokens = {151643, 42, 9707};
  roundtrip<ForwardTokens>(tokens, encode_forward_tokens,
                           decode_forward_tokens, MsgType::ForwardTokens);

  ForwardHidden hidden;
  hidden.pos_start = 3;
  hidden.dim = 4;
  hidden.hidden = {1.5f, -2.0f, 3.25f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  roundtrip<ForwardHidden>(hidden, encode_forward_hidden,
                           decode_forward_hidden, MsgType::ForwardHidden);
  const ForwardHidden hidden_back =
      decode_forward_hidden(encode_forward_hidden(hidden));
  assert(hidden_back.pos_start == 3);
  assert(hidden_back.dim == 4);
  assert(hidden_back.hidden == hidden.hidden);

  ResultLogits logits;
  logits.pos = 19;
  logits.logits = {0.1f, 0.2f, 0.3f};
  roundtrip<ResultLogits>(logits, encode_result_logits, decode_result_logits,
                          MsgType::ResultLogits);

  const ResultToken token{19, 151645};
  roundtrip<ResultToken>(token, encode_result_token, decode_result_token,
                         MsgType::ResultToken);
  const ResultToken token_back =
      decode_result_token(encode_result_token(token));
  assert(token_back.pos == 19);
  assert(token_back.token == 151645);
  roundtrip<ResultTokens>(ResultTokens{19, {10, 11, 12}},
                          encode_result_tokens, decode_result_tokens,
                          MsgType::ResultTokens);
  const ResultTokens tokens_back =
      decode_result_tokens(encode_result_tokens(ResultTokens{19, {10, 11, 12}}));
  assert(tokens_back.pos_start == 19);
  assert((tokens_back.tokens == std::vector<int32_t>{10, 11, 12}));
  const CachePosition position{23};
  roundtrip<CachePosition>(position, encode_cache_position,
                           decode_cache_position, MsgType::Rollback);
  assert(decode_cache_position(encode_cache_position(position)).pos == 23);
  assert((kFlagWantToken & 1u) != 0);
  assert((kFlagWantTokenBatch & 2u) != 0);

  roundtrip<ErrorInfo>(ErrorInfo{17, "boom"}, encode_error, decode_error,
                       MsgType::Error);

  Pair pair;
  send_simple(pair.a, MsgType::Reset, 9);
  const Message reset = recv_message(pair.b);
  assert(reset.type == MsgType::Reset);
  assert(reset.request_id == 9);
  assert(reset.payload.empty());
  std::cout << "payload roundtrips OK\n";
}

void put_u16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void put_u32(std::vector<uint8_t>& out, uint32_t v) {
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
  }
}

std::vector<uint8_t> header(uint32_t magic, uint16_t type, uint32_t size,
                            uint32_t checksum, uint32_t request_id = 0) {
  std::vector<uint8_t> out;
  put_u32(out, magic);
  put_u16(out, kProtocolVersion);
  put_u16(out, type);
  put_u32(out, 0);
  put_u32(out, request_id);
  put_u32(out, size);
  put_u32(out, checksum);
  return out;
}

template <typename Fn>
void expect_protocol_error(Fn fn) {
  bool threw = false;
  try {
    fn();
  } catch (const ProtocolError&) {
    threw = true;
  }
  assert(threw);
}

void test_rejects() {
  {
    Pair pair;
    const auto h = header(0xDEADBEEFu, 2, 0, 0);
    send_all(pair.a, h.data(), h.size());
    expect_protocol_error([&] { recv_message(pair.b); });
  }
  {
    Pair pair;
    const auto h = header(kMagic, 2, 4, 0);
    send_all(pair.a, h.data(), h.size());
    const uint8_t payload[4] = {1, 2, 3, 4};
    send_all(pair.a, payload, sizeof(payload));
    expect_protocol_error([&] { recv_message(pair.b); });
  }
  {
    Pair pair;
    const std::vector<uint8_t> payload(64, 0);
    const auto h = header(kMagic, 4, 64, crc32(payload.data(), payload.size()));
    send_all(pair.a, h.data(), h.size());
    send_all(pair.a, payload.data(), payload.size());
    expect_protocol_error([&] { recv_message(pair.b, 16); });
  }
  {
    Pair pair;
    send_simple(pair.a, MsgType::Hello, 0);
    expect_protocol_error([&] {
      recv_message(pair.b);
      decode_hello(std::vector<uint8_t>(1, 0));
    });
  }
  std::cout << "reject paths OK\n";
}

} // namespace

int main() {
  test_crc();
  test_payloads();
  test_rejects();
  std::cout << "test_protocol passed\n";
  return 0;
}
