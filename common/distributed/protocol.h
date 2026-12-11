#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace littlebit::distributed {

constexpr uint32_t kMagic = 0x3244424Cu; // bytes 'L','B','D','2'
constexpr uint16_t kProtocolVersion = 2;
constexpr uint32_t kHeaderBytes = 24;
constexpr uint32_t kMaxPayloadBytes = 256u * 1024u * 1024u;

enum class MsgType : uint16_t {
  Hello = 0,
  HelloAck = 1,
  Reset = 2,
  ResetAck = 3,
  ForwardTokens = 4,
  ForwardHidden = 5,
  ResultLogits = 6,
  Error = 7,
  Shutdown = 8,
  Bye = 9,
  Ping = 10,
  Pong = 11,
  ResultToken = 12,
  Rollback = 13,
  RollbackAck = 14,
  ResultTokens = 15,
};

const char* msg_type_name(MsgType type);
bool is_known_msg_type(uint16_t value);

struct Message {
  MsgType type = MsgType::Ping;
  uint32_t flags = 0;
  uint32_t request_id = 0;
  std::vector<uint8_t> payload;
};

struct ProtocolError : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Hello role values.
constexpr uint32_t kRoleCoordinator = 0;
constexpr uint32_t kRolePrevious = 1;

// Forward request flag: the head stage should return an argmax token instead of
// the full logits vector.
constexpr uint32_t kFlagWantToken = 1u;
constexpr uint32_t kFlagWantTokenBatch = 2u;

struct Hello {
  uint32_t role = kRoleCoordinator;
  std::string name;
};

struct ShardInfo {
  uint32_t layer_begin = 0;
  uint32_t layer_end = 0;
  uint32_t owns_embed = 0;
  uint32_t owns_head = 0;
  uint32_t hidden = 0;
  uint32_t inter = 0;
  uint32_t layers = 0;
  uint32_t q_heads = 0;
  uint32_t kv_heads = 0;
  uint32_t head_dim = 0;
  uint32_t vocab = 0;
  uint32_t max_pos = 0;
  uint32_t threads = 1;
  float rope_theta = 0.0f;
  float rms_eps = 0.0f;
};

struct ForwardTokens {
  uint32_t pos_start = 0;
  std::vector<int32_t> tokens;
};

struct ForwardHidden {
  uint32_t pos_start = 0;
  uint32_t dim = 0;
  std::vector<float> hidden;
};

struct ResultLogits {
  uint32_t pos = 0;
  std::vector<float> logits;
};

struct ResultToken {
  uint32_t pos = 0;
  int32_t token = 0;
};

struct ResultTokens {
  uint32_t pos_start = 0;
  std::vector<int32_t> tokens;
};

struct CachePosition {
  uint32_t pos = 0;
};

struct ErrorInfo {
  int32_t code = 0;
  std::string message;
};

uint32_t crc32(const void* data, std::size_t size);

std::vector<uint8_t> encode_hello(const Hello& value);
Hello decode_hello(const std::vector<uint8_t>& payload);

std::vector<uint8_t> encode_shard_info(const ShardInfo& value);
ShardInfo decode_shard_info(const std::vector<uint8_t>& payload);

std::vector<uint8_t> encode_forward_tokens(const ForwardTokens& value);
ForwardTokens decode_forward_tokens(const std::vector<uint8_t>& payload);

std::vector<uint8_t> encode_forward_hidden(const ForwardHidden& value);
ForwardHidden decode_forward_hidden(const std::vector<uint8_t>& payload);

std::vector<uint8_t> encode_result_logits(const ResultLogits& value);
ResultLogits decode_result_logits(const std::vector<uint8_t>& payload);

std::vector<uint8_t> encode_result_token(const ResultToken& value);
ResultToken decode_result_token(const std::vector<uint8_t>& payload);

std::vector<uint8_t> encode_result_tokens(const ResultTokens& value);
ResultTokens decode_result_tokens(const std::vector<uint8_t>& payload);

std::vector<uint8_t> encode_cache_position(const CachePosition& value);
CachePosition decode_cache_position(const std::vector<uint8_t>& payload);

std::vector<uint8_t> encode_error(const ErrorInfo& value);
ErrorInfo decode_error(const std::vector<uint8_t>& payload);

Message make_message(MsgType type, uint32_t request_id,
                     std::vector<uint8_t> payload = {});

void send_message(int fd, const Message& message);
Message recv_message(int fd, uint32_t max_payload = kMaxPayloadBytes);
void send_simple(int fd, MsgType type, uint32_t request_id = 0);

} // namespace littlebit::distributed
