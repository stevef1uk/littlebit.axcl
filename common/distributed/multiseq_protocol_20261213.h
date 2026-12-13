#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "backends/arm_cpu/multiseq_step_20261213.h"
#include "common/distributed/protocol.h"

namespace littlebit::distributed::multiseq {

constexpr uint32_t kMagic = 0x314D424Cu;  // 'L','B','M','1'
constexpr uint16_t kVersion = 1;
constexpr uint32_t kHeaderBytes = 24;
constexpr uint32_t kMaxPayloadBytes = 256u * 1024u * 1024u;

enum class MsgType : uint16_t {
  Hello = 0,
  HelloAck = 1,
  AllocSlot = 2,
  AllocSlotAck = 3,
  FreeSlot = 4,
  RollbackSlot = 5,
  ResetAll = 6,
  Ack = 7,
  ForwardTokensBatch = 8,
  ForwardHiddenBatch = 9,
  ResultTokensBatch = 10,
  Error = 11,
  Shutdown = 12,
  Bye = 13,
};

struct Message {
  MsgType type = MsgType::Ack;
  uint32_t flags = 0;
  uint32_t request_id = 0;
  std::vector<uint8_t> payload;
};

struct MultiSeqShardInfo {
  uint32_t layer_begin = 0;
  uint32_t layer_end = 0;
  uint32_t owns_embed = 0;
  uint32_t owns_head = 0;
  uint32_t hidden = 0;
  uint32_t layers = 0;
  uint32_t vocab = 0;
  uint32_t max_pos = 0;
  uint32_t max_slots = 0;
  uint32_t threads = 1;
};

struct ForwardTokensBatchMsg {
  std::vector<int32_t> tokens;
  std::vector<cpu::SeqTokenRef> refs;
  // Indices into [0, tokens.size()) for which the head stage should compute
  // argmax next-token predictions.
  std::vector<uint32_t> head_rows;
};

struct ForwardHiddenBatchMsg {
  uint32_t dim = 0;
  std::vector<cpu::SeqTokenRef> refs;
  std::vector<uint32_t> head_rows;
  std::vector<float> hidden;
};

struct ResultTokensBatchMsg {
  std::vector<int32_t> tokens;
};

struct SlotIdMsg {
  int32_t slot = -1;
};

struct RollbackSlotMsg {
  int32_t slot = -1;
  int32_t new_pos = 0;
};

std::vector<uint8_t> encode_shard_info(const MultiSeqShardInfo& v);
MultiSeqShardInfo decode_shard_info(const std::vector<uint8_t>& p);

std::vector<uint8_t> encode_slot_id(const SlotIdMsg& v);
SlotIdMsg decode_slot_id(const std::vector<uint8_t>& p);

std::vector<uint8_t> encode_rollback_slot(const RollbackSlotMsg& v);
RollbackSlotMsg decode_rollback_slot(const std::vector<uint8_t>& p);

std::vector<uint8_t> encode_forward_tokens_batch(
    const ForwardTokensBatchMsg& v);
ForwardTokensBatchMsg decode_forward_tokens_batch(
    const std::vector<uint8_t>& p);

std::vector<uint8_t> encode_forward_hidden_batch(
    const ForwardHiddenBatchMsg& v);
ForwardHiddenBatchMsg decode_forward_hidden_batch(
    const std::vector<uint8_t>& p);

std::vector<uint8_t> encode_result_tokens_batch(const ResultTokensBatchMsg& v);
ResultTokensBatchMsg decode_result_tokens_batch(const std::vector<uint8_t>& p);

Message make_message(MsgType type, uint32_t request_id,
                     std::vector<uint8_t> payload = {});
void send_message(int fd, const Message& msg);
Message recv_message(int fd, uint32_t max_payload = kMaxPayloadBytes);
void send_simple(int fd, MsgType type, uint32_t request_id = 0);

}  // namespace littlebit::distributed::multiseq
