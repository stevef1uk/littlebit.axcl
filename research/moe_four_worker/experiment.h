#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace moe_experiment {

constexpr std::uint32_t kWorkers = 4;
constexpr std::uint32_t kMaxTokens = 64;
constexpr std::uint32_t kMaxExperts = 128;
constexpr std::uint32_t kMaxTopK = 8;
constexpr std::uint32_t kVersion = 2;
constexpr std::size_t kHeaderBytes = 40;
constexpr std::size_t kRecordBytes = 12;

enum class Type : std::uint32_t {
  Work = 1, Result = 2, Stop = 3, Stopped = 4, Deferred = 5, Resume = 6
};

struct Record {
  std::uint32_t route;
  std::uint32_t token;
  std::int32_t value;
};

struct Frame {
  Type type;
  std::uint32_t experiment;
  std::uint32_t request;
  std::uint32_t worker;
  std::uint32_t expert;
  std::uint32_t status;
  std::vector<Record> records;
};

std::vector<std::uint8_t> encode_frame(const Frame& frame);
Frame decode_frame(const std::vector<std::uint8_t>& bytes);

struct Input {
  std::uint32_t experiment = 1;
  std::vector<std::int32_t> tokens;
  std::vector<float> logits;
  std::vector<std::size_t> owners;
  std::size_t top_k = 1;
  int timeout_ms = 2000;
};

enum class Fault {
  None, Duplicate, Missing, Exit, Timeout, WrongOwner, UnexpectedRoute,
  BadWorkVersion, WrongWorkOwner, WrongWorkExpert, WrongWorkRoute, WrongWorkToken,
  WrongWorkValue, WrongResultValue, TruncatedWork, ExtraAfterStop, Reorder, CheckFd
};
struct FaultInjection {
  Fault kind = Fault::None;
  std::uint32_t worker = 0;
  int notify_fd = -1;
  int inspect_fd = -1;
  std::uint32_t fail_after_notices = kWorkers;
  std::uint32_t pause_before_notice = kWorkers;
};

std::vector<float> reference(const Input& input);
std::vector<float> run(const Input& input, FaultInjection fault = {},
                       std::vector<std::uint32_t>* completion_order = nullptr);

} // namespace moe_experiment
