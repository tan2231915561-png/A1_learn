#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace a1_base {
namespace unitree {

constexpr std::size_t kA1LowStateWireBytes = 771;
constexpr std::size_t kA1LowStateWireCrcOffset = 767;
constexpr std::size_t kA1LowStateWireCrcWordCount = 191;
constexpr std::size_t kA1LowStateWireTickOffset = 719;
constexpr std::uint8_t kA1LowStateLevelFlag = 0xff;

struct A1LowStateWireInfo {
  std::uint32_t tick_us;
  std::uint32_t expected_crc;
  std::uint32_t computed_crc;
};

std::uint32_t unitree_crc32(const std::uint8_t* bytes,
                            std::size_t word_count);
bool validate_a1_lowstate_wire(const std::uint8_t* bytes,
                               std::size_t size,
                               A1LowStateWireInfo& info,
                               std::string& reason);

}  // namespace unitree
}  // namespace a1_base
