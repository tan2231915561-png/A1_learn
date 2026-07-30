#include "a1_unitree_lowstate_wire.hpp"

#include <cmath>
#include <cstring>

#if !defined(__BYTE_ORDER__) || __BYTE_ORDER__ != __ORDER_LITTLE_ENDIAN__
#error "The pinned Unitree A1 wire contract requires a little-endian target"
#endif

namespace a1_base {
namespace unitree {
namespace {

constexpr std::size_t kImuOffset = 10;
constexpr std::size_t kMotorOffset = 63;
constexpr std::size_t kMotorStride = 32;
constexpr std::size_t kA1MotorCount = 12;

std::uint32_t read_u32(const std::uint8_t* bytes) {
  std::uint32_t value = 0;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

float read_float(const std::uint8_t* bytes) {
  float value = 0.0f;
  std::memcpy(&value, bytes, sizeof(value));
  return value;
}

bool finite(float value) {
  return std::isfinite(static_cast<double>(value));
}

}  // namespace

std::uint32_t unitree_crc32(const std::uint8_t* bytes,
                            std::size_t word_count) {
  std::uint32_t crc = 0xffffffffu;
  for (std::size_t word_index = 0; word_index < word_count; ++word_index) {
    const std::uint32_t data = read_u32(bytes + word_index * 4);
    std::uint32_t bit = 0x80000000u;
    for (int bit_index = 0; bit_index < 32; ++bit_index) {
      const bool carry = (crc & 0x80000000u) != 0u;
      crc <<= 1u;
      if (carry) crc ^= 0x04c11db7u;
      if ((data & bit) != 0u) crc ^= 0x04c11db7u;
      bit >>= 1u;
    }
  }
  return crc;
}

bool validate_a1_lowstate_wire(const std::uint8_t* bytes,
                               std::size_t size,
                               A1LowStateWireInfo& info,
                               std::string& reason) {
  if (bytes == nullptr || size != kA1LowStateWireBytes) {
    reason = "unexpected A1 LowState wire length";
    return false;
  }
  if (bytes[0] != kA1LowStateLevelFlag) {
    reason = "unexpected A1 LowState level flag";
    return false;
  }
  info.expected_crc = read_u32(bytes + kA1LowStateWireCrcOffset);
  info.computed_crc = unitree_crc32(bytes, kA1LowStateWireCrcWordCount);
  if (info.expected_crc != info.computed_crc) {
    reason = "A1 LowState CRC mismatch";
    return false;
  }
  double quaternion_norm_squared = 0.0;
  for (std::size_t axis = 0; axis < 4; ++axis) {
    const float value = read_float(bytes + kImuOffset + axis * 4);
    if (!finite(value)) {
      reason = "non-finite A1 LowState quaternion";
      return false;
    }
    quaternion_norm_squared += static_cast<double>(value) * value;
  }
  const double quaternion_norm = std::sqrt(quaternion_norm_squared);
  if (quaternion_norm < 0.5 || quaternion_norm > 1.5) {
    reason = "invalid A1 LowState quaternion norm";
    return false;
  }
  for (std::size_t axis = 0; axis < 9; ++axis) {
    if (!finite(read_float(bytes + kImuOffset + 16 + axis * 4))) {
      reason = "non-finite A1 LowState IMU vector";
      return false;
    }
  }
  for (std::size_t motor = 0; motor < kA1MotorCount; ++motor) {
    const std::size_t offset = kMotorOffset + motor * kMotorStride;
    if (!finite(read_float(bytes + offset + 1)) ||
        !finite(read_float(bytes + offset + 5)) ||
        !finite(read_float(bytes + offset + 13)) ||
        !finite(read_float(bytes + offset + 17))) {
      reason = "non-finite A1 LowState motor field";
      return false;
    }
  }
  info.tick_us = read_u32(bytes + kA1LowStateWireTickOffset);
  return true;
}

}  // namespace unitree
}  // namespace a1_base
