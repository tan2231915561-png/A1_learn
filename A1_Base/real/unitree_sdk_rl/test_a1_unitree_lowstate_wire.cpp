#include "a1_unitree_lowstate_wire.hpp"

#include "unitree_legged_sdk/comm.h"
#include "unitree_legged_sdk/udp.h"

#include <arpa/inet.h>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <limits>
#include <string>
#include <sys/socket.h>
#include <unistd.h>

namespace UNITREE_LEGGED_SDK {
std::uint32_t crc32(std::uint32_t* words, std::uint32_t word_count);
}

namespace {

using a1_base::unitree::kA1LowStateWireBytes;
using a1_base::unitree::kA1LowStateWireCrcOffset;
using a1_base::unitree::kA1LowStateWireCrcWordCount;
using a1_base::unitree::kA1LowStateWireTickOffset;

void write_u32(std::uint8_t* bytes, std::uint32_t value) {
  std::memcpy(bytes, &value, sizeof(value));
}

void write_float(std::uint8_t* bytes, float value) {
  std::memcpy(bytes, &value, sizeof(value));
}

std::array<std::uint8_t, kA1LowStateWireBytes> fixture() {
  std::array<std::uint8_t, kA1LowStateWireBytes> bytes = {};
  bytes[0] = a1_base::unitree::kA1LowStateLevelFlag;
  write_float(bytes.data() + 10, 1.0f);
  for (std::size_t motor = 0; motor < 12; ++motor) {
    const std::size_t offset = 63 + motor * 32;
    bytes[offset] = 0x0A;
    write_float(bytes.data() + offset + 1, static_cast<float>(0.01 * motor));
    write_float(bytes.data() + offset + 5, 0.0f);
    write_float(bytes.data() + offset + 13, static_cast<float>(0.01 * motor));
    write_float(bytes.data() + offset + 17, 0.0f);
    bytes[offset + 23] = 35;
  }
  write_u32(bytes.data() + kA1LowStateWireTickOffset, 2000u);
  const std::uint32_t crc = a1_base::unitree::unitree_crc32(
      bytes.data(), kA1LowStateWireCrcWordCount);
  write_u32(bytes.data() + kA1LowStateWireCrcOffset, crc);
  return bytes;
}

bool expect(bool condition, const char* message) {
  if (!condition) std::cerr << "FAIL: " << message << "\n";
  return condition;
}

bool test_sdk_decode(
    const std::array<std::uint8_t, kA1LowStateWireBytes>& bytes) {
  const int local_port = 47000 + static_cast<int>(getpid() % 500) * 2;
  const int source_port = local_port + 1;
  UNITREE_LEGGED_SDK::UDP receiver(
      static_cast<std::uint16_t>(local_port), "127.0.0.1",
      static_cast<std::uint16_t>(source_port), 0,
      static_cast<int>(kA1LowStateWireBytes), 500);
  const int descriptor = socket(AF_INET, SOCK_DGRAM, 0);
  if (!expect(descriptor >= 0, "SDK oracle sender socket failed")) return false;
  sockaddr_in source = {};
  source.sin_family = AF_INET;
  source.sin_port = htons(static_cast<std::uint16_t>(source_port));
  source.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  sockaddr_in destination = {};
  destination.sin_family = AF_INET;
  destination.sin_port = htons(static_cast<std::uint16_t>(local_port));
  destination.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (!expect(bind(descriptor, reinterpret_cast<const sockaddr*>(&source),
                   sizeof(source)) == 0,
              "SDK oracle sender bind failed") ||
      !expect(sendto(descriptor, bytes.data(), bytes.size(), 0,
                     reinterpret_cast<const sockaddr*>(&destination),
                     sizeof(destination)) ==
                  static_cast<ssize_t>(bytes.size()),
              "SDK oracle datagram send failed")) {
    close(descriptor);
    return false;
  }
  const int receive_status = receiver.Recv();
  UNITREE_LEGGED_SDK::LowState state = {};
  receiver.GetRecv(state);
  close(descriptor);
  return expect(receive_status == 0, "pinned SDK rejected valid wire frame") &&
         expect(state.levelFlag == UNITREE_LEGGED_SDK::LOWLEVEL,
                "SDK wire level decode mismatch") &&
         expect(state.tick == 2000u, "SDK wire tick decode mismatch") &&
         expect(state.imu.quaternion[0] == 1.0f,
                "SDK wire quaternion decode mismatch") &&
         expect(std::abs(state.motorState[5].q - 0.05f) < 1.0e-6f,
                "SDK wire motor q decode mismatch") &&
         expect(state.motorState[5].dq == 0.0f,
                "SDK wire motor dq decode mismatch");
}

}  // namespace

int main() {
  alignas(4) std::array<std::uint8_t, kA1LowStateWireBytes> bytes = fixture();
  const std::uint32_t sdk_crc = UNITREE_LEGGED_SDK::crc32(
      reinterpret_cast<std::uint32_t*>(bytes.data()),
      static_cast<std::uint32_t>(kA1LowStateWireCrcWordCount));
  if (!expect(a1_base::unitree::unitree_crc32(
                  bytes.data(), kA1LowStateWireCrcWordCount) == sdk_crc,
              "local CRC differs from the pinned Unitree SDK")) {
    return 1;
  }
  a1_base::unitree::A1LowStateWireInfo info = {};
  std::string reason;
  if (!expect(a1_base::unitree::validate_a1_lowstate_wire(
                  bytes.data(), bytes.size(), info, reason),
              "valid SDK-wire fixture was rejected") ||
      !expect(info.tick_us == 2000u, "wire tick offset changed") ||
      !expect(info.expected_crc == sdk_crc, "wire CRC offset changed")) {
    return 1;
  }
  if (!test_sdk_decode(bytes)) return 1;
  if (!expect(!a1_base::unitree::validate_a1_lowstate_wire(
                  bytes.data(), bytes.size() - 1, info, reason),
              "short wire packet was accepted")) {
    return 1;
  }
  bytes[100] ^= 1u;
  if (!expect(!a1_base::unitree::validate_a1_lowstate_wire(
                  bytes.data(), bytes.size(), info, reason),
              "CRC-corrupt wire packet was accepted")) {
    return 1;
  }
  bytes = fixture();
  bytes[0] = 0x00;
  if (!expect(!a1_base::unitree::validate_a1_lowstate_wire(
                  bytes.data(), bytes.size(), info, reason),
              "HIGHLEVEL wire packet was accepted")) {
    return 1;
  }
  bytes = fixture();
  write_float(bytes.data() + 10, std::numeric_limits<float>::quiet_NaN());
  write_u32(bytes.data() + kA1LowStateWireCrcOffset,
            UNITREE_LEGGED_SDK::crc32(
                reinterpret_cast<std::uint32_t*>(bytes.data()),
                static_cast<std::uint32_t>(kA1LowStateWireCrcWordCount)));
  if (!expect(!a1_base::unitree::validate_a1_lowstate_wire(
                  bytes.data(), bytes.size(), info, reason),
              "non-finite wire IMU was accepted")) {
    return 1;
  }
  std::cout << "PASS a1_unitree_lowstate_wire\n";
  return 0;
}
