#include "a1_unitree_lowstate_wire.hpp"

#include <arpa/inet.h>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

namespace UNITREE_LEGGED_SDK {
std::uint32_t crc32(std::uint32_t* words, std::uint32_t word_count);
}

namespace {

using a1_base::unitree::kA1LowStateWireBytes;
using a1_base::unitree::kA1LowStateWireCrcOffset;
using a1_base::unitree::kA1LowStateWireCrcWordCount;
using a1_base::unitree::kA1LowStateWireTickOffset;

struct Options {
  int source_port = 0;
  int destination_port = 0;
  int count = 0;
  int period_us = 0;
  int startup_delay_ms = 0;
  int wire_bytes = static_cast<int>(kA1LowStateWireBytes);
  int tick_step_us = 2000;
  int alternate_tick_step_us = 0;
};

bool parse_nonnegative(const char* text, int& value) {
  errno = 0;
  char* end = nullptr;
  const long parsed = std::strtol(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || parsed < 0 ||
      parsed > 1000000) {
    return false;
  }
  value = static_cast<int>(parsed);
  return true;
}

void write_u32(std::uint8_t* bytes, std::uint32_t value) {
  std::memcpy(bytes, &value, sizeof(value));
}

void write_float(std::uint8_t* bytes, float value) {
  std::memcpy(bytes, &value, sizeof(value));
}

void build_packet(std::array<std::uint8_t, kA1LowStateWireBytes>& bytes,
                  std::uint32_t tick_us,
                  int packet_index) {
  bytes.fill(0);
  bytes[0] = a1_base::unitree::kA1LowStateLevelFlag;
  write_float(bytes.data() + 10, 1.0f);
  for (std::size_t motor = 0; motor < 12; ++motor) {
    const std::size_t offset = 63 + motor * 32;
    bytes[offset] = 0x0A;
    write_float(bytes.data() + offset + 1, static_cast<float>(0.01 * motor));
    write_float(bytes.data() + offset + 5,
                static_cast<float>(0.001 * packet_index));
    write_float(bytes.data() + offset + 13, static_cast<float>(0.01 * motor));
    write_float(bytes.data() + offset + 17,
                static_cast<float>(0.001 * packet_index));
    bytes[offset + 23] = 35;
  }
  write_u32(bytes.data() + kA1LowStateWireTickOffset, tick_us);
  const std::uint32_t crc = UNITREE_LEGGED_SDK::crc32(
      reinterpret_cast<std::uint32_t*>(bytes.data()),
      static_cast<std::uint32_t>(kA1LowStateWireCrcWordCount));
  write_u32(bytes.data() + kA1LowStateWireCrcOffset, crc);
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    if (index + 1 >= argc) return 2;
    const std::string argument(argv[index]);
    int* destination = nullptr;
    if (argument == "--source-port") destination = &options.source_port;
    if (argument == "--destination-port") {
      destination = &options.destination_port;
    }
    if (argument == "--count") destination = &options.count;
    if (argument == "--period-us") destination = &options.period_us;
    if (argument == "--startup-delay-ms") {
      destination = &options.startup_delay_ms;
    }
    if (argument == "--wire-bytes") destination = &options.wire_bytes;
    if (argument == "--tick-step-us") destination = &options.tick_step_us;
    if (argument == "--alternate-tick-step-us") {
      destination = &options.alternate_tick_step_us;
    }
    if (destination == nullptr ||
        !parse_nonnegative(argv[++index], *destination)) {
      return 2;
    }
  }
  if (options.source_port < 1 || options.source_port > 65535 ||
      options.destination_port < 1 || options.destination_port > 65535 ||
      options.count < 2 || options.period_us < 1 || options.tick_step_us < 1 ||
      options.wire_bytes < 1 ||
      options.wire_bytes > static_cast<int>(kA1LowStateWireBytes)) {
    return 2;
  }

  const int descriptor = socket(AF_INET, SOCK_DGRAM, 0);
  if (descriptor < 0) return 1;
  sockaddr_in source = {};
  source.sin_family = AF_INET;
  source.sin_port = htons(static_cast<std::uint16_t>(options.source_port));
  source.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (bind(descriptor, reinterpret_cast<const sockaddr*>(&source),
           sizeof(source)) != 0) {
    close(descriptor);
    return 1;
  }
  sockaddr_in destination = {};
  destination.sin_family = AF_INET;
  destination.sin_port =
      htons(static_cast<std::uint16_t>(options.destination_port));
  destination.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  std::this_thread::sleep_for(
      std::chrono::milliseconds(options.startup_delay_ms));

  std::uint32_t tick_us = 0;
  for (int packet = 0; packet < options.count; ++packet) {
    const int tick_step = options.alternate_tick_step_us > 0 && packet % 2 == 1
                              ? options.alternate_tick_step_us
                              : options.tick_step_us;
    tick_us += static_cast<std::uint32_t>(tick_step);
    alignas(4) std::array<std::uint8_t, kA1LowStateWireBytes> bytes;
    build_packet(bytes, tick_us, packet);
    const ssize_t sent = sendto(
        descriptor, bytes.data(), static_cast<std::size_t>(options.wire_bytes),
        0, reinterpret_cast<const sockaddr*>(&destination),
        sizeof(destination));
    if (sent != options.wire_bytes) {
      close(descriptor);
      return 1;
    }
    std::this_thread::sleep_for(
        std::chrono::microseconds(options.period_us));
  }
  close(descriptor);
  std::cout << "a1_pace_observer_loopback_sender count=" << options.count
            << " wire_bytes=" << options.wire_bytes << "\n";
  return 0;
}
