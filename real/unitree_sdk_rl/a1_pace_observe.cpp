#include "a1_unitree_lowstate_wire.hpp"

#include <json-c/json.h>

#include <arpa/inet.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {

constexpr double kNominalReceiveRateHz = 500.0;
constexpr double kMinimumReceiveRateHz = 450.0;
constexpr double kMinimumCaptureCoverage = 0.95;
constexpr double kMinimumPeriodP05Ms = 1.5;
constexpr double kMaximumPeriodP95Ms = 3.0;
constexpr double kMaximumPeriodGapMs = 10.0;
constexpr double kMaximumKernelToUserAgeMs = 4.0;
constexpr double kMaximumCaptureTimeoutRatio = 0.05;

std::atomic<bool> g_stop_requested(false);

struct Options {
  double duration_s = 30.0;
  std::string output;
  std::string source_ip = "192.168.123.10";
  int local_port = 8080;
  int source_port = 8007;
  int receive_timeout_ms = 5;
  int startup_timeout_ms = 1000;
};

void handle_signal(int) {
  g_stop_requested.store(true);
}

std::uint64_t monotonic_ns() {
  return static_cast<std::uint64_t>(
      std::chrono::duration_cast<std::chrono::nanoseconds>(
          std::chrono::steady_clock::now().time_since_epoch())
          .count());
}

std::uint64_t realtime_ns() {
  timespec value = {};
  if (clock_gettime(CLOCK_REALTIME, &value) != 0) {
    throw std::runtime_error("clock_gettime(CLOCK_REALTIME) failed");
  }
  return static_cast<std::uint64_t>(value.tv_sec) * 1000000000ull +
         static_cast<std::uint64_t>(value.tv_nsec);
}

bool parse_int(const char* text, int& value) {
  if (text == nullptr || text[0] == '\0') return false;
  errno = 0;
  char* end = nullptr;
  const long parsed = std::strtol(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || parsed < 0 ||
      parsed > 2147483647L) {
    return false;
  }
  value = static_cast<int>(parsed);
  return true;
}

bool parse_double(const char* text, double& value) {
  if (text == nullptr || text[0] == '\0') return false;
  errno = 0;
  char* end = nullptr;
  const double parsed = std::strtod(text, &end);
  if (errno != 0 || end == text || *end != '\0' ||
      !std::isfinite(parsed)) {
    return false;
  }
  value = parsed;
  return true;
}

void print_usage(const char* program) {
  std::cout
      << "Usage: " << program << " --output ABSOLUTE_PATH [options]\n"
      << "  --duration SEC\n"
      << "  --local-port PORT\n"
      << "  --source-ip ADDRESS\n"
      << "  --source-port PORT\n"
      << "  --receive-timeout-ms N\n"
      << "  --startup-timeout-ms N\n";
}

bool parse_args(int argc, char** argv, Options& options) {
  for (int index = 1; index < argc; ++index) {
    const std::string argument(argv[index]);
    if (argument == "--help" || argument == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    }
    if (index + 1 >= argc) {
      std::cerr << "missing value after " << argument << "\n";
      return false;
    }
    const char* value = argv[++index];
    if (argument == "--output") {
      options.output = value;
    } else if (argument == "--duration") {
      if (!parse_double(value, options.duration_s)) return false;
    } else if (argument == "--local-port") {
      if (!parse_int(value, options.local_port)) return false;
    } else if (argument == "--source-ip") {
      options.source_ip = value;
    } else if (argument == "--source-port") {
      if (!parse_int(value, options.source_port)) return false;
    } else if (argument == "--receive-timeout-ms") {
      if (!parse_int(value, options.receive_timeout_ms)) return false;
    } else if (argument == "--startup-timeout-ms") {
      if (!parse_int(value, options.startup_timeout_ms)) return false;
    } else {
      std::cerr << "unknown option: " << argument << "\n";
      return false;
    }
  }
  if (options.output.empty() || options.output[0] != '/') {
    std::cerr << "--output must be an absolute path\n";
    return false;
  }
  if (options.duration_s <= 0.0 || options.duration_s > 3600.0 ||
      options.local_port < 1 || options.local_port > 65535 ||
      options.source_port < 1 || options.source_port > 65535 ||
      options.source_ip.empty() || options.receive_timeout_ms < 1 ||
      options.receive_timeout_ms > 1000 || options.startup_timeout_ms < 1 ||
      options.startup_timeout_ms > 10000) {
    std::cerr << "invalid observer option range\n";
    return false;
  }
  struct stat existing = {};
  if (lstat(options.output.c_str(), &existing) == 0 || errno != ENOENT) {
    std::cerr << "output already exists or cannot be inspected\n";
    return false;
  }
  return true;
}

double percentile(std::vector<double> values, double quantile) {
  if (values.empty()) return 0.0;
  std::sort(values.begin(), values.end());
  const double position = quantile * static_cast<double>(values.size() - 1);
  const std::size_t lower = static_cast<std::size_t>(position);
  const std::size_t upper = std::min(lower + 1, values.size() - 1);
  const double fraction = position - static_cast<double>(lower);
  return values[lower] + fraction * (values[upper] - values[lower]);
}

json_object* timing_object(const std::vector<double>& values) {
  json_object* result = json_object_new_object();
  json_object_object_add(result, "count",
                         json_object_new_int64(values.size()));
  if (values.empty()) {
    for (const char* name : {"min_ms", "mean_ms", "p05_ms", "p95_ms",
                             "max_ms"}) {
      json_object_object_add(result, name, json_object_new_null());
    }
    return result;
  }
  double sum = 0.0;
  double minimum = values[0];
  double maximum = values[0];
  for (double value : values) {
    sum += value;
    minimum = std::min(minimum, value);
    maximum = std::max(maximum, value);
  }
  json_object_object_add(result, "min_ms", json_object_new_double(minimum));
  json_object_object_add(
      result, "mean_ms",
      json_object_new_double(sum / static_cast<double>(values.size())));
  json_object_object_add(result, "p05_ms",
                         json_object_new_double(percentile(values, 0.05)));
  json_object_object_add(result, "p95_ms",
                         json_object_new_double(percentile(values, 0.95)));
  json_object_object_add(result, "max_ms", json_object_new_double(maximum));
  return result;
}

void write_all(int descriptor, const char* data, std::size_t size) {
  std::size_t offset = 0;
  while (offset < size) {
    const ssize_t written = write(descriptor, data + offset, size - offset);
    if (written < 0) {
      if (errno == EINTR) continue;
      throw std::runtime_error("failed to write observer report");
    }
    if (written == 0) throw std::runtime_error("short observer report write");
    offset += static_cast<std::size_t>(written);
  }
}

std::string parent_directory(const std::string& path) {
  const std::size_t separator = path.find_last_of('/');
  if (separator == 0) return "/";
  return path.substr(0, separator);
}

void publish_json_no_replace(const std::string& output, json_object* report) {
  const char* serialized =
      json_object_to_json_string_ext(report, JSON_C_TO_STRING_PRETTY);
  const std::string payload = std::string(serialized) + "\n";
  const std::string temporary =
      output + ".tmp." + std::to_string(static_cast<long long>(getpid())) +
      "." + std::to_string(static_cast<unsigned long long>(monotonic_ns()));
  int descriptor = open(temporary.c_str(),
                        O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW,
                        S_IRUSR | S_IWUSR);
  if (descriptor < 0) {
    throw std::runtime_error("cannot create observer report temporary file");
  }
  try {
    write_all(descriptor, payload.data(), payload.size());
    if (fsync(descriptor) != 0) {
      throw std::runtime_error("cannot flush observer report");
    }
    if (close(descriptor) != 0) {
      descriptor = -1;
      throw std::runtime_error("cannot close observer report");
    }
    descriptor = -1;
    if (link(temporary.c_str(), output.c_str()) != 0) {
      throw std::runtime_error("cannot publish observer report without replace");
    }
    if (unlink(temporary.c_str()) != 0) {
      throw std::runtime_error("cannot remove observer report temporary file");
    }
    const int directory_fd =
        open(parent_directory(output).c_str(), O_RDONLY | O_DIRECTORY);
    if (directory_fd >= 0) {
      fsync(directory_fd);
      close(directory_fd);
    }
  } catch (...) {
    if (descriptor >= 0) close(descriptor);
    unlink(temporary.c_str());
    throw;
  }
}

bool kernel_timestamp_ns(const msghdr& message, std::uint64_t& timestamp_ns) {
  for (cmsghdr* control = CMSG_FIRSTHDR(&message); control != nullptr;
       control = CMSG_NXTHDR(const_cast<msghdr*>(&message), control)) {
    if (control->cmsg_level == SOL_SOCKET &&
        control->cmsg_type == SO_TIMESTAMPNS &&
        control->cmsg_len >= CMSG_LEN(sizeof(timespec))) {
      timespec value = {};
      std::memcpy(&value, CMSG_DATA(control), sizeof(value));
      timestamp_ns = static_cast<std::uint64_t>(value.tv_sec) * 1000000000ull +
                     static_cast<std::uint64_t>(value.tv_nsec);
      return true;
    }
  }
  return false;
}

int open_receive_socket(const Options& options) {
  const int descriptor = socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0);
  if (descriptor < 0) throw std::runtime_error("cannot create RX socket");
  timeval timeout = {};
  timeout.tv_sec = options.receive_timeout_ms / 1000;
  timeout.tv_usec = (options.receive_timeout_ms % 1000) * 1000;
  const int enabled = 1;
  if (setsockopt(descriptor, SOL_SOCKET, SO_RCVTIMEO, &timeout,
                 sizeof(timeout)) != 0 ||
      setsockopt(descriptor, SOL_SOCKET, SO_TIMESTAMPNS, &enabled,
                 sizeof(enabled)) != 0) {
    close(descriptor);
    throw std::runtime_error("cannot configure RX socket");
  }
  sockaddr_in local = {};
  local.sin_family = AF_INET;
  local.sin_port = htons(static_cast<std::uint16_t>(options.local_port));
  local.sin_addr.s_addr = htonl(INADDR_ANY);
  if (bind(descriptor, reinterpret_cast<const sockaddr*>(&local),
           sizeof(local)) != 0) {
    close(descriptor);
    throw std::runtime_error("cannot bind RX socket");
  }
  sockaddr_in source = {};
  source.sin_family = AF_INET;
  source.sin_port = htons(static_cast<std::uint16_t>(options.source_port));
  if (inet_pton(AF_INET, options.source_ip.c_str(), &source.sin_addr) != 1 ||
      connect(descriptor, reinterpret_cast<const sockaddr*>(&source),
              sizeof(source)) != 0) {
    close(descriptor);
    throw std::runtime_error("cannot connect RX socket to expected peer");
  }
  return descriptor;
}

}  // namespace

int main(int argc, char** argv) {
  Options options;
  if (!parse_args(argc, argv, options)) return 2;
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  int receive_socket = -1;
  try {
    receive_socket = open_receive_socket(options);
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    return 2;
  }

  std::vector<double> receive_period_ms;
  std::vector<double> kernel_to_user_age_ms;
  receive_period_ms.reserve(
      static_cast<std::size_t>(options.duration_s * kNominalReceiveRateHz) + 8);
  kernel_to_user_age_ms.reserve(receive_period_ms.capacity() + 1);
  std::map<std::uint32_t, std::size_t> forward_tick_deltas;
  std::size_t receive_calls = 0;
  std::size_t startup_timeouts = 0;
  std::size_t capture_timeouts = 0;
  std::size_t received_datagrams = 0;
  std::size_t valid_packets = 0;
  std::size_t length_rejections = 0;
  std::size_t timestamp_rejections = 0;
  std::size_t wire_rejections = 0;
  std::size_t duplicate_ticks = 0;
  std::size_t backward_ticks = 0;
  std::size_t timestamp_regressions = 0;
  std::size_t transport_errors = 0;
  bool capture_started = false;
  bool has_tick = false;
  std::uint32_t last_tick = 0;
  bool has_kernel_timestamp = false;
  std::uint64_t first_kernel_timestamp_ns = 0;
  std::uint64_t last_kernel_timestamp_ns = 0;
  std::uint64_t capture_started_monotonic_ns = 0;

  const std::uint64_t program_started_ns = monotonic_ns();
  const std::uint64_t startup_timeout_ns =
      static_cast<std::uint64_t>(options.startup_timeout_ms) * 1000000ull;
  const std::uint64_t duration_ns =
      static_cast<std::uint64_t>(options.duration_s * 1.0e9);

  while (!g_stop_requested.load()) {
    const std::uint64_t loop_now_ns = monotonic_ns();
    if (!capture_started &&
        loop_now_ns - program_started_ns >= startup_timeout_ns) {
      break;
    }
    if (capture_started &&
        loop_now_ns - capture_started_monotonic_ns >= duration_ns) {
      break;
    }

    alignas(4) std::array<std::uint8_t,
                          a1_base::unitree::kA1LowStateWireBytes>
        bytes = {};
    iovec vector = {};
    vector.iov_base = bytes.data();
    vector.iov_len = bytes.size();
    std::array<char, CMSG_SPACE(sizeof(timespec))> control = {};
    msghdr message = {};
    message.msg_iov = &vector;
    message.msg_iovlen = 1;
    message.msg_control = control.data();
    message.msg_controllen = control.size();
    ++receive_calls;
    const ssize_t received = recvmsg(receive_socket, &message, MSG_TRUNC);
    const std::uint64_t observed_monotonic_ns = monotonic_ns();
    if (received < 0) {
      if (errno == EAGAIN || errno == EWOULDBLOCK) {
        if (capture_started) {
          ++capture_timeouts;
        } else {
          ++startup_timeouts;
        }
        continue;
      }
      if (errno == EINTR) continue;
      ++transport_errors;
      continue;
    }
    ++received_datagrams;
    if ((message.msg_flags & MSG_TRUNC) != 0 ||
        received != static_cast<ssize_t>(bytes.size())) {
      ++length_rejections;
      continue;
    }
    std::uint64_t received_kernel_ns = 0;
    if (!kernel_timestamp_ns(message, received_kernel_ns)) {
      ++timestamp_rejections;
      continue;
    }
    const std::uint64_t observed_realtime_ns = realtime_ns();
    if (observed_realtime_ns < received_kernel_ns) {
      ++timestamp_rejections;
      continue;
    }
    a1_base::unitree::A1LowStateWireInfo wire_info = {};
    std::string wire_reason;
    if (!a1_base::unitree::validate_a1_lowstate_wire(
            bytes.data(), bytes.size(), wire_info, wire_reason)) {
      ++wire_rejections;
      continue;
    }

    if (!capture_started) {
      capture_started = true;
      capture_started_monotonic_ns = observed_monotonic_ns;
      first_kernel_timestamp_ns = received_kernel_ns;
    }
    ++valid_packets;
    kernel_to_user_age_ms.push_back(
        static_cast<double>(observed_realtime_ns - received_kernel_ns) * 1.0e-6);
    if (has_kernel_timestamp) {
      if (received_kernel_ns <= last_kernel_timestamp_ns) {
        ++timestamp_regressions;
      } else {
        receive_period_ms.push_back(
            static_cast<double>(received_kernel_ns - last_kernel_timestamp_ns) *
            1.0e-6);
      }
    }
    last_kernel_timestamp_ns = received_kernel_ns;
    has_kernel_timestamp = true;

    if (!has_tick) {
      last_tick = wire_info.tick_us;
      has_tick = true;
    } else {
      const std::uint32_t delta = wire_info.tick_us - last_tick;
      if (delta == 0u) {
        ++duplicate_ticks;
      } else if (delta < 0x80000000u) {
        ++forward_tick_deltas[delta];
        last_tick = wire_info.tick_us;
      } else {
        ++backward_ticks;
      }
    }
  }
  const std::uint64_t ended_ns = monotonic_ns();
  close(receive_socket);

  std::uint32_t dominant_tick_step_us = 0;
  std::size_t dominant_tick_count = 0;
  std::size_t forward_tick_count = 0;
  for (const auto& item : forward_tick_deltas) {
    forward_tick_count += item.second;
    if (item.second > dominant_tick_count) {
      dominant_tick_step_us = item.first;
      dominant_tick_count = item.second;
    }
  }
  const std::size_t minimum_valid_packets = static_cast<std::size_t>(
      std::ceil(options.duration_s * kMinimumReceiveRateHz));
  const double capture_span_s =
      valid_packets > 1 && last_kernel_timestamp_ns >= first_kernel_timestamp_ns
          ? static_cast<double>(last_kernel_timestamp_ns -
                                first_kernel_timestamp_ns) *
                1.0e-9
          : 0.0;
  const double timeout_ratio =
      capture_started
          ? static_cast<double>(capture_timeouts) /
                static_cast<double>(valid_packets + capture_timeouts)
          : 1.0;
  const double period_p05_ms = percentile(receive_period_ms, 0.05);
  const double period_p95_ms = percentile(receive_period_ms, 0.95);
  const double period_max_ms = receive_period_ms.empty()
                                   ? 0.0
                                   : *std::max_element(receive_period_ms.begin(),
                                                       receive_period_ms.end());
  const double maximum_age_ms = kernel_to_user_age_ms.empty()
                                    ? 0.0
                                    : *std::max_element(
                                          kernel_to_user_age_ms.begin(),
                                          kernel_to_user_age_ms.end());

  const bool packet_count_pass = valid_packets >= minimum_valid_packets;
  const bool coverage_pass =
      capture_span_s >= options.duration_s * kMinimumCaptureCoverage;
  const bool receive_period_pass =
      !receive_period_ms.empty() && period_p05_ms >= kMinimumPeriodP05Ms &&
      period_p95_ms <= kMaximumPeriodP95Ms &&
      period_max_ms <= kMaximumPeriodGapMs;
  const bool receive_age_pass = !kernel_to_user_age_ms.empty() &&
                                maximum_age_ms <= kMaximumKernelToUserAgeMs;
  const bool tick_pass = valid_packets > 1 && duplicate_ticks == 0 &&
                         backward_ticks == 0 && forward_tick_deltas.size() == 1 &&
                         forward_tick_count == valid_packets - 1;
  const bool integrity_pass = length_rejections == 0 &&
                              timestamp_rejections == 0 &&
                              wire_rejections == 0 &&
                              timestamp_regressions == 0 &&
                              transport_errors == 0;
  const bool timeout_pass = timeout_ratio <= kMaximumCaptureTimeoutRatio;
  const bool passed = !g_stop_requested.load() && capture_started &&
                      packet_count_pass && coverage_pass &&
                      receive_period_pass && receive_age_pass && tick_pass &&
                      integrity_pass && timeout_pass;

  json_object* report = json_object_new_object();
  json_object_object_add(report, "schema_version",
                         json_object_new_string(
                             "a1_pace_receive_only_timing/v1"));
  json_object_object_add(report, "status",
                         json_object_new_string(passed ? "PASS" : "FAIL"));
  json_object_object_add(report, "physical_motion_authorized",
                         json_object_new_boolean(false));
  json_object_object_add(report, "transport_mode",
                         json_object_new_string("posix_receive_only"));
  json_object_object_add(report, "peer_filter_mode",
                         json_object_new_string("connected_udp"));
  json_object_object_add(report, "send_api_linked",
                         json_object_new_boolean(false));
  json_object_object_add(report, "runtime_outbound_proof_required",
                         json_object_new_boolean(true));
  json_object_object_add(report, "scheduled_wake_lateness_available",
                         json_object_new_boolean(false));
  json_object_object_add(
      report, "receive_age_semantics",
      json_object_new_string("kernel_receive_to_user_observation"));
  json_object_object_add(report, "source_ip",
                         json_object_new_string(options.source_ip.c_str()));
  json_object_object_add(report, "source_port",
                         json_object_new_int(options.source_port));
  json_object_object_add(report, "local_port",
                         json_object_new_int(options.local_port));
  json_object_object_add(report, "low_state_wire_size_bytes",
                         json_object_new_int64(
                             a1_base::unitree::kA1LowStateWireBytes));
  json_object_object_add(report, "low_state_tick_unit",
                         json_object_new_string("us"));
  json_object_object_add(report, "requested_duration_s",
                         json_object_new_double(options.duration_s));
  json_object_object_add(report, "started_monotonic_ns",
                         json_object_new_int64(program_started_ns));
  json_object_object_add(report, "ended_monotonic_ns",
                         json_object_new_int64(ended_ns));
  json_object_object_add(report, "capture_started",
                         json_object_new_boolean(capture_started));
  json_object_object_add(report, "capture_span_s",
                         json_object_new_double(capture_span_s));
  json_object_object_add(report, "receive_calls",
                         json_object_new_int64(receive_calls));
  json_object_object_add(report, "startup_timeouts",
                         json_object_new_int64(startup_timeouts));
  json_object_object_add(report, "capture_timeouts",
                         json_object_new_int64(capture_timeouts));
  json_object_object_add(report, "capture_timeout_ratio",
                         json_object_new_double(timeout_ratio));
  json_object_object_add(report, "received_datagrams",
                         json_object_new_int64(received_datagrams));
  json_object_object_add(report, "valid_packets",
                         json_object_new_int64(valid_packets));
  json_object_object_add(report, "minimum_valid_packets",
                         json_object_new_int64(minimum_valid_packets));
  json_object_object_add(report, "length_rejections",
                         json_object_new_int64(length_rejections));
  json_object_object_add(report, "timestamp_rejections",
                         json_object_new_int64(timestamp_rejections));
  json_object_object_add(report, "wire_rejections",
                         json_object_new_int64(wire_rejections));
  json_object_object_add(report, "transport_errors",
                         json_object_new_int64(transport_errors));
  json_object_object_add(report, "duplicate_ticks",
                         json_object_new_int64(duplicate_ticks));
  json_object_object_add(report, "backward_ticks",
                         json_object_new_int64(backward_ticks));
  json_object_object_add(report, "timestamp_regressions",
                         json_object_new_int64(timestamp_regressions));
  json_object_object_add(report, "dominant_forward_tick_step_us",
                         json_object_new_int64(dominant_tick_step_us));
  json_object_object_add(report, "dominant_forward_tick_count",
                         json_object_new_int64(dominant_tick_count));
  json_object_object_add(report, "host_receive_period",
                         timing_object(receive_period_ms));
  json_object_object_add(report, "kernel_to_user_receive_age",
                         timing_object(kernel_to_user_age_ms));

  json_object* thresholds = json_object_new_object();
  json_object_object_add(thresholds, "nominal_receive_rate_hz",
                         json_object_new_double(kNominalReceiveRateHz));
  json_object_object_add(thresholds, "minimum_receive_rate_hz",
                         json_object_new_double(kMinimumReceiveRateHz));
  json_object_object_add(thresholds, "minimum_capture_coverage",
                         json_object_new_double(kMinimumCaptureCoverage));
  json_object_object_add(thresholds, "minimum_period_p05_ms",
                         json_object_new_double(kMinimumPeriodP05Ms));
  json_object_object_add(thresholds, "maximum_period_p95_ms",
                         json_object_new_double(kMaximumPeriodP95Ms));
  json_object_object_add(thresholds, "maximum_period_gap_ms",
                         json_object_new_double(kMaximumPeriodGapMs));
  json_object_object_add(thresholds, "maximum_kernel_to_user_age_ms",
                         json_object_new_double(kMaximumKernelToUserAgeMs));
  json_object_object_add(thresholds, "maximum_capture_timeout_ratio",
                         json_object_new_double(kMaximumCaptureTimeoutRatio));
  json_object_object_add(report, "thresholds", thresholds);

  json_object* checks = json_object_new_object();
  json_object_object_add(checks, "packet_count", json_object_new_boolean(packet_count_pass));
  json_object_object_add(checks, "continuous_coverage", json_object_new_boolean(coverage_pass));
  json_object_object_add(checks, "receive_period", json_object_new_boolean(receive_period_pass));
  json_object_object_add(checks, "receive_age", json_object_new_boolean(receive_age_pass));
  json_object_object_add(checks, "stable_tick_step", json_object_new_boolean(tick_pass));
  json_object_object_add(checks, "packet_integrity", json_object_new_boolean(integrity_pass));
  json_object_object_add(checks, "timeout_ratio", json_object_new_boolean(timeout_pass));
  json_object_object_add(report, "checks", checks);

  try {
    publish_json_no_replace(options.output, report);
  } catch (const std::exception& error) {
    json_object_put(report);
    std::cerr << error.what() << "\n";
    return 2;
  }
  json_object_put(report);
  std::cout << (passed ? "PASS" : "FAIL")
            << " a1_pace_observe valid_packets=" << valid_packets
            << " dominant_tick_step_us=" << dominant_tick_step_us << "\n";
  return passed ? 0 : 1;
}
