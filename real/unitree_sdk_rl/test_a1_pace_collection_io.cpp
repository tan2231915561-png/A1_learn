#include <array>
#include <cstdint>
#include <vector>

#define private public
#include "a1_base/pace_collector.hpp"
#undef private

#include "a1_pace_collection_io.hpp"

#include "a1_base/excitation.hpp"

#include <json-c/json.h>

#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

namespace {

const std::size_t kCycleCount = 15000;
const std::size_t kFitStart = 3000;
const std::size_t kFitEnd = 13000;
const std::uint64_t kDtNs = 2000000ULL;
const std::uint32_t kTickStep = 2000U;
const std::uint64_t kOriginNs = 1000000000ULL;

const char* const kUnitreeJointNames[12] = {
    "FR_hip", "FR_thigh", "FR_calf", "FL_hip", "FL_thigh", "FL_calf",
    "RR_hip", "RR_thigh", "RR_calf", "RL_hip", "RL_thigh", "RL_calf",
};

const char* const kPaceJointNames[12] = {
    "FL_hip_joint", "FR_hip_joint", "RL_hip_joint", "RR_hip_joint",
    "FL_thigh_joint", "FR_thigh_joint", "RL_thigh_joint", "RR_thigh_joint",
    "FL_calf_joint", "FR_calf_joint", "RL_calf_joint", "RR_calf_joint",
};

const int kPaceToUnitree[12] = {3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8};

bool g_inject_publish_race = false;
bool g_publish_race_injected = false;
const char kCompetitorCsv[] = "competitor CSV must survive\n";
bool g_inject_status_publish_race = false;
bool g_status_publish_race_injected = false;
const char kCompetitorStatus[] = "competitor status must survive\n";

bool has_suffix(const char* value, const char* suffix) {
  if (value == NULL || suffix == NULL) return false;
  const std::size_t value_length = std::strlen(value);
  const std::size_t suffix_length = std::strlen(suffix);
  return value_length >= suffix_length &&
         std::strcmp(value + value_length - suffix_length, suffix) == 0;
}

void inject_competitor_csv(int directory_fd, const char* path) {
  if (!g_inject_publish_race || g_publish_race_injected ||
      !has_suffix(path, "collection.csv")) {
    return;
  }
  const int fd = ::openat(directory_fd, path,
                          O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd < 0) return;
  const ssize_t wrote = ::write(fd, kCompetitorCsv,
                                sizeof(kCompetitorCsv) - 1);
  const int close_result = ::close(fd);
  if (wrote == static_cast<ssize_t>(sizeof(kCompetitorCsv) - 1) &&
      close_result == 0) {
    g_publish_race_injected = true;
  }
}

void inject_competitor_status(int directory_fd, const char* path) {
  if (!g_inject_status_publish_race || g_status_publish_race_injected ||
      !has_suffix(path, "collection.status.json")) {
    return;
  }
  const int fd = ::openat(directory_fd, path,
                          O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
  if (fd < 0) return;
  const ssize_t wrote = ::write(fd, kCompetitorStatus,
                                sizeof(kCompetitorStatus) - 1);
  const int close_result = ::close(fd);
  if (wrote == static_cast<ssize_t>(sizeof(kCompetitorStatus) - 1) &&
      close_result == 0) {
    g_status_publish_race_injected = true;
  }
}

}  // namespace

// These interceptors make the publication race reproducible without adding a
// test-only hook to the collector API.  The writer's old rename path overwrites
// the competitor; the no-replace linkat path must fail with EEXIST instead.
extern "C" int rename(const char* old_path, const char* new_path) {
  if (has_suffix(old_path, ".collection.csv.tmp")) {
    inject_competitor_csv(AT_FDCWD, new_path);
  }
  return static_cast<int>(::syscall(SYS_renameat2, AT_FDCWD, old_path,
                                    AT_FDCWD, new_path, 0));
}

extern "C" int linkat(int old_directory_fd,
                       const char* old_path,
                       int new_directory_fd,
                       const char* new_path,
                       int flags) {
  if (has_suffix(old_path, ".collection.csv.tmp")) {
    inject_competitor_csv(new_directory_fd, new_path);
  }
  if (has_suffix(old_path, ".collection.status.json.tmp")) {
    inject_competitor_status(new_directory_fd, new_path);
  }
  return static_cast<int>(::syscall(SYS_linkat, old_directory_fd, old_path,
                                    new_directory_fd, new_path, flags));
}

namespace {

bool expect(bool condition, const std::string& message) {
  if (!condition) {
    std::cerr << "FAIL a1_pace_collection_io: " << message << std::endl;
  }
  return condition;
}

bool path_exists(const std::string& path) {
  struct stat info;
  return ::lstat(path.c_str(), &info) == 0;
}

std::string join_path(const std::string& directory, const char* name) {
  return directory + "/" + name;
}

class TemporaryTree {
 public:
  TemporaryTree() : root_() {
    char path[] = "/tmp/a1_pace_collection_io.XXXXXX";
    char* created = ::mkdtemp(path);
    if (created != NULL) {
      root_ = created;
    }
  }

  ~TemporaryTree() {
    remove_output("collection");
    remove_output("failed");
    remove_output("existing");
    remove_output("publish_race");
    remove_output("status_publish_race");
    remove_output("invalid_dt");
    remove_output("protection_fault");
    remove_output("snapshot_fault");
    remove_output("flag_sentinels");
    if (!root_.empty()) {
      ::rmdir(root_.c_str());
    }
  }

  bool valid() const { return !root_.empty(); }
  std::string output(const char* name) const { return join_path(root_, name); }

 private:
  void remove_output(const char* name) {
    if (root_.empty()) return;
    const std::string directory = output(name);
    ::unlink(join_path(directory, "collection.csv").c_str());
    ::unlink(join_path(directory, "collection.status.json").c_str());
    ::unlink(join_path(directory, ".collection.csv.tmp").c_str());
    ::unlink(join_path(directory, ".collection.status.json.tmp").c_str());
    ::rmdir(directory.c_str());
  }

  std::string root_;
};

a1_base::ChirpConfig make_chirp_config() {
  a1_base::ChirpConfig config;
  config.dt_s = 0.002;
  config.duration_s = 20.0;
  config.f0_hz = 0.1;
  config.f1_hz = 10.0;
  for (std::size_t leg = 0; leg < 4; ++leg) {
    const std::size_t base = 3 * leg;
    const double sentinel = 0.001 * static_cast<double>(leg);
    config.center_rad.values[base] = sentinel;
    config.center_rad.values[base + 1] = 0.8 + sentinel;
    config.center_rad.values[base + 2] = -1.5 - sentinel;
  }
  for (std::size_t joint = 0; joint < 12; ++joint) {
    config.amplitude_rad.values[joint] = 0.005;
    config.direction.values[joint] = joint % 2 == 0 ? 1.0 : -1.0;
    config.phase_rad.values[joint] = 0.0;
  }
  return config;
}

a1_base::PaceCollectorConfig make_collector_config(
    const a1_base::ChirpConfig& chirp) {
  a1_base::PaceCollectorConfig config;
  config.center_rad = chirp.center_rad;
  config.dt_ns = kDtNs;
  config.low_state_tick_step = kTickStep;
  config.schedule.baseline_cycles = 1000;
  config.schedule.center_ramp_cycles = 1000;
  config.schedule.chirp_ramp_in_cycles = 1000;
  config.schedule.chirp_cycles = 10000;
  config.schedule.chirp_ramp_out_cycles = 1000;
  config.schedule.normal_damping_cycles = 1000;
  config.schedule.fault_damping_min_cycles = 1000;
  return config;
}

a1_base::A1LowState make_low_state(
    const a1_base::JointVector& measured,
    std::size_t cycle) {
  a1_base::A1LowState state;
  state.tick = static_cast<std::uint64_t>(cycle + 1) * kTickStep;
  state.timestamp_sec = static_cast<double>(cycle + 1) * 0.002;
  state.capability.has_motor_position = true;
  state.capability.has_motor_velocity = true;
  state.capability.has_motor_torque = true;
  state.capability.has_motor_mode = true;
  state.capability.has_motor_temperature = true;
  state.capability.has_imu_quaternion = true;
  state.capability.has_imu_gyro = true;
  state.capability.has_imu_acc = true;
  state.capability.has_imu_rpy = true;
  state.capability.has_foot_force = true;
  state.capability.has_foot_force_est = true;
  state.imu.quaternion[0] = 0.91;
  state.imu.quaternion[1] = 0.12;
  state.imu.quaternion[2] = 0.23;
  state.imu.quaternion[3] = 0.34;
  state.imu.rpy[0] = 0.01;
  state.imu.rpy[1] = 0.02;
  state.imu.rpy[2] = 0.03;
  state.imu.gyroscope[0] = 0.04;
  state.imu.gyroscope[1] = 0.05;
  state.imu.gyroscope[2] = 0.06;
  state.imu.accelerometer[0] = 0.07;
  state.imu.accelerometer[1] = 0.08;
  state.imu.accelerometer[2] = -9.81;
  state.imu.valid = true;
  for (std::size_t joint = 0; joint < 12; ++joint) {
    state.motor[joint].q = measured.values[joint];
    state.motor[joint].dq = 0.01 * static_cast<double>(joint + 1);
    state.motor[joint].tau_est = 0.02 * static_cast<double>(joint + 1);
    state.motor[joint].temperature = 35.0 + static_cast<double>(joint);
    state.motor[joint].mode = 10;
    state.motor[joint].valid = true;
  }
  for (std::size_t foot = 0; foot < 4; ++foot) {
    state.foot_force[foot] = 10.0 + static_cast<double>(foot);
    state.foot_force_valid[foot] = true;
    state.foot_force_est[foot] = 20.0 + static_cast<double>(foot);
    state.foot_force_est_valid[foot] = true;
  }
  return state;
}

bool run_nominal_collection(a1_base::PaceCollector& collector,
                            a1_base::JointVector& measured) {
  if (!collector.arm()) return false;
  for (std::size_t cycle = 0; cycle < kCycleCount; ++cycle) {
    a1_base::PaceCycleInput input;
    input.scheduled_wake_monotonic_ns =
        kOriginNs + static_cast<std::uint64_t>(cycle) * kDtNs;
    input.now_monotonic_ns = input.scheduled_wake_monotonic_ns;
    input.recv_monotonic_ns = input.now_monotonic_ns;
    input.state_received = true;
    input.low_state = make_low_state(measured, cycle);

    a1_base::PaceCyclePlan plan;
    if (!collector.begin_cycle(input, plan).plan_ready()) return false;

    a1_base::PaceProtectionResult protection;
    protection.transaction_id = plan.transaction_id;
    protection.pre_send_monotonic_ns =
        plan.command_requested ? input.now_monotonic_ns + 1000ULL : 0;
    protection.protection_sequence =
        plan.command_mode == a1_base::PaceCommandMode::Position
            ? a1_base::PaceProtectionSequence::PositionLimitThenPowerProtect
            : a1_base::PaceProtectionSequence::Bypassed;
    protection.sdk_requested_command = plan.command;
    protection.post_position_limit_command = plan.command;
    protection.post_power_protect_command = plan.command;

    a1_base::PaceSendPlan send_plan;
    if (!collector.finalize_protection(protection, send_plan).plan_ready()) {
      return false;
    }
    a1_base::PaceSendResult send_result;
    send_result.transaction_id = send_plan.transaction_id;
    if (send_plan.command_requested) {
      send_result.send_call_completed = true;
      send_result.final_pre_send_monotonic_ns = input.now_monotonic_ns + 1000ULL;
      send_result.send_monotonic_ns = input.now_monotonic_ns + 1000ULL;
      send_result.sent_command_snapshot = send_plan.command;
    }
    if (!collector.finish_send(send_result).send_recorded()) return false;

    if (send_plan.command_mode == a1_base::PaceCommandMode::Position) {
      for (std::size_t joint = 0; joint < 12; ++joint) {
        measured.values[joint] = send_plan.command.motor[joint].q_des -
                                 0.0001 * static_cast<double>(joint + 1);
      }
    }
  }
  return collector.complete() && collector.trial_valid();
}

bool run_protection_fault_collection(a1_base::PaceCollector& collector,
                                     const a1_base::JointVector& measured) {
  if (!collector.arm()) return false;
  for (std::size_t cycle = 0; cycle < 2; ++cycle) {
    a1_base::PaceCycleInput input;
    input.scheduled_wake_monotonic_ns =
        kOriginNs + static_cast<std::uint64_t>(cycle) * kDtNs;
    input.now_monotonic_ns = input.scheduled_wake_monotonic_ns;
    input.recv_monotonic_ns = input.now_monotonic_ns;
    input.state_received = true;
    input.low_state = make_low_state(measured, cycle);

    a1_base::PaceCyclePlan plan;
    if (!collector.begin_cycle(input, plan).plan_ready()) return false;
    if (cycle == 1 && plan.command_mode != a1_base::PaceCommandMode::Position) {
      return false;
    }
    a1_base::PaceProtectionResult protection;
    protection.transaction_id = plan.transaction_id;
    protection.pre_send_monotonic_ns =
        plan.command_requested ? input.now_monotonic_ns + 1000ULL : 0;
    protection.protection_sequence =
        plan.command_mode == a1_base::PaceCommandMode::Position
            ? a1_base::PaceProtectionSequence::PositionLimitThenPowerProtect
            : a1_base::PaceProtectionSequence::Bypassed;
    protection.sdk_requested_command = plan.command;
    protection.post_position_limit_command = plan.command;
    protection.post_power_protect_command = plan.command;
    if (cycle == 1) {
      protection.post_position_limit_command.motor[0].q_des += 0.001;
      protection.post_power_protect_command =
          protection.post_position_limit_command;
    }

    a1_base::PaceSendPlan send_plan;
    if (!collector.finalize_protection(protection, send_plan).plan_ready()) {
      return false;
    }
    if (cycle == 1 &&
        send_plan.command_mode != a1_base::PaceCommandMode::Damping) {
      return false;
    }
    a1_base::PaceSendResult send_result;
    send_result.transaction_id = send_plan.transaction_id;
    if (send_plan.command_requested) {
      send_result.send_call_completed = true;
      send_result.final_pre_send_monotonic_ns =
          input.now_monotonic_ns + 1000ULL;
      send_result.send_monotonic_ns = input.now_monotonic_ns + 1000ULL;
      send_result.sent_command_snapshot = send_plan.command;
    }
    if (!collector.finish_send(send_result).send_recorded()) return false;
  }
  return collector.state() == a1_base::PaceCollectorState::FaultDamping &&
         collector.stop_reason() == a1_base::PaceStopReason::JointClamp;
}

bool run_snapshot_fault_collection(a1_base::PaceCollector& collector,
                                   const a1_base::JointVector& measured) {
  if (!collector.arm()) return false;
  for (std::size_t cycle = 0; cycle < 2; ++cycle) {
    a1_base::PaceCycleInput input;
    input.scheduled_wake_monotonic_ns =
        kOriginNs + static_cast<std::uint64_t>(cycle) * kDtNs;
    input.now_monotonic_ns = input.scheduled_wake_monotonic_ns;
    input.recv_monotonic_ns = input.now_monotonic_ns;
    input.state_received = true;
    input.low_state = make_low_state(measured, cycle);
    a1_base::PaceCyclePlan plan;
    if (!collector.begin_cycle(input, plan).plan_ready()) return false;
    a1_base::PaceProtectionResult protection;
    protection.transaction_id = plan.transaction_id;
    protection.pre_send_monotonic_ns = input.now_monotonic_ns + 1000ULL;
    protection.protection_sequence =
        plan.command_mode == a1_base::PaceCommandMode::Position
            ? a1_base::PaceProtectionSequence::PositionLimitThenPowerProtect
            : a1_base::PaceProtectionSequence::Bypassed;
    protection.sdk_requested_command = plan.command;
    protection.post_position_limit_command = plan.command;
    protection.post_power_protect_command = plan.command;
    if (cycle == 1) {
      protection.sdk_requested_command.motor[0].q_des += 0.001;
      protection.post_position_limit_command = protection.sdk_requested_command;
      protection.post_power_protect_command = protection.sdk_requested_command;
    }
    a1_base::PaceSendPlan send_plan;
    if (!collector.finalize_protection(protection, send_plan).plan_ready()) {
      return false;
    }
    a1_base::PaceSendResult send_result;
    send_result.transaction_id = send_plan.transaction_id;
    send_result.send_call_completed = true;
    send_result.final_pre_send_monotonic_ns = input.now_monotonic_ns + 1000ULL;
    send_result.send_monotonic_ns = input.now_monotonic_ns + 1000ULL;
    send_result.sent_command_snapshot = send_plan.command;
    if (!collector.finish_send(send_result).send_recorded()) return false;
  }
  return collector.state() == a1_base::PaceCollectorState::FaultDamping &&
         collector.stop_reason() == a1_base::PaceStopReason::ProtocolFault;
}

std::string read_file(const std::string& path) {
  std::ifstream stream(path.c_str(), std::ios::in | std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(stream),
                     std::istreambuf_iterator<char>());
}

std::vector<std::string> split_csv_row(const std::string& row) {
  std::vector<std::string> fields;
  std::size_t start = 0;
  while (true) {
    const std::size_t comma = row.find(',', start);
    if (comma == std::string::npos) {
      fields.push_back(row.substr(start));
      return fields;
    }
    fields.push_back(row.substr(start, comma - start));
    start = comma + 1;
  }
}

std::string frozen_header() {
  const std::string source_path(__FILE__);
  const std::string marker("/real/unitree_sdk_rl/");
  const std::size_t marker_position = source_path.rfind(marker);
  if (marker_position == std::string::npos) return std::string();
  const std::string path = source_path.substr(0, marker_position) +
      "/contracts/a1_pace_golden_v1.csv";
  std::ifstream stream(path.c_str(), std::ios::in | std::ios::binary);
  std::string header;
  std::getline(stream, header);
  return header;
}

std::size_t column_index(const std::vector<std::string>& header,
                         const std::string& name) {
  for (std::size_t index = 0; index < header.size(); ++index) {
    if (header[index] == name) return index;
  }
  return header.size();
}

bool csv_number_is(const std::vector<std::string>& fields,
                   std::size_t index,
                   double expected) {
  if (index >= fields.size() || fields[index].empty()) return false;
  char* end = NULL;
  const double actual = std::strtod(fields[index].c_str(), &end);
  return end != fields[index].c_str() && *end == '\0' && actual == expected;
}

const char* expected_state(std::size_t index) {
  if (index < 1000) return "Baseline";
  if (index < 2000) return "CenterRamp";
  if (index < 3000) return "ChirpRampIn";
  if (index < 13000) return "Chirp";
  if (index < 14000) return "ChirpRampOut";
  return "NormalDamping";
}

bool position_state(std::size_t index) {
  return index >= 1000 && index < 14000;
}

bool validate_csv(const std::string& csv,
                  const a1_base::PaceSampleBuffer& buffer) {
  if (!expect(csv.find('\r') == std::string::npos, "CSV must be LF-only")) {
    return false;
  }
  std::istringstream stream(csv);
  std::string line;
  const std::string expected = frozen_header();
  if (!std::getline(stream, line) ||
      !expect(!expected.empty(), "cannot read frozen CSV header") ||
      !expect(line == expected, "CSV header mismatch")) {
    return false;
  }
  const std::vector<std::string> header = split_csv_row(expected);
  if (!expect(header.size() == 176, "frozen CSV header must have 176 fields")) {
    return false;
  }
  std::size_t rows = 0;
  while (std::getline(stream, line)) {
    const std::vector<std::string> fields = split_csv_row(line);
    if (!expect(fields.size() == header.size(),
                "CSV field count mismatch") ||
        !expect(fields[0] == std::to_string(rows), "sample index mismatch") ||
        !expect(fields[1] == expected_state(rows), "collector state mismatch") ||
        !expect(fields[2] == ((rows >= kFitStart && rows < kFitEnd) ? "1" : "0"),
                "fit flag mismatch")) {
      return false;
    }
    const a1_base::PaceRawSample& sample = buffer[rows];
    if (!expect(fields[column_index(header, "recv_monotonic_ns")] ==
                    std::to_string(sample.recv_monotonic_ns),
                "receive timestamp mismatch") ||
        !expect(fields[column_index(header, "low_state_tick")] ==
                    std::to_string(sample.measured_state.tick),
                "low-state tick mismatch") ||
        !expect(fields[column_index(header, "power_v")].empty() &&
                    fields[column_index(header, "power_a")].empty(),
                "unavailable power telemetry must be empty")) {
      return false;
    }
    const char* const imu_columns[13] = {
        "imu_qw", "imu_qx", "imu_qy", "imu_qz", "imu_roll", "imu_pitch",
        "imu_yaw", "gyro_x", "gyro_y", "gyro_z", "accel_x", "accel_y", "accel_z",
    };
    const double imu_values[13] = {
        sample.measured_state.imu.quaternion[0], sample.measured_state.imu.quaternion[1],
        sample.measured_state.imu.quaternion[2], sample.measured_state.imu.quaternion[3],
        sample.measured_state.imu.rpy[0], sample.measured_state.imu.rpy[1],
        sample.measured_state.imu.rpy[2], sample.measured_state.imu.gyroscope[0],
        sample.measured_state.imu.gyroscope[1], sample.measured_state.imu.gyroscope[2],
        sample.measured_state.imu.accelerometer[0], sample.measured_state.imu.accelerometer[1],
        sample.measured_state.imu.accelerometer[2],
    };
    for (std::size_t component = 0; component < 13; ++component) {
      if (!expect(csv_number_is(fields, column_index(header, imu_columns[component]),
                                imu_values[component]),
                  "IMU telemetry mismatch")) return false;
    }
    const char* const foot_columns[8] = {
        "foot_force_fr", "foot_force_fl", "foot_force_rr", "foot_force_rl",
        "foot_force_est_fr", "foot_force_est_fl", "foot_force_est_rr", "foot_force_est_rl",
    };
    for (std::size_t foot = 0; foot < 4; ++foot) {
      if (!expect(csv_number_is(fields, column_index(header, foot_columns[foot]),
                                sample.measured_state.foot_force[foot]) &&
                      csv_number_is(fields, column_index(header, foot_columns[foot + 4]),
                                    sample.measured_state.foot_force_est[foot]),
                  "foot telemetry mismatch")) return false;
    }
    const bool has_command = sample.command_sent;
    if (!expect(has_command
                    ? fields[column_index(header, "send_monotonic_ns")] ==
                          std::to_string(sample.send_monotonic_ns)
                    : fields[column_index(header, "send_monotonic_ns")].empty(),
                "send timestamp command gating mismatch")) {
      return false;
    }
    for (std::size_t joint = 0; joint < 12; ++joint) {
      const std::string prefix = std::string(kUnitreeJointNames[joint]) + "_";
      const a1_base::A1MotorState& motor = sample.measured_state.motor[joint];
      const a1_base::A1MotorCmd& pre = sample.pre_protect_command.motor[joint];
      const a1_base::A1MotorCmd& sent = sample.sent_command.motor[joint];
      if (!expect(csv_number_is(fields, column_index(header, prefix + "q"), motor.q),
                  "measured q mismatch") ||
          !expect(csv_number_is(fields, column_index(header, prefix + "dq"), motor.dq),
                  "measured dq mismatch") ||
          !expect(csv_number_is(fields, column_index(header, prefix + "tau_est"), motor.tau_est),
                  "measured tau mismatch") ||
          !expect(csv_number_is(fields, column_index(header, prefix + "temperature_c"), motor.temperature),
                  "measured temperature mismatch")) {
        return false;
      }
      const char* const command_fields[7] = {
          "excitation_q", "pre_protect_q", "sent_q", "kp", "kd", "dq_des", "tau_ff",
      };
      if (!has_command) {
        for (std::size_t field = 0; field < 7; ++field) {
          if (!expect(fields[column_index(header, prefix + command_fields[field])].empty(),
                      "Baseline command field must be empty")) return false;
        }
      } else if (!expect(csv_number_is(fields, column_index(header, prefix + "excitation_q"),
                                        sample.excitation_q.values[joint]),
                         "excitation snapshot mismatch") ||
                 !expect(csv_number_is(fields, column_index(header, prefix + "pre_protect_q"), pre.q_des),
                         "pre-protect snapshot mismatch") ||
                 !expect(csv_number_is(fields, column_index(header, prefix + "sent_q"), sent.q_des),
                         "sent snapshot mismatch") ||
                 !expect(csv_number_is(fields, column_index(header, prefix + "kp"), sent.kp),
                         "sent kp mismatch") ||
                 !expect(csv_number_is(fields, column_index(header, prefix + "kd"), sent.kd),
                         "sent kd mismatch") ||
                 !expect(csv_number_is(fields, column_index(header, prefix + "dq_des"), sent.dq_des),
                         "sent dq_des mismatch") ||
                 !expect(csv_number_is(fields, column_index(header, prefix + "tau_ff"), sent.tau_ff),
                         "sent tau_ff mismatch")) {
        return false;
      }
    }
    const char* const flag_columns[14] = {
        "stale_state", "duplicate_tick", "nonfinite_state", "deadline_miss",
        "buffer_overflow", "joint_clamp", "slew_clamp", "power_protect_changed",
        "foot_contact", "imu_motion", "ownership_fault", "monitor_heartbeat_stale",
        "operator_fixture_stop", "fault_active",
    };
    const bool flag_values[14] = {
        sample.flags.stale_state, sample.flags.duplicate_tick,
        sample.flags.nonfinite_state, sample.flags.deadline_miss,
        sample.flags.buffer_overflow, sample.flags.joint_clamp,
        sample.flags.slew_clamp, sample.flags.power_protect_changed,
        sample.flags.foot_contact, sample.flags.imu_motion,
        sample.flags.ownership_fault, sample.flags.monitor_heartbeat_stale,
        sample.flags.operator_fixture_stop, sample.flags.fault_active,
    };
    for (std::size_t flag = 0; flag < 14; ++flag) {
      if (!expect(fields[column_index(header, flag_columns[flag])] ==
                      (flag_values[flag] ? "1" : "0"),
                  "fault flag mismatch")) return false;
    }
    if (!expect(fields[column_index(header, "stop_reason")] ==
                    (sample.stop_reason == a1_base::PaceStopReason::None
                         ? "" : a1_base::pace_stop_reason_name(sample.stop_reason)),
                "stop reason mismatch")) {
      return false;
    }
    ++rows;
  }
  return expect(rows == kCycleCount, "CSV must contain 15000 data rows");
}

bool validate_protection_fault_csv(const std::string& csv,
                                  const a1_base::PaceSampleBuffer& buffer) {
  std::istringstream stream(csv);
  std::string line;
  const std::vector<std::string> header = split_csv_row(frozen_header());
  if (!std::getline(stream, line) || line != frozen_header() ||
      !std::getline(stream, line) || !std::getline(stream, line)) {
    return expect(false, "protection fault CSV shape mismatch");
  }
  const std::vector<std::string> fields = split_csv_row(line);
  if (!expect(fields.size() == header.size(), "protection fault CSV field count") ||
      !expect(fields[1] == "CenterRamp",
              "protection fault preserves original position state")) {
    return false;
  }
  const a1_base::PaceRawSample& sample = buffer[1];
  for (std::size_t joint = 0; joint < 12; ++joint) {
    const std::string prefix = std::string(kUnitreeJointNames[joint]) + "_";
    const a1_base::A1MotorCmd& pre = sample.pre_protect_command.motor[joint];
    const a1_base::A1MotorCmd& sent = buffer[1].sent_command.motor[joint];
    if (!expect(csv_number_is(fields, column_index(header, prefix + "excitation_q"),
                              sample.excitation_q.values[joint]) &&
                    csv_number_is(fields, column_index(header, prefix + "pre_protect_q"),
                                  pre.q_des) &&
                    csv_number_is(fields, column_index(header, prefix + "sent_q"),
                                  sent.q_des) &&
                    csv_number_is(fields, column_index(header, prefix + "kd"),
                                  sent.kd),
                "final Damping row must retain all command snapshots")) {
      return false;
    }
  }
  if (!expect(fields[column_index(header, "stale_state")] ==
                    (sample.flags.stale_state ? "1" : "0") &&
                    fields[column_index(header, "duplicate_tick")] ==
                    (sample.flags.duplicate_tick ? "1" : "0") &&
                    fields[column_index(header, "nonfinite_state")] ==
                    (sample.flags.nonfinite_state ? "1" : "0") &&
                    fields[column_index(header, "deadline_miss")] ==
                    (sample.flags.deadline_miss ? "1" : "0") &&
                    fields[column_index(header, "buffer_overflow")] ==
                    (sample.flags.buffer_overflow ? "1" : "0") &&
                    fields[column_index(header, "joint_clamp")] ==
                    (sample.flags.joint_clamp ? "1" : "0") &&
                    fields[column_index(header, "slew_clamp")] ==
                    (sample.flags.slew_clamp ? "1" : "0") &&
                    fields[column_index(header, "power_protect_changed")] ==
                    (sample.flags.power_protect_changed ? "1" : "0") &&
                    fields[column_index(header, "foot_contact")] ==
                    (sample.flags.foot_contact ? "1" : "0") &&
                    fields[column_index(header, "imu_motion")] ==
                    (sample.flags.imu_motion ? "1" : "0") &&
                    fields[column_index(header, "ownership_fault")] ==
                    (sample.flags.ownership_fault ? "1" : "0") &&
                    fields[column_index(header, "monitor_heartbeat_stale")] ==
                    (sample.flags.monitor_heartbeat_stale ? "1" : "0") &&
                    fields[column_index(header, "operator_fixture_stop")] ==
                    (sample.flags.operator_fixture_stop ? "1" : "0") &&
                    fields[column_index(header, "fault_active")] ==
                    (sample.flags.fault_active ? "1" : "0") &&
                    fields[column_index(header, "stop_reason")] ==
                    a1_base::pace_stop_reason_name(sample.stop_reason) &&
                    !fields[column_index(header, "stop_reason")].empty(),
                "fault flags or stop reason mismatch")) {
    return false;
  }
  return expect(!std::getline(stream, line),
                "protection fault CSV must contain exactly two rows");
}

bool validate_snapshot_fault_csv(const std::string& csv,
                                 const a1_base::PaceSampleBuffer& buffer) {
  std::istringstream stream(csv);
  std::string line;
  const std::vector<std::string> header = split_csv_row(frozen_header());
  if (!std::getline(stream, line) || !std::getline(stream, line) ||
      !std::getline(stream, line)) {
    return expect(false, "snapshot fault CSV shape mismatch");
  }
  const std::vector<std::string> fields = split_csv_row(line);
  const a1_base::PaceRawSample& sample = buffer[1];
  const std::string prefix = std::string(kUnitreeJointNames[0]) + "_";
  return expect(fields.size() == header.size() &&
                    csv_number_is(fields, column_index(header, prefix + "excitation_q"),
                                  sample.excitation_q.values[0]) &&
                    csv_number_is(fields, column_index(header, prefix + "pre_protect_q"),
                                  sample.pre_protect_command.motor[0].q_des) &&
                    csv_number_is(fields, column_index(header, prefix + "sent_q"),
                                  sample.sent_command.motor[0].q_des),
                "snapshot fault must retain excitation, pre-protect, and sent values");
}

void set_flag_pattern(a1_base::PaceFaultFlags& flags, bool inverse) {
  flags.stale_state = !inverse;
  flags.duplicate_tick = inverse;
  flags.nonfinite_state = !inverse;
  flags.deadline_miss = inverse;
  flags.buffer_overflow = !inverse;
  flags.joint_clamp = inverse;
  flags.slew_clamp = !inverse;
  flags.power_protect_changed = inverse;
  flags.foot_contact = !inverse;
  flags.imu_motion = inverse;
  flags.ownership_fault = !inverse;
  flags.monitor_heartbeat_stale = inverse;
  flags.operator_fixture_stop = !inverse;
  flags.fault_active = inverse;
}

bool validate_flag_sentinel_csv(const std::string& csv) {
  std::istringstream stream(csv);
  std::string line;
  const std::vector<std::string> header = split_csv_row(frozen_header());
  const char* const flag_columns[14] = {
      "stale_state", "duplicate_tick", "nonfinite_state", "deadline_miss",
      "buffer_overflow", "joint_clamp", "slew_clamp", "power_protect_changed",
      "foot_contact", "imu_motion", "ownership_fault", "monitor_heartbeat_stale",
      "operator_fixture_stop", "fault_active",
  };
  if (!std::getline(stream, line) || line != frozen_header()) {
    return expect(false, "flag sentinel CSV header mismatch");
  }
  for (std::size_t row = 0; row < 2; ++row) {
    if (!std::getline(stream, line)) {
      return expect(false, "flag sentinel CSV row missing");
    }
    const std::vector<std::string> fields = split_csv_row(line);
    if (!expect(fields.size() == header.size(), "flag sentinel CSV shape mismatch")) {
      return false;
    }
    for (std::size_t flag = 0; flag < 14; ++flag) {
      const bool expected = (flag % 2 == 0) != (row == 1);
      if (!expect(fields[column_index(header, flag_columns[flag])] ==
                      (expected ? "1" : "0"),
                  "flag sentinel pattern mismatch")) return false;
    }
  }
  return expect(!std::getline(stream, line), "flag sentinel CSV has extra rows");
}

bool json_string_is(json_object* object, const char* key, const char* expected) {
  json_object* value = NULL;
  return json_object_object_get_ex(object, key, &value) &&
         json_object_is_type(value, json_type_string) &&
         std::strcmp(json_object_get_string(value), expected) == 0;
}

bool json_int_is(json_object* object, const char* key, std::int64_t expected) {
  json_object* value = NULL;
  return json_object_object_get_ex(object, key, &value) &&
         json_object_is_type(value, json_type_int) &&
         json_object_get_int64(value) == expected;
}

bool json_array_is(json_object* object,
                   const char* key,
                   const char* const expected[12]) {
  json_object* array = NULL;
  if (!json_object_object_get_ex(object, key, &array) ||
      !json_object_is_type(array, json_type_array) ||
      json_object_array_length(array) != 12) {
    return false;
  }
  for (std::size_t index = 0; index < 12; ++index) {
    json_object* value = json_object_array_get_idx(array, index);
    if (!json_object_is_type(value, json_type_string) ||
        std::strcmp(json_object_get_string(value), expected[index]) != 0) {
      return false;
    }
  }
  return true;
}

bool validate_status(const std::string& text,
                     const char* expected_status,
                     bool expected_trial_valid,
                     const char* expected_stop_reason,
                     const char* expected_collection_mode) {
  if (!expect(text.find('\r') == std::string::npos, "status must be LF-only")) {
    return false;
  }
  json_object* root = json_tokener_parse(text.c_str());
  if (!expect(root != NULL && json_object_is_type(root, json_type_object),
              "status JSON parse failed")) {
    if (root != NULL) json_object_put(root);
    return false;
  }
  json_object* trial = NULL;
  json_object* dt = NULL;
  json_object* mapping = NULL;
  json_object* dropped = NULL;
  bool valid =
      json_string_is(root, "schema_version", "a1_pace_collection_status/v1") &&
      json_string_is(root, "status", expected_status) &&
      json_object_object_get_ex(root, "trial_valid", &trial) &&
      json_object_is_type(trial, json_type_boolean) &&
      static_cast<bool>(json_object_get_boolean(trial)) == expected_trial_valid &&
      json_string_is(root, "stop_reason", expected_stop_reason) &&
      json_string_is(root, "collection_mode", expected_collection_mode) &&
      json_int_is(root, "row_count", 15000) &&
      json_int_is(root, "fit_window_start", 3000) &&
      json_int_is(root, "fit_window_end", 13000) &&
      json_int_is(root, "fit_window_count", 10000) &&
      json_object_object_get_ex(root, "dt_s", &dt) &&
      json_object_is_type(dt, json_type_double) &&
      json_object_get_double(dt) == 0.002 &&
      json_int_is(root, "low_state_tick_step", 2000) &&
      json_string_is(root, "collector_state", "Complete") &&
      json_object_object_get_ex(root, "dropped_sample_count", &dropped) &&
      json_object_is_type(dropped, json_type_int) &&
      json_object_get_int64(dropped) == 0 &&
      json_array_is(root, "unitree_joint_order", kUnitreeJointNames) &&
      json_array_is(root, "pace_joint_order", kPaceJointNames) &&
      json_object_object_get_ex(root, "pace_to_unitree_motor_indices", &mapping) &&
      json_object_is_type(mapping, json_type_array) &&
      json_object_array_length(mapping) == 12;
  for (std::size_t index = 0; valid && index < 12; ++index) {
    json_object* value = json_object_array_get_idx(mapping, index);
    valid = json_object_is_type(value, json_type_int) &&
            json_object_get_int(value) == kPaceToUnitree[index];
  }
  json_object_put(root);
  return expect(valid, "status JSON contract mismatch");
}

bool directory_has_only_published_files(const std::string& directory) {
  DIR* stream = ::opendir(directory.c_str());
  if (stream == NULL) return false;
  std::vector<std::string> names;
  for (dirent* entry = ::readdir(stream); entry != NULL;
       entry = ::readdir(stream)) {
    if (std::strcmp(entry->d_name, ".") != 0 &&
        std::strcmp(entry->d_name, "..") != 0) {
      names.push_back(entry->d_name);
    }
  }
  ::closedir(stream);
  return names.size() == 2 &&
         ((names[0] == "collection.csv" &&
           names[1] == "collection.status.json") ||
          (names[1] == "collection.csv" &&
           names[0] == "collection.status.json"));
}

int run_test() {
  TemporaryTree temporary;
  if (!expect(temporary.valid(), "cannot create temporary parent")) return 1;
  const std::string output_directory = temporary.output("collection");
  if (!expect(!path_exists(output_directory),
              "output directory must initially be absent")) return 1;

  const a1_base::ChirpConfig chirp_config = make_chirp_config();
  const std::vector<a1_base::TimedJointTarget> chirp =
      a1_base::make_linear_chirp(chirp_config);
  const a1_base::PaceCollectorConfig collector_config =
      make_collector_config(chirp_config);
  a1_base::PaceSampleBuffer buffer(kCycleCount + 1000);
  a1_base::PaceCollector collector(collector_config, chirp, buffer);
  a1_base::JointVector measured = chirp_config.center_rad;
  for (std::size_t joint = 0; joint < 12; ++joint) {
    measured.values[joint] -= 0.0001 * static_cast<double>(joint + 1);
  }
  if (!expect(run_nominal_collection(collector, measured),
              "nominal collector run failed") ||
      !expect(buffer.size() == kCycleCount, "collector row count mismatch") ||
      !expect(!path_exists(output_directory),
              "writer performed I/O before the loop ended")) {
    return 1;
  }

  const std::string existing_directory = temporary.output("existing");
  if (!expect(::mkdir(existing_directory.c_str(), 0755) == 0,
              "cannot create existing output fixture")) return 1;
  a1_base::CollectionWriteRequest request;
  request.output_directory = existing_directory;
  request.dt_s = 0.002;
  request.low_state_tick_step = kTickStep;
  request.trial_valid = collector.trial_valid();
  request.stop_reason = collector.stop_reason();
  request.collection_mode = "simulation";
  const a1_base::CollectionWriteResult refused =
      a1_base::write_pace_collection(request, buffer, collector);
  if (!expect(!refused.success && !refused.error.empty(),
              "existing output directory must be refused") ||
      !expect(!path_exists(join_path(existing_directory, "collection.csv")),
              "refused write published CSV")) {
    return 1;
  }

  request.collection_mode = "execute";
  const a1_base::CollectionWriteResult reserved_output =
      a1_base::write_pace_collection(request, buffer, collector);
  if (!expect(reserved_output.success, reserved_output.error) ||
      !expect(path_exists(join_path(existing_directory, "collection.csv")) &&
              path_exists(join_path(existing_directory, "collection.status.json")),
              "pre-reserved physical output did not publish raw artifacts")) {
    return 1;
  }

  const std::string publish_race_directory = temporary.output("publish_race");
  if (!expect(::mkdir(publish_race_directory.c_str(), 0755) == 0,
              "cannot create publish race output fixture")) {
    return 1;
  }
  request.output_directory = publish_race_directory;
  g_publish_race_injected = false;
  g_inject_publish_race = true;
  const a1_base::CollectionWriteResult publish_race =
      a1_base::write_pace_collection(request, buffer, collector);
  g_inject_publish_race = false;
  const std::string competitor_csv =
      join_path(publish_race_directory, "collection.csv");
  if (!expect(g_publish_race_injected,
              "publish race injector did not run") ||
      !expect(!publish_race.success,
              "competing CSV publication must fail") ||
      !expect(path_exists(publish_race_directory),
              "reserved output directory must survive publication failure") ||
      !expect(read_file(competitor_csv) == kCompetitorCsv,
              "competing CSV must not be overwritten or deleted") ||
      !expect(path_exists(join_path(publish_race_directory,
                                    ".collection.csv.tmp")) &&
                  validate_csv(read_file(join_path(publish_race_directory,
                                                   ".collection.csv.tmp")),
                               buffer),
              "physical raw CSV temporary file must survive publication failure")) {
    return 1;
  }

  const std::string status_publish_race_directory =
      temporary.output("status_publish_race");
  if (!expect(::mkdir(status_publish_race_directory.c_str(), 0755) == 0,
              "cannot create status publish race output fixture")) {
    return 1;
  }
  request.output_directory = status_publish_race_directory;
  g_status_publish_race_injected = false;
  g_inject_status_publish_race = true;
  const a1_base::CollectionWriteResult status_publish_race =
      a1_base::write_pace_collection(request, buffer, collector);
  g_inject_status_publish_race = false;
  const std::string recovered_csv =
      join_path(status_publish_race_directory, "collection.csv");
  const std::string competitor_status =
      join_path(status_publish_race_directory, "collection.status.json");
  if (!expect(g_status_publish_race_injected,
              "status publish race injector did not run") ||
      !expect(!status_publish_race.success,
              "competing status publication must fail") ||
      !expect(path_exists(status_publish_race_directory),
              "reserved output directory must survive status publication failure") ||
      !expect(read_file(competitor_status) == kCompetitorStatus,
              "competing status must not be overwritten or deleted") ||
      !expect(path_exists(recovered_csv) &&
              validate_csv(read_file(recovered_csv), buffer),
              "physical raw CSV must survive status publication failure")) {
    return 1;
  }

  const std::string invalid_dt_directory = temporary.output("invalid_dt");
  request.output_directory = invalid_dt_directory;
  request.dt_s = 0.004;
  const a1_base::CollectionWriteResult invalid_dt =
      a1_base::write_pace_collection(request, buffer, collector);
  if (!expect(!invalid_dt.success && !invalid_dt.error.empty(),
              "non-frozen dt_s must be refused") ||
      !expect(!path_exists(invalid_dt_directory),
              "invalid dt_s must be rejected before creating output")) {
    return 1;
  }

  const std::string invalid_mode_directory = temporary.output("invalid_mode");
  request.output_directory = invalid_mode_directory;
  request.dt_s = 0.002;
  request.collection_mode = "invalid";
  const a1_base::CollectionWriteResult invalid_mode =
      a1_base::write_pace_collection(request, buffer, collector);
  if (!expect(!invalid_mode.success && !invalid_mode.error.empty(),
              "unknown collection mode must be refused") ||
      !expect(!path_exists(invalid_mode_directory),
              "invalid collection mode must be rejected before output")) {
    return 1;
  }

  request.output_directory = output_directory;
  request.dt_s = 0.002;
  request.collection_mode = "simulation";
  const a1_base::CollectionWriteResult result =
      a1_base::write_pace_collection(request, buffer, collector);
  const std::string csv_path = join_path(output_directory, "collection.csv");
  const std::string status_path =
      join_path(output_directory, "collection.status.json");
  if (!expect(result.success, result.error) ||
      !expect(result.csv_path == csv_path && result.status_path == status_path,
              "result paths mismatch") ||
      !expect(directory_has_only_published_files(output_directory),
              "temporary files remained after publication") ||
      !validate_csv(read_file(csv_path), buffer) ||
      !validate_status(read_file(status_path), "PASS", true, "", "simulation")) {
    return 1;
  }

  a1_base::PaceSampleBuffer flag_buffer(2);
  for (std::size_t row = 0; row < 2; ++row) {
    a1_base::PaceRawSample& sample = flag_buffer.samples_[row];
    sample.sample_index = row;
    sample.collector_state = a1_base::PaceCollectorState::Baseline;
    sample.in_fit_window = false;
    sample.recv_monotonic_ns = kOriginNs + row * kDtNs;
    sample.measured_state = make_low_state(measured, row);
    set_flag_pattern(sample.flags, row == 1);
  }
  flag_buffer.size_ = 2;
  a1_base::CollectionWriteRequest flag_request = request;
  flag_request.output_directory = temporary.output("flag_sentinels");
  const a1_base::CollectionWriteResult flag_result =
      a1_base::write_pace_collection(flag_request, flag_buffer, collector);
  if (!expect(flag_result.success, flag_result.error) ||
      !validate_flag_sentinel_csv(read_file(flag_result.csv_path))) {
    return 1;
  }

  request.output_directory = temporary.output("failed");
  request.trial_valid = false;
  request.stop_reason = a1_base::PaceStopReason::Sigint;
  const a1_base::CollectionWriteResult failed_run =
      a1_base::write_pace_collection(request, buffer, collector);
  if (!expect(failed_run.success, failed_run.error) ||
      !validate_status(read_file(failed_run.status_path),
                       "FAIL", false, "sigint", "simulation")) {
    return 1;
  }

  a1_base::PaceCollectorConfig fault_config =
      make_collector_config(chirp_config);
  fault_config.schedule.baseline_cycles = 1;
  fault_config.schedule.center_ramp_cycles = 10;
  a1_base::PaceSampleBuffer fault_buffer(
      fault_config.schedule.total_valid_cycles() +
      fault_config.schedule.fault_damping_min_cycles);
  a1_base::PaceCollector fault_collector(
      fault_config, chirp, fault_buffer);
  if (!expect(run_protection_fault_collection(
                  fault_collector, chirp_config.center_rad),
              "protection fault collector run failed") ||
      !expect(fault_buffer.size() == 2,
              "protection fault must capture two rows") ||
      !expect(fault_buffer[1].collector_state ==
                  a1_base::PaceCollectorState::CenterRamp,
              "fault row must retain its original position state")) {
    return 1;
  }
  a1_base::CollectionWriteRequest fault_request;
  fault_request.output_directory = temporary.output("protection_fault");
  fault_request.collection_mode = "simulation";
  fault_request.dt_s = 0.002;
  fault_request.low_state_tick_step = kTickStep;
  fault_request.trial_valid = fault_collector.trial_valid();
  fault_request.stop_reason = fault_collector.stop_reason();
  const a1_base::CollectionWriteResult fault_result =
      a1_base::write_pace_collection(
          fault_request, fault_buffer, fault_collector);
  if (!expect(fault_result.success, fault_result.error) ||
      !validate_protection_fault_csv(read_file(fault_result.csv_path), fault_buffer)) {
    return 1;
  }

  a1_base::PaceSampleBuffer snapshot_buffer(
      fault_config.schedule.total_valid_cycles() +
      fault_config.schedule.fault_damping_min_cycles);
  a1_base::PaceCollector snapshot_collector(fault_config, chirp, snapshot_buffer);
  if (!expect(run_snapshot_fault_collection(snapshot_collector, chirp_config.center_rad),
              "snapshot fault collector run failed")) {
    return 1;
  }
  a1_base::CollectionWriteRequest snapshot_request = fault_request;
  snapshot_request.output_directory = temporary.output("snapshot_fault");
  snapshot_request.trial_valid = snapshot_collector.trial_valid();
  snapshot_request.stop_reason = snapshot_collector.stop_reason();
  const a1_base::CollectionWriteResult snapshot_result =
      a1_base::write_pace_collection(snapshot_request, snapshot_buffer,
                                     snapshot_collector);
  if (!expect(snapshot_result.success, snapshot_result.error) ||
      !validate_snapshot_fault_csv(read_file(snapshot_result.csv_path),
                                   snapshot_buffer)) {
    return 1;
  }

  std::cout << "PASS a1_pace_collection_io" << std::endl;
  return 0;
}

}  // namespace

int main() { return run_test(); }
