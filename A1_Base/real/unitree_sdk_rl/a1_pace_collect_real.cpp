#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include "a1_pace_collect_support.hpp"
#include "a1_pace_collection_io.hpp"
#include "a1_unitree_lowlevel_common.hpp"

#include "a1_base/constants.hpp"
#include "a1_base/excitation.hpp"

#include <json-c/json.h>

#include "unitree_legged_sdk/quadruped.h"
#include "unitree_legged_sdk/safety.h"
#include "unitree_legged_sdk/udp.h"

#include <array>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <csignal>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <sched.h>
#include <sys/stat.h>
#include <time.h>
#include <vector>

namespace {

constexpr std::uint64_t kDtNs = 2000000ULL;
constexpr std::uint64_t kReceivePhaseOffsetNs = 1000000ULL;
constexpr std::uint64_t kReceivePollBudgetNs = 200000ULL;
constexpr std::size_t kBaselineCycles = 1000;
constexpr std::size_t kCenterRampCycles = 1000;
constexpr std::size_t kRampInCycles = 1000;
constexpr std::size_t kChirpCycles = 10000;
constexpr std::size_t kRampOutCycles = 1000;
constexpr std::size_t kDampingCycles = 1000;
constexpr std::size_t kTotalCycles = 15000;
constexpr std::uint32_t kLowStateTickStep = 2000U;
constexpr std::uint64_t kVirtualOriginNs = 1000000000ULL;
constexpr double kDtS = 0.002;
constexpr double kKp = 25.0;
constexpr double kKd = 0.5;
constexpr double kNormalDampingKd = 4.0;
constexpr double kBaselineKeepaliveKd = 0.0;
constexpr double kSimulationResponseAlpha = 0.2;
constexpr const char* kExecuteConfirmation = "A1_PACE_COLLECT";

volatile std::sig_atomic_t g_sigint_requested = 0;
bool g_json_build_failed = false;

json_object* checked_json_object(json_object* value) {
  if (value == NULL) g_json_build_failed = true;
  return value;
}

int checked_json_array_add(json_object* array, json_object* value) {
  if (array == NULL || value == NULL) {
    g_json_build_failed = true;
    if (value != NULL) json_object_put(value);
    return -1;
  }
  const int result = json_object_array_add(array, value);
  if (result != 0) {
    g_json_build_failed = true;
    json_object_put(value);
  }
  return result;
}

int checked_json_object_add(json_object* object, const char* key,
                            json_object* value) {
  if (object == NULL || key == NULL || value == NULL) {
    g_json_build_failed = true;
    if (value != NULL) json_object_put(value);
    return -1;
  }
  const int result = json_object_object_add(object, key, value);
  if (result != 0) {
    g_json_build_failed = true;
    json_object_put(value);
  }
  return result;
}

#define json_object_new_object() checked_json_object(json_object_new_object())
#define json_object_new_array() checked_json_object(json_object_new_array())
#define json_object_new_double(value) checked_json_object(json_object_new_double(value))
#define json_object_new_int(value) checked_json_object(json_object_new_int(value))
#define json_object_new_int64(value) checked_json_object(json_object_new_int64(value))
#define json_object_new_boolean(value) checked_json_object(json_object_new_boolean(value))
#define json_object_new_string(value) checked_json_object(json_object_new_string(value))
#define json_object_array_add(array, value) checked_json_array_add(array, value)
#define json_object_object_add(object, key, value) checked_json_object_add(object, key, value)

void handle_signal(int) { g_sigint_requested = 1; }

struct Options {
  bool help;
  bool simulate;
  bool execute;
  bool describe_trial;
  bool confirm_seen;
  bool output_seen;
  bool reserved_output_directory;
  bool monitor_fd_seen;
  int monitor_fd;
  std::string confirmation;
  std::string output_directory;

  Options()
      : help(false), simulate(false), execute(false), describe_trial(false), confirm_seen(false),
        output_seen(false), reserved_output_directory(false),
        monitor_fd_seen(false), monitor_fd(-1) {}
};

void print_usage(std::ostream& stream) {
  stream << "Usage:\n"
         << "  a1_pace_collect_real --help\n"
         << "  a1_pace_collect_real --describe-trial\n"
         << "  a1_pace_collect_real --simulate --output-dir ABSOLUTE_PATH\n"
         << "  a1_pace_collect_real --execute --confirm A1_PACE_COLLECT "
            "--output-dir ABSOLUTE_PATH --monitor-fd FD --reserved-output-dir\n";
}

int cli_error(const std::string& message) {
  std::cerr << "a1_pace_collect_real: " << message << std::endl;
  return 2;
}

bool path_exists(const std::string& path, int& error_number) {
  struct stat information;
  if (::lstat(path.c_str(), &information) == 0) {
    error_number = 0;
    return true;
  }
  error_number = errno;
  return false;
}

std::uint64_t monotonic_now_ns() {
  struct timespec now;
  if (::clock_gettime(CLOCK_MONOTONIC, &now) != 0) {
    throw std::runtime_error("clock_gettime(CLOCK_MONOTONIC) failed");
  }
  return static_cast<std::uint64_t>(now.tv_sec) * 1000000000ULL +
         static_cast<std::uint64_t>(now.tv_nsec);
}

struct timespec monotonic_timespec(std::uint64_t nanoseconds) {
  struct timespec value;
  value.tv_sec = static_cast<time_t>(nanoseconds / 1000000000ULL);
  value.tv_nsec = static_cast<long>(nanoseconds % 1000000000ULL);
  return value;
}

a1_base::ChirpConfig make_chirp_config() {
  a1_base::ChirpConfig config;
  config.dt_s = kDtS;
  config.duration_s = 20.0;
  config.f0_hz = 0.1;
  config.f1_hz = 10.0;
  // Unitree order: FR, FL, RR, RL. Hip signs mirror across the sagittal
  // plane; thigh and calf axes remain in phase across all four legs.
  const double direction[12] = {
      -1.0, 1.0, 1.0,
       1.0, 1.0, 1.0,
      -1.0, 1.0, 1.0,
       1.0, 1.0, 1.0,
  };
  for (std::size_t leg = 0; leg < 4; ++leg) {
    const std::size_t base = 3 * leg;
    config.center_rad.values[base] = 0.0;
    config.center_rad.values[base + 1] = 0.8;
    config.center_rad.values[base + 2] = -1.5;
    // Keep the common A1 excitation inside the existing 10 Hz velocity and
    // acceleration preflight envelope while increasing the motion range.
    config.amplitude_rad.values[base] = 0.06;
    config.amplitude_rad.values[base + 1] = 0.06;
    config.amplitude_rad.values[base + 2] = 0.06;
  }
  for (std::size_t joint = 0; joint < 12; ++joint) {
    config.direction.values[joint] = direction[joint];
    config.phase_rad.values[joint] = 0.0;
  }
  return config;
}

void make_chirp_limits(a1_base::JointVector& lower_position,
                       a1_base::JointVector& upper_position,
                       a1_base::JointVector& max_abs_velocity,
                       a1_base::JointVector& max_abs_acceleration) {
  for (std::size_t joint = 0; joint < 12; ++joint) {
    switch (joint % 3) {
      case 0:
        lower_position.values[joint] = a1_base::constants::kHipMin;
        upper_position.values[joint] = a1_base::constants::kHipMax;
        break;
      case 1:
        lower_position.values[joint] = a1_base::constants::kThighMin;
        upper_position.values[joint] = a1_base::constants::kThighMax;
        break;
      case 2:
        lower_position.values[joint] = a1_base::constants::kCalfMin;
        upper_position.values[joint] = a1_base::constants::kCalfMax;
        break;
    }
    max_abs_velocity.values[joint] = 20.0;
    max_abs_acceleration.values[joint] = 250.0;
  }
}

a1_base::PaceCollectorConfig make_collector_config(
    const a1_base::ChirpConfig& chirp) {
  a1_base::PaceCollectorConfig config;
  config.center_rad = chirp.center_rad;
  config.dt_ns = kDtNs;
  config.low_state_tick_step = kLowStateTickStep;
  config.kp = kKp;
  config.kd = kKd;
  config.schedule.baseline_cycles = kBaselineCycles;
  config.schedule.center_ramp_cycles = kCenterRampCycles;
  config.schedule.chirp_ramp_in_cycles = kRampInCycles;
  config.schedule.chirp_cycles = kChirpCycles;
  config.schedule.chirp_ramp_out_cycles = kRampOutCycles;
  config.schedule.normal_damping_cycles = kDampingCycles;
  config.schedule.fault_damping_min_cycles = kDampingCycles;
  return config;
}

json_object* make_joint_array(const a1_base::JointVector& values) {
  json_object* array = json_object_new_array();
  for (std::size_t joint = 0; joint < 12; ++joint) {
    json_object_array_add(array, json_object_new_double(values.values[joint]));
  }
  return array;
}

int run_describe_trial() {
  g_json_build_failed = false;
  const a1_base::ChirpConfig chirp = make_chirp_config();
  const a1_base::PaceCollectorConfig collector = make_collector_config(chirp);
  a1_base::JointVector lower;
  a1_base::JointVector upper;
  a1_base::JointVector velocity;
  a1_base::JointVector acceleration;
  make_chirp_limits(lower, upper, velocity, acceleration);
  json_object* root = json_object_new_object();
  json_object* chirp_json = json_object_new_object();
  json_object* schedule = json_object_new_object();
  json_object* fit_window = json_object_new_object();
  json_object* limits = json_object_new_object();
  json_object* position = json_object_new_object();
  json_object* damping = json_object_new_object();
  json_object* timing = json_object_new_object();
  json_object* feedback = json_object_new_object();
  json_object* runtime_safety = json_object_new_object();
  json_object* names = json_object_new_array();
  json_object* pace_names = json_object_new_array();
  json_object* mapping = json_object_new_array();
  if (root == NULL || chirp_json == NULL || schedule == NULL || fit_window == NULL ||
      limits == NULL || position == NULL || damping == NULL || timing == NULL ||
      feedback == NULL || runtime_safety == NULL || names == NULL ||
      pace_names == NULL || mapping == NULL) {
    if (root != NULL) json_object_put(root);
    if (chirp_json != NULL) json_object_put(chirp_json);
    if (schedule != NULL) json_object_put(schedule);
    if (fit_window != NULL) json_object_put(fit_window);
    if (limits != NULL) json_object_put(limits);
    if (position != NULL) json_object_put(position);
    if (damping != NULL) json_object_put(damping);
    if (timing != NULL) json_object_put(timing);
    if (feedback != NULL) json_object_put(feedback);
    if (runtime_safety != NULL) json_object_put(runtime_safety);
    if (names != NULL) json_object_put(names);
    if (pace_names != NULL) json_object_put(pace_names);
    if (mapping != NULL) json_object_put(mapping);
    return cli_error("cannot allocate trial descriptor JSON");
  }
  const std::array<const char*, 12>& joint_names =
      a1_base::unitree::unitree_joint_names();
  const std::array<const char*, 12>& pace_names_source =
      a1_base::unitree::pace_joint_names();
  const std::array<int, 12>& pace_to_unitree =
      a1_base::unitree::pace_to_unitree_motor_indices();
  for (std::size_t joint = 0; joint < 12; ++joint) {
    json_object_array_add(names, json_object_new_string(joint_names[joint]));
    json_object_array_add(
        pace_names, json_object_new_string(
                        (std::string(pace_names_source[joint]) + "_joint").c_str()));
    json_object_array_add(mapping, json_object_new_int(pace_to_unitree[joint]));
  }
  json_object_object_add(root, "schema_version",
                         json_object_new_string("a1_pace_trial_descriptor/v1"));
  json_object_object_add(root, "dt_s", json_object_new_double(chirp.dt_s));
  json_object_object_add(root, "sample_count", json_object_new_int(kTotalCycles));
  json_object_object_add(chirp_json, "dt_s", json_object_new_double(chirp.dt_s));
  json_object_object_add(chirp_json, "duration_s", json_object_new_double(chirp.duration_s));
  json_object_object_add(chirp_json, "f0_hz", json_object_new_double(chirp.f0_hz));
  json_object_object_add(chirp_json, "f1_hz", json_object_new_double(chirp.f1_hz));
  json_object_object_add(chirp_json, "center_rad", make_joint_array(chirp.center_rad));
  json_object_object_add(chirp_json, "amplitude_rad", make_joint_array(chirp.amplitude_rad));
  json_object_object_add(chirp_json, "direction", make_joint_array(chirp.direction));
  json_object_object_add(chirp_json, "phase_rad", make_joint_array(chirp.phase_rad));
  json_object_object_add(schedule, "Baseline", json_object_new_int(kBaselineCycles));
  json_object_object_add(schedule, "CenterRamp", json_object_new_int(kCenterRampCycles));
  json_object_object_add(schedule, "ChirpRampIn", json_object_new_int(kRampInCycles));
  json_object_object_add(schedule, "Chirp", json_object_new_int(kChirpCycles));
  json_object_object_add(schedule, "ChirpRampOut", json_object_new_int(kRampOutCycles));
  json_object_object_add(schedule, "NormalDamping", json_object_new_int(kDampingCycles));
  json_object_object_add(fit_window, "start", json_object_new_int(kBaselineCycles + kCenterRampCycles + kRampInCycles));
  json_object_object_add(fit_window, "end", json_object_new_int(kBaselineCycles + kCenterRampCycles + kRampInCycles + kChirpCycles));
  json_object_object_add(fit_window, "count", json_object_new_int(kChirpCycles));
  json_object_object_add(limits, "q_lower", make_joint_array(lower));
  json_object_object_add(limits, "q_upper", make_joint_array(upper));
  json_object_object_add(limits, "max_abs_velocity", make_joint_array(velocity));
  json_object_object_add(limits, "max_abs_acceleration", make_joint_array(acceleration));
  json_object_object_add(position, "kp", json_object_new_double(collector.kp));
  json_object_object_add(position, "kd", json_object_new_double(collector.kd));
  json_object_object_add(damping, "q_des",
                         json_object_new_double(a1_base::pace_constants::kPosStopF));
  json_object_object_add(damping, "dq_des",
                         json_object_new_double(a1_base::pace_constants::kVelStopF));
  json_object_object_add(damping, "kp", json_object_new_double(0.0));
  json_object_object_add(damping, "kd", json_object_new_double(kNormalDampingKd));
  json_object_object_add(damping, "tau_ff", json_object_new_double(0.0));
  json_object_object_add(timing, "dt_ns", json_object_new_int64(kDtNs));
  json_object_object_add(timing, "low_state_tick_step", json_object_new_int(kLowStateTickStep));
  json_object_object_add(timing, "receive_phase_offset_ns", json_object_new_int64(kReceivePhaseOffsetNs));
  json_object_object_add(timing, "receive_poll_budget_ns", json_object_new_int64(kReceivePollBudgetNs));
  json_object_object_add(timing, "scheduled_wake_lateness_max_ns",
                         json_object_new_int64(collector.scheduled_wake_lateness_max_ns));
  json_object_object_add(timing, "low_state_receive_age_max_ns",
                         json_object_new_int64(collector.low_state_receive_age_max_ns));
  json_object_object_add(timing, "send_interval_min_ns",
                         json_object_new_int64(collector.send_interval_min_ns));
  json_object_object_add(timing, "send_interval_max_ns",
                         json_object_new_int64(collector.send_interval_max_ns));
  json_object_object_add(feedback, "pace_command_requested", json_object_new_boolean(false));
  json_object_object_add(feedback, "feedback_keepalive_required",
                         json_object_new_boolean(a1_base::pace_collect::feedback_keepalive_required(
                             a1_base::PaceCollectorState::Baseline, false)));
  json_object_object_add(feedback, "keepalive_damping_kd",
                         json_object_new_double(kBaselineKeepaliveKd));
  json_object_object_add(runtime_safety, "ownership_monitoring",
                         json_object_new_boolean(true));
  json_object_object_add(runtime_safety, "monitor_heartbeat",
                         json_object_new_boolean(true));
  json_object_object_add(runtime_safety, "imu_motion_detection",
                         json_object_new_boolean(true));
  json_object_object_add(
      runtime_safety, "ownership_heartbeat_expiry_ns",
      json_object_new_int64(
          a1_base::pace_collect::kOwnershipHeartbeatExpiryNs));
  json_object_object_add(root, "chirp", chirp_json);
  json_object_object_add(root, "schedule_cycles", schedule);
  json_object_object_add(root, "fit_window", fit_window);
  json_object_object_add(root, "limits", limits);
  json_object_object_add(root, "control", position);
  json_object_object_add(root, "damping", damping);
  json_object_object_add(root, "timing", timing);
  json_object_object_add(root, "baseline_feedback", feedback);
  json_object_object_add(root, "runtime_safety", runtime_safety);
  json_object_object_add(root, "unitree_joint_order", names);
  json_object_object_add(root, "pace_joint_order", pace_names);
  json_object_object_add(root, "pace_to_unitree_motor_indices", mapping);
  const char* serialized = json_object_to_json_string_ext(root, JSON_C_TO_STRING_PLAIN);
  if (g_json_build_failed || serialized == NULL) {
    json_object_put(root);
    return cli_error("cannot serialize trial descriptor JSON");
  }
  std::cout << serialized << '\n';
  json_object_put(root);
  return 0;
}

double simulated_wire_float(double value) {
  return static_cast<double>(static_cast<float>(value));
}

a1_base::A1LowState make_low_state(
    const a1_base::JointVector& measured_position,
    const a1_base::JointVector& measured_velocity,
    std::size_t cycle) {
  a1_base::A1LowState state;
  state.tick = static_cast<std::uint64_t>(cycle + 1) *
               kLowStateTickStep;
  state.timestamp_sec = static_cast<double>(cycle + 1) * kDtS;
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
  state.imu.quaternion[0] = 1.0;
  state.imu.quaternion[1] = 0.0;
  state.imu.quaternion[2] = 0.0;
  state.imu.quaternion[3] = 0.0;
  state.imu.gyroscope[0] = 0.0;
  state.imu.gyroscope[1] = 0.0;
  state.imu.gyroscope[2] = 0.0;
  state.imu.accelerometer[0] = 0.0;
  state.imu.accelerometer[1] = 0.0;
  state.imu.accelerometer[2] = 9.81;
  state.imu.rpy[0] = 0.0;
  state.imu.rpy[1] = 0.0;
  state.imu.rpy[2] = 0.0;
  state.imu.valid = true;
  for (std::size_t joint = 0; joint < 12; ++joint) {
    // Unitree motor telemetry crosses a float32 transport boundary.
    state.motor[joint].q = simulated_wire_float(measured_position.values[joint]);
    state.motor[joint].dq = simulated_wire_float(measured_velocity.values[joint]);
    state.motor[joint].tau_est = simulated_wire_float(0.0);
    state.motor[joint].temperature =
        simulated_wire_float(35.0 + 0.1 * static_cast<double>(joint));
    state.motor[joint].mode = 10;
    state.motor[joint].valid = true;
  }
  for (std::size_t foot = 0; foot < 4; ++foot) {
    state.foot_force[foot] = 0.0;
    state.foot_force_valid[foot] = true;
    state.foot_force_est[foot] = 0.0;
    state.foot_force_est_valid[foot] = true;
  }
  return state;
}

a1_base::PaceProtectionResult make_passthrough_protection(
    const a1_base::PaceCyclePlan& plan,
    std::uint64_t now_monotonic_ns) {
  a1_base::PaceProtectionResult result;
  result.transaction_id = plan.transaction_id;
  result.pre_send_monotonic_ns =
      plan.command_requested ? now_monotonic_ns + 1000ULL : 0;
  result.protection_sequence =
      plan.command_mode == a1_base::PaceCommandMode::Position
          ? a1_base::PaceProtectionSequence::PositionLimitThenPowerProtect
          : a1_base::PaceProtectionSequence::Bypassed;
  result.sdk_requested_command = plan.command;
  result.post_position_limit_command = plan.command;
  result.post_power_protect_command = plan.command;
  return result;
}

int simulation_error(const std::string& message) {
  std::cerr << "a1_pace_collect_real: " << message << std::endl;
  return 1;
}

#undef json_object_new_object
#undef json_object_new_array
#undef json_object_new_double
#undef json_object_new_int
#undef json_object_new_int64
#undef json_object_new_boolean
#undef json_object_new_string
#undef json_object_array_add
#undef json_object_object_add

int run_simulation(const std::string& output_directory) {
  const a1_base::ChirpConfig chirp_config = make_chirp_config();
  a1_base::JointVector lower_position;
  a1_base::JointVector upper_position;
  a1_base::JointVector max_abs_velocity;
  a1_base::JointVector max_abs_acceleration;
  make_chirp_limits(lower_position, upper_position,
                    max_abs_velocity, max_abs_acceleration);
  const a1_base::EnvelopeReport envelope = a1_base::validate_chirp(
      chirp_config, lower_position, upper_position,
      max_abs_velocity, max_abs_acceleration);
  if (!envelope.accepted) {
    return simulation_error("chirp envelope rejected: " + envelope.reason);
  }
  const std::vector<a1_base::TimedJointTarget> chirp =
      a1_base::make_linear_chirp(chirp_config);
  if (chirp.size() != kChirpCycles) {
    return simulation_error("chirp sample count changed");
  }

  const a1_base::PaceCollectorConfig collector_config =
      make_collector_config(chirp_config);
  if (collector_config.schedule.total_valid_cycles() != kTotalCycles) {
    return simulation_error("collector schedule is not 15000 cycles");
  }
  a1_base::PaceSampleBuffer buffer(
      kTotalCycles + collector_config.schedule.fault_damping_min_cycles);
  a1_base::PaceCollector collector(collector_config, chirp, buffer);

  a1_base::JointVector measured_position = chirp_config.center_rad;
  a1_base::JointVector measured_velocity;
  for (std::size_t joint = 0; joint < 12; ++joint) {
    measured_position.values[joint] =
        chirp_config.center_rad.values[joint] +
        0.01 * chirp_config.direction.values[joint];
  }
  if (!collector.arm()) {
    return simulation_error("collector arm failed: " +
                            std::string(a1_base::pace_stop_reason_name(
                                collector.stop_reason())));
  }

  for (std::size_t cycle = 0; cycle < kTotalCycles; ++cycle) {
    a1_base::PaceCycleInput input;
    input.scheduled_wake_monotonic_ns =
        kVirtualOriginNs + static_cast<std::uint64_t>(cycle) * kDtNs;
    input.now_monotonic_ns = input.scheduled_wake_monotonic_ns;
    input.recv_monotonic_ns = input.now_monotonic_ns;
    input.state_received = true;
    input.low_state = make_low_state(
        measured_position, measured_velocity, cycle);

    a1_base::PaceCyclePlan cycle_plan;
    const a1_base::PaceOperationOutcome begin_outcome =
        collector.begin_cycle(input, cycle_plan);
    if (begin_outcome.status != a1_base::PaceOperationStatus::Accepted) {
      return simulation_error("begin_cycle rejected virtual sample");
    }

    const a1_base::PaceProtectionResult protection =
        make_passthrough_protection(cycle_plan, input.now_monotonic_ns);
    a1_base::PaceSendPlan send_plan;
    const a1_base::PaceOperationOutcome protection_outcome =
        collector.finalize_protection(protection, send_plan);
    if (protection_outcome.status != a1_base::PaceOperationStatus::Accepted) {
      return simulation_error("finalize_protection rejected virtual command");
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
    const a1_base::PaceOperationOutcome finish_outcome =
        collector.finish_send(send_result);
    if (!finish_outcome.send_recorded() ||
        finish_outcome.safety_send_required()) {
      return simulation_error("finish_send rejected virtual command");
    }

    if (send_plan.command_mode == a1_base::PaceCommandMode::Position) {
      for (std::size_t joint = 0; joint < 12; ++joint) {
        const double increment = kSimulationResponseAlpha *
            (send_plan.command.motor[joint].q_des -
             measured_position.values[joint]);
        measured_position.values[joint] += increment;
        measured_velocity.values[joint] = increment / kDtS;
      }
    } else {
      for (std::size_t joint = 0; joint < 12; ++joint) {
        measured_velocity.values[joint] = 0.0;
      }
    }
  }

  if (!collector.complete() || !collector.trial_valid() ||
      collector.stop_reason() != a1_base::PaceStopReason::None ||
      collector.dropped_sample_count() != 0 ||
      buffer.size() != kTotalCycles ||
      collector.fit_window_start() != 3000 ||
      collector.fit_window_end() != 13000 ||
      collector.fit_window_count() != kChirpCycles) {
    return simulation_error("collector completion contract failed");
  }

  a1_base::CollectionWriteRequest request;
  request.output_directory = output_directory;
  request.collection_mode = "simulation";
  request.dt_s = kDtS;
  request.low_state_tick_step = kLowStateTickStep;
  request.trial_valid = collector.trial_valid();
  request.stop_reason = collector.stop_reason();
  const a1_base::CollectionWriteResult write_result =
      a1_base::write_pace_collection(request, buffer, collector);
  if (!write_result.success) {
    return simulation_error("artifact writer failed: " + write_result.error);
  }

  std::cout << "{\"status\":\"PASS\",\"mode\":\"simulate\","
            << "\"samples\":" << buffer.size()
            << ",\"fit_rows\":" << collector.fit_window_count()
            << "}" << std::endl;
  return 0;
}

int run_execute(const std::string& output_directory, int monitor_fd) {
  std::signal(SIGINT, handle_signal);
  std::signal(SIGTERM, handle_signal);

  const a1_base::ChirpConfig chirp_config = make_chirp_config();
  a1_base::JointVector lower_position;
  a1_base::JointVector upper_position;
  a1_base::JointVector max_abs_velocity;
  a1_base::JointVector max_abs_acceleration;
  make_chirp_limits(lower_position, upper_position,
                    max_abs_velocity, max_abs_acceleration);
  const a1_base::EnvelopeReport envelope = a1_base::validate_chirp(
      chirp_config, lower_position, upper_position,
      max_abs_velocity, max_abs_acceleration);
  if (!envelope.accepted) {
    return simulation_error("chirp envelope rejected: " + envelope.reason);
  }
  const std::vector<a1_base::TimedJointTarget> chirp =
      a1_base::make_linear_chirp(chirp_config);
  if (chirp.size() != kChirpCycles) {
    return simulation_error("chirp sample count changed");
  }

  a1_base::PaceCollectorConfig collector_config =
      make_collector_config(chirp_config);
  a1_base::PaceSampleBuffer buffer(
      kTotalCycles + collector_config.schedule.fault_damping_min_cycles);
  a1_base::pace_collect::BaselineFootDetector foot_detector;
  a1_base::pace_collect::BaselineImuDetector imu_detector;
  bool foot_baseline_finalized = false;
  bool baseline_finalization_attempted = false;

  const std::uint64_t ownership_start_monotonic_ns = monotonic_now_ns();
  a1_base::pace_collect::OwnershipHeartbeatGate ownership_gate(
      monitor_fd, ownership_start_monotonic_ns);
  while (true) {
    if (g_sigint_requested != 0) {
      return simulation_error("SIGINT before ownership heartbeat");
    }
    const a1_base::pace_collect::OwnershipHeartbeatStatus ownership_status =
        ownership_gate.poll(monotonic_now_ns());
    if (ownership_status.ownership_fault ||
        ownership_status.monitor_heartbeat_stale) {
      return simulation_error("ownership monitor failed before feedback startup");
    }
    if (ownership_status.initial_heartbeat_received) break;

    const struct timespec ownership_wait = {0, 1000000L};
    const int ownership_sleep_status = ::clock_nanosleep(
        CLOCK_MONOTONIC, 0, &ownership_wait, NULL);
    if (ownership_sleep_status != 0 && ownership_sleep_status != EINTR) {
      return simulation_error("ownership heartbeat wait failed");
    }
  }

  UNITREE_LEGGED_SDK::UDP udp(UNITREE_LEGGED_SDK::LOWLEVEL);
  UNITREE_LEGGED_SDK::Safety safety(
      UNITREE_LEGGED_SDK::LeggedType::A1);
  UNITREE_LEGGED_SDK::LowCmd sdk_command = {};
  UNITREE_LEGGED_SDK::LowState sdk_state = {};
  udp.InitCmdData(sdk_command);

  auto send_feedback_keepalive = [&]() -> bool {
    a1_base::unitree::write_damping_command(
        sdk_command, static_cast<float>(kBaselineKeepaliveKd));
    const int set_send_status = udp.SetSend(sdk_command);
    const int send_status = set_send_status == 0 ? udp.Send() : -1;
    return a1_base::pace_collect::send_call_completed(
        set_send_status, send_status);
  };

  a1_base::pace_collect::StartupTickLock tick_lock;
  std::uint64_t startup_last_receive_monotonic_ns = 0;
  const std::uint64_t feedback_start_monotonic_ns = monotonic_now_ns();
  const std::uint64_t feedback_startup_timeout_ns =
      a1_base::pace_collect::kFeedbackStartupTimeoutNs;
  std::uint64_t feedback_next_wake_monotonic_ns =
      feedback_start_monotonic_ns;
  while (!tick_lock.ready()) {
    if (g_sigint_requested != 0) {
      return simulation_error("SIGINT during feedback startup");
    }
    const a1_base::pace_collect::OwnershipHeartbeatStatus startup_status =
        ownership_gate.poll(monotonic_now_ns());
    if (!startup_status.initial_heartbeat_received ||
        startup_status.ownership_fault ||
        startup_status.monitor_heartbeat_stale) {
      return simulation_error("ownership monitor failed during feedback startup");
    }
    const int receive_status = udp.Recv();
    if (a1_base::pace_collect::receive_call_completed(receive_status)) {
      const std::uint64_t startup_receive_monotonic_ns = monotonic_now_ns();
      udp.GetRecv(sdk_state);
      std::string startup_reason;
      const bool startup_state_valid =
          a1_base::unitree::validate_low_state(sdk_state, startup_reason);
      if (startup_state_valid) {
        startup_last_receive_monotonic_ns = startup_receive_monotonic_ns;
      }
      tick_lock.observe_receive(
          receive_status, startup_state_valid,
          static_cast<std::uint32_t>(sdk_state.tick));
    } else {
      tick_lock.observe_receive(receive_status, false, 0U);
    }
    if (tick_lock.ready()) break;

    if (a1_base::pace_collect::feedback_startup_timed_out(
            feedback_start_monotonic_ns, monotonic_now_ns())) {
      return simulation_error(
          "feedback startup timed out after " +
          std::to_string(feedback_startup_timeout_ns) +
          " ns without stable LowState ticks");
    }
    const a1_base::pace_collect::OwnershipHeartbeatStatus
        startup_send_status = ownership_gate.poll(monotonic_now_ns());
    if (!startup_send_status.initial_heartbeat_received ||
        startup_send_status.ownership_fault ||
        startup_send_status.monitor_heartbeat_stale) {
      return simulation_error("ownership monitor failed before feedback send");
    }
    if (!send_feedback_keepalive()) {
      return simulation_error("feedback startup zero-gain send failed");
    }
    feedback_next_wake_monotonic_ns += kDtNs;
    const struct timespec feedback_wake =
        monotonic_timespec(feedback_next_wake_monotonic_ns);
    int startup_sleep_status = 0;
    do {
      startup_sleep_status = ::clock_nanosleep(
          CLOCK_MONOTONIC, TIMER_ABSTIME, &feedback_wake, NULL);
    } while (startup_sleep_status == EINTR);
    if (startup_sleep_status != 0) {
      return simulation_error("feedback startup sleep failed");
    }
  }

  using a1_base::pace_collect::kBaselineImuSampleCount;
  std::size_t pre_arm_imu_sample_count = 0;
  std::uint64_t pre_arm_imu_scheduled_wake_monotonic_ns = 0;
  if (!a1_base::pace_collect::next_control_wake_after_consumed_packet(
          startup_last_receive_monotonic_ns, monotonic_now_ns(), kDtNs,
          kReceivePhaseOffsetNs, pre_arm_imu_scheduled_wake_monotonic_ns)) {
    return simulation_error("cannot project the pre-arm IMU receive phase");
  }
  const struct timespec pre_arm_initial_wake =
      monotonic_timespec(pre_arm_imu_scheduled_wake_monotonic_ns);
  int pre_arm_initial_sleep_status = 0;
  do {
    pre_arm_initial_sleep_status = ::clock_nanosleep(
        CLOCK_MONOTONIC, TIMER_ABSTIME, &pre_arm_initial_wake, NULL);
  } while (pre_arm_initial_sleep_status == EINTR);
  if (pre_arm_initial_sleep_status != 0) {
    return simulation_error("pre-arm IMU baseline initial sleep failed");
  }
  while (pre_arm_imu_sample_count < kBaselineImuSampleCount) {
    if (g_sigint_requested != 0) {
      return simulation_error("SIGINT during pre-arm IMU baseline");
    }
    const a1_base::pace_collect::OwnershipHeartbeatStatus
        pre_arm_ownership_status = ownership_gate.poll(monotonic_now_ns());
    if (!pre_arm_ownership_status.initial_heartbeat_received ||
        pre_arm_ownership_status.ownership_fault ||
        pre_arm_ownership_status.monitor_heartbeat_stale) {
      return simulation_error(
          "ownership monitor failed during pre-arm IMU baseline");
    }

    int pre_arm_receive_status = udp.Recv();
    while (!a1_base::pace_collect::receive_call_completed(
        pre_arm_receive_status)) {
      if (!a1_base::pace_collect::receive_poll_budget_remaining(
              pre_arm_imu_scheduled_wake_monotonic_ns, monotonic_now_ns(),
              kReceivePollBudgetNs)) {
        break;
      }
      ::sched_yield();
      if (!a1_base::pace_collect::receive_poll_budget_remaining(
              pre_arm_imu_scheduled_wake_monotonic_ns, monotonic_now_ns(),
              kReceivePollBudgetNs)) {
        break;
      }
      pre_arm_receive_status = udp.Recv();
    }
    if (!a1_base::pace_collect::receive_call_completed(pre_arm_receive_status)) {
      return simulation_error("pre-arm IMU baseline receive failed");
    }
    const std::uint64_t pre_arm_receive_monotonic_ns = monotonic_now_ns();
    udp.GetRecv(sdk_state);
    startup_last_receive_monotonic_ns = pre_arm_receive_monotonic_ns;
    std::string pre_arm_state_reason;
    if (!a1_base::unitree::validate_low_state(sdk_state,
                                                pre_arm_state_reason)) {
      return simulation_error("pre-arm IMU baseline LowState invalid: " +
                              pre_arm_state_reason);
    }
    const double gyro_x = static_cast<double>(sdk_state.imu.gyroscope[0]);
    const double gyro_y = static_cast<double>(sdk_state.imu.gyroscope[1]);
    const double gyro_z = static_cast<double>(sdk_state.imu.gyroscope[2]);
    a1_base::pace_collect::ImuSample pre_arm_imu_sample;
    pre_arm_imu_sample.gyro_norm =
        std::sqrt(gyro_x * gyro_x + gyro_y * gyro_y + gyro_z * gyro_z);
    pre_arm_imu_sample.roll = static_cast<double>(sdk_state.imu.rpy[0]);
    pre_arm_imu_sample.pitch = static_cast<double>(sdk_state.imu.rpy[1]);
    if (!imu_detector.record_baseline(pre_arm_imu_sample)) {
      return simulation_error("pre-arm IMU baseline sample invalid");
    }
    ++pre_arm_imu_sample_count;

    const a1_base::pace_collect::OwnershipHeartbeatStatus
        pre_arm_send_status = ownership_gate.poll(monotonic_now_ns());
    if (!pre_arm_send_status.initial_heartbeat_received ||
        pre_arm_send_status.ownership_fault ||
        pre_arm_send_status.monitor_heartbeat_stale) {
      return simulation_error(
          "ownership monitor failed before pre-arm IMU keepalive");
    }
    if (!send_feedback_keepalive()) {
      return simulation_error("pre-arm IMU baseline zero-gain send failed");
    }
    pre_arm_imu_scheduled_wake_monotonic_ns += kDtNs;
    const struct timespec pre_arm_imu_wake =
        monotonic_timespec(pre_arm_imu_scheduled_wake_monotonic_ns);
    int pre_arm_imu_sleep_status = 0;
    do {
      pre_arm_imu_sleep_status = ::clock_nanosleep(
          CLOCK_MONOTONIC, TIMER_ABSTIME, &pre_arm_imu_wake, NULL);
    } while (pre_arm_imu_sleep_status == EINTR);
    if (pre_arm_imu_sleep_status != 0) {
      return simulation_error("pre-arm IMU baseline sleep failed");
    }
  }
  if (!imu_detector.finalize_baseline()) {
    return simulation_error("pre-arm IMU baseline finalization failed");
  }

  collector_config.low_state_tick_step = tick_lock.tick_step();
  a1_base::PaceCollector collector(collector_config, chirp, buffer);
  if (!collector.arm()) {
    return simulation_error("collector arm failed: " +
                            std::string(a1_base::pace_stop_reason_name(
                                collector.stop_reason())));
  }

  auto dispatch_safety_plan = [&](const a1_base::PaceSendPlan& plan,
                                  a1_base::PaceSendResult& result) -> bool {
    if (!plan.command_requested ||
        plan.command_mode != a1_base::PaceCommandMode::Damping) {
      return false;
    }
    a1_base::unitree::write_core_command(
        plan.command, plan.command_mode, sdk_command);
    const std::uint64_t final_pre_send = monotonic_now_ns();
    const int set_send_status = udp.SetSend(sdk_command);
    const int send_status = set_send_status == 0 ? udp.Send() : -1;
    result = a1_base::PaceSendResult();
    result.transaction_id = plan.transaction_id;
    result.send_call_completed = a1_base::pace_collect::send_call_completed(
        set_send_status, send_status);
    result.final_pre_send_monotonic_ns = final_pre_send;
    result.send_monotonic_ns =
        result.send_call_completed ? monotonic_now_ns() : 0;
    result.sent_command_snapshot = a1_base::unitree::to_core_command(
        sdk_command, a1_base::PaceCommandMode::Damping);
    return true;
  };

  auto handle_safety_send = [&](a1_base::PaceOperationOutcome outcome) -> bool {
    for (int attempt = 0;
         attempt < 2 && outcome.safety_send_required(); ++attempt) {
      const bool finish_required =
          a1_base::pace_collect::safety_send_requires_finish(outcome);
      a1_base::PaceSendResult safety_result;
      if (!dispatch_safety_plan(outcome.safety_send_plan, safety_result)) {
        return false;
      }
      if (!finish_required) {
        return safety_result.send_call_completed;
      }
      outcome = collector.finish_send(safety_result);
    }
    return !outcome.safety_send_required();
  };

  bool safety_transport_failure_seen = false;
  std::uint64_t aligned_control_origin = 0;
  if (!a1_base::pace_collect::next_control_wake_after_consumed_packet(
          startup_last_receive_monotonic_ns, monotonic_now_ns(), kDtNs,
          kReceivePhaseOffsetNs, aligned_control_origin)) {
    return simulation_error("cannot project the control receive phase");
  }
  const std::uint64_t origin_monotonic_ns = aligned_control_origin;
  std::size_t cycle = 0;
  while (!collector.complete()) {
    const std::uint64_t scheduled_wake_monotonic_ns =
        origin_monotonic_ns + static_cast<std::uint64_t>(cycle) * kDtNs;
    const struct timespec wake_time =
        monotonic_timespec(scheduled_wake_monotonic_ns);
    int sleep_status = 0;
    do {
      sleep_status = ::clock_nanosleep(
          CLOCK_MONOTONIC, TIMER_ABSTIME, &wake_time, NULL);
    } while (sleep_status == EINTR);

    int receive_status = udp.Recv();
    while (!a1_base::pace_collect::receive_call_completed(receive_status)) {
      if (!a1_base::pace_collect::receive_poll_budget_remaining(
              scheduled_wake_monotonic_ns, monotonic_now_ns(),
              kReceivePollBudgetNs)) {
        break;
      }
      ::sched_yield();
      if (!a1_base::pace_collect::receive_poll_budget_remaining(
              scheduled_wake_monotonic_ns, monotonic_now_ns(),
              kReceivePollBudgetNs)) {
        break;
      }
      receive_status = udp.Recv();
    }
    const bool state_received =
        a1_base::pace_collect::receive_call_completed(receive_status);
    if (state_received) {
      udp.GetRecv(sdk_state);
    }
    const std::uint64_t recv_monotonic_ns = monotonic_now_ns();
    std::string state_reason;
    const bool state_valid =
        state_received &&
        a1_base::unitree::validate_low_state(sdk_state, state_reason);
    const a1_base::A1LowState core_state =
        a1_base::unitree::to_core_low_state(
            sdk_state, recv_monotonic_ns);

    a1_base::pace_collect::ImuSample imu_sample;
    imu_sample.gyro_norm = std::numeric_limits<double>::quiet_NaN();
    imu_sample.roll = std::numeric_limits<double>::quiet_NaN();
    imu_sample.pitch = std::numeric_limits<double>::quiet_NaN();
    if (state_valid) {
      const double gyro_x = static_cast<double>(sdk_state.imu.gyroscope[0]);
      const double gyro_y = static_cast<double>(sdk_state.imu.gyroscope[1]);
      const double gyro_z = static_cast<double>(sdk_state.imu.gyroscope[2]);
      imu_sample.gyro_norm =
          std::sqrt(gyro_x * gyro_x + gyro_y * gyro_y + gyro_z * gyro_z);
      imu_sample.roll = static_cast<double>(sdk_state.imu.rpy[0]);
      imu_sample.pitch = static_cast<double>(sdk_state.imu.rpy[1]);
    }

    a1_base::PaceCycleInput input;
    input.scheduled_wake_monotonic_ns = scheduled_wake_monotonic_ns;
    input.now_monotonic_ns = monotonic_now_ns();
    input.recv_monotonic_ns = recv_monotonic_ns;
    input.state_received = state_valid;
    input.low_state = core_state;
    input.sigint_requested = g_sigint_requested != 0;
    input.operator_fixture_stop = sleep_status != 0;
    const a1_base::pace_collect::OwnershipHeartbeatStatus ownership_status =
        ownership_gate.poll(monotonic_now_ns());
    input.ownership_fault = ownership_status.ownership_fault;
    input.monitor_heartbeat_stale = ownership_status.monitor_heartbeat_stale;

    if (state_valid) {
      a1_base::pace_collect::FootForces foot_forces;
      for (std::size_t foot = 0; foot < 4; ++foot) {
        foot_forces[foot] = core_state.foot_force[foot];
      }
      if (collector.state() == a1_base::PaceCollectorState::Baseline) {
        if (!foot_detector.record_baseline(foot_forces)) {
          input.operator_fixture_stop = true;
        }
      } else {
        if (foot_baseline_finalized) {
          input.foot_contact = foot_detector.detect_contact(foot_forces);
        } else {
          input.operator_fixture_stop = true;
        }
      }
    }
    input.imu_motion = imu_detector.detect_motion(imu_sample);

    a1_base::PaceCyclePlan cycle_plan;
    a1_base::PaceOperationOutcome outcome =
        collector.begin_cycle(input, cycle_plan);
    if (outcome.safety_send_required()) {
      if (!handle_safety_send(outcome)) {
        safety_transport_failure_seen = true;
      }
      ++cycle;
      continue;
    }
    if (!outcome.plan_ready()) {
      return simulation_error("begin_cycle returned no plan before Complete");
    }

    const std::uint64_t protection_pre_send =
        cycle_plan.command_requested ? monotonic_now_ns() : 0ULL;
    const a1_base::PaceProtectionResult protection =
        a1_base::unitree::apply_protection(
            safety, sdk_command, sdk_state, cycle_plan, 1,
            protection_pre_send);
    a1_base::PaceSendPlan send_plan;
    outcome = collector.finalize_protection(protection, send_plan);
    if (outcome.safety_send_required()) {
      if (!handle_safety_send(outcome)) {
        safety_transport_failure_seen = true;
      }
      ++cycle;
      continue;
    }
    if (!outcome.plan_ready()) {
      return simulation_error("finalize_protection returned no send plan");
    }

    a1_base::unitree::write_core_command(
        send_plan.command, send_plan.command_mode, sdk_command);
    const bool baseline_feedback_required =
        a1_base::pace_collect::feedback_keepalive_required(
            collector.state(), send_plan.command_requested);
    a1_base::PaceSendResult send_result;
    send_result.transaction_id = send_plan.transaction_id;
    if (send_plan.command_requested) {
      const std::uint64_t final_pre_send = monotonic_now_ns();
      a1_base::PaceCommandMode actual_mode = send_plan.command_mode;
      if (a1_base::pace_collect::position_send_deadline_expired(
              send_plan, final_pre_send)) {
        a1_base::unitree::write_damping_command(
            sdk_command, static_cast<float>(kNormalDampingKd));
        actual_mode = a1_base::PaceCommandMode::Damping;
        send_result.position_deadline_fallback_applied = true;
      }
      send_result.final_pre_send_monotonic_ns = final_pre_send;
      const int set_send_status = udp.SetSend(sdk_command);
      const int send_status = set_send_status == 0 ? udp.Send() : -1;
      send_result.send_call_completed =
          a1_base::pace_collect::send_call_completed(
              set_send_status, send_status);
      send_result.send_monotonic_ns =
          send_result.send_call_completed ? monotonic_now_ns() : 0;
      send_result.sent_command_snapshot =
          a1_base::unitree::to_core_command(sdk_command, actual_mode);
    }

    outcome = collector.finish_send(send_result);
    if (outcome.safety_send_required()) {
      if (!handle_safety_send(outcome)) {
        safety_transport_failure_seen = true;
      }
    } else if (!outcome.send_recorded()) {
      return simulation_error("finish_send did not record the cycle");
    } else if (baseline_feedback_required && !send_feedback_keepalive()) {
      return simulation_error("Baseline feedback keepalive send failed");
    }
    if (!baseline_finalization_attempted &&
        collector.state() == a1_base::PaceCollectorState::CenterRamp) {
      foot_baseline_finalized = foot_detector.finalize_baseline();
      baseline_finalization_attempted = true;
    }
    ++cycle;
  }

  a1_base::CollectionWriteRequest request;
  request.output_directory = output_directory;
  request.collection_mode = "execute";
  request.dt_s = kDtS;
  request.low_state_tick_step = tick_lock.tick_step();
  request.trial_valid = collector.trial_valid();
  request.stop_reason = collector.stop_reason();
  const a1_base::CollectionWriteResult write_result =
      a1_base::write_pace_collection(request, buffer, collector);
  if (!write_result.success) {
    return simulation_error("artifact writer failed: " + write_result.error);
  }

  const bool passed = !safety_transport_failure_seen &&
      collector.trial_valid() &&
      collector.stop_reason() == a1_base::PaceStopReason::None;
  std::cout << "{\"status\":\"" << (passed ? "PASS" : "FAIL")
            << "\",\"mode\":\"execute\",\"samples\":" << buffer.size()
            << ",\"fit_rows\":" << collector.fit_window_count() << "}"
            << std::endl;
  return passed ? 0 : 1;
}

bool parse_monitor_fd(const std::string& text, int& monitor_fd) {
  if (text.empty()) return false;
  const unsigned long long maximum =
      static_cast<unsigned long long>(std::numeric_limits<int>::max());
  unsigned long long parsed = 0;
  for (std::string::size_type index = 0; index < text.size(); ++index) {
    const char character = text[index];
    if (character < '0' || character > '9') return false;
    const unsigned long long digit =
        static_cast<unsigned long long>(character - '0');
    if (parsed > (maximum - digit) / 10ULL) return false;
    parsed = parsed * 10ULL + digit;
  }
  monitor_fd = static_cast<int>(parsed);
  return true;
}

int parse_options(int argc, char** argv, Options& options) {
  if (argc == 2 && std::strcmp(argv[1], "--help") == 0) {
    options.help = true;
    return 0;
  }
  for (int index = 1; index < argc; ++index) {
    const std::string argument(argv[index]);
    if (argument == "--help") {
      return cli_error("--help must be used alone");
    }
    if (argument == "--simulate") {
      if (options.simulate) {
        return cli_error("--simulate may be specified only once");
      }
      options.simulate = true;
      continue;
    }
    if (argument == "--execute") {
      if (options.execute) {
        return cli_error("--execute may be specified only once");
      }
      options.execute = true;
      continue;
    }
    if (argument == "--describe-trial") {
      if (options.describe_trial) return cli_error("--describe-trial may be specified only once");
      options.describe_trial = true;
      continue;
    }
    if (argument == "--confirm") {
      if (options.confirm_seen) {
        return cli_error("--confirm may be specified only once");
      }
      if (index + 1 >= argc || argv[index + 1][0] == '-') {
        return cli_error("--confirm requires the execute confirmation");
      }
      options.confirm_seen = true;
      options.confirmation = argv[++index];
      continue;
    }
    if (argument == "--output-dir") {
      if (options.output_seen) {
        return cli_error("--output-dir may be specified only once");
      }
      if (index + 1 >= argc || argv[index + 1][0] == '-') {
        return cli_error("--output-dir requires an absolute path");
      }
      options.output_seen = true;
      options.output_directory = argv[++index];
      continue;
    }
    if (argument == "--reserved-output-dir") {
      if (options.reserved_output_directory) {
        return cli_error("--reserved-output-dir may be specified only once");
      }
      options.reserved_output_directory = true;
      continue;
    }
    if (argument == "--monitor-fd") {
      if (options.monitor_fd_seen) {
        return cli_error("--monitor-fd may be specified only once");
      }
      if (index + 1 >= argc || argv[index + 1][0] == '-') {
        return cli_error("--monitor-fd requires a non-negative decimal FD");
      }
      int monitor_fd = -1;
      if (!parse_monitor_fd(argv[++index], monitor_fd)) {
        return cli_error("--monitor-fd requires a non-negative decimal FD");
      }
      options.monitor_fd_seen = true;
      options.monitor_fd = monitor_fd;
      continue;
    }
    return cli_error("unknown option: " + argument);
  }

  if (options.describe_trial) {
    if (options.simulate || options.execute || options.confirm_seen ||
        options.output_seen || options.reserved_output_directory ||
        options.monitor_fd_seen) {
      return cli_error("--describe-trial must be used alone");
    }
    return 0;
  }
  if (options.simulate == options.execute) {
    return cli_error("exactly one mode is required");
  }
  if (options.simulate && (options.confirm_seen || options.monitor_fd_seen ||
                           options.reserved_output_directory)) {
    return cli_error("--confirm, --monitor-fd, and --reserved-output-dir are forbidden in simulation mode");
  }
  if (options.execute &&
      (!options.confirm_seen || options.confirmation != kExecuteConfirmation)) {
    return cli_error("--execute requires --confirm A1_PACE_COLLECT");
  }
  if (options.execute && !options.monitor_fd_seen) {
    return cli_error("--execute requires --monitor-fd FD");
  }
  if (options.execute && !options.reserved_output_directory) {
    return cli_error("--execute requires --reserved-output-dir");
  }
  if (!options.output_seen || options.output_directory.empty() ||
      options.output_directory[0] != '/') {
    return cli_error("--output-dir must be an absolute path");
  }
  int path_error = 0;
  if (options.reserved_output_directory) {
    struct stat output_info;
    if (::lstat(options.output_directory.c_str(), &output_info) != 0) {
      return cli_error("cannot inspect reserved output directory: " +
                       std::string(std::strerror(errno)));
    }
    if (S_ISLNK(output_info.st_mode) || !S_ISDIR(output_info.st_mode)) {
      return cli_error("reserved output directory must be a non-symlink directory");
    }
  } else {
    if (path_exists(options.output_directory, path_error)) {
      return cli_error("output directory already exists");
    }
    if (path_error != ENOENT) {
      return cli_error("cannot inspect output directory: " +
                       std::string(std::strerror(path_error)));
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    Options options;
    const int parse_result = parse_options(argc, argv, options);
    if (parse_result != 0) {
      return parse_result;
    }
    if (options.help) {
      print_usage(std::cout);
      return 0;
    }
    if (options.describe_trial) {
      return run_describe_trial();
    }
    if (options.simulate) {
      return run_simulation(options.output_directory);
    }
    return run_execute(options.output_directory, options.monitor_fd);
  } catch (const std::exception& error) {
    return simulation_error(std::string("unexpected exception: ") +
                            error.what());
  } catch (...) {
    return simulation_error("unexpected non-standard exception");
  }
}
