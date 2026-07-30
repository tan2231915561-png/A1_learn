#include "a1_base/excitation.hpp"
#include "a1_base/pace_collector.hpp"

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <new>
#include <vector>

namespace {

std::size_t g_allocation_count = 0;
bool g_count_allocations = false;

}  // namespace

void* operator new(std::size_t size) {
  if (g_count_allocations) {
    ++g_allocation_count;
  }
  void* memory = std::malloc(size == 0 ? 1 : size);
  if (memory == NULL) {
    throw std::bad_alloc();
  }
  return memory;
}

void* operator new[](std::size_t size) {
  if (g_count_allocations) {
    ++g_allocation_count;
  }
  void* memory = std::malloc(size == 0 ? 1 : size);
  if (memory == NULL) {
    throw std::bad_alloc();
  }
  return memory;
}

void operator delete(void* memory) noexcept { std::free(memory); }
void operator delete[](void* memory) noexcept { std::free(memory); }

namespace {

const std::size_t kVirtualCycles = 15000;
const std::size_t kFitRows = 10000;
const std::uint64_t kDtNs = 2000000ULL;
const std::uint64_t kOriginNs = 1000000000ULL;
const std::size_t kFaultScenarioCount = 17;

class PostArmAllocationGuard {
 public:
  PostArmAllocationGuard()
      : start_(g_allocation_count), active_(true) {
    g_count_allocations = true;
  }

  ~PostArmAllocationGuard() {
    if (active_) {
      g_count_allocations = false;
    }
  }

  std::size_t stop() {
    g_count_allocations = false;
    active_ = false;
    return g_allocation_count - start_;
  }

 private:
  std::size_t start_;
  bool active_;
};

int fail(const char* reason) {
  std::cout << "{\"status\":\"FAIL\",\"reason\":\"" << reason
            << "\"}" << std::endl;
  return 1;
}

a1_base::ChirpConfig make_chirp_config() {
  a1_base::ChirpConfig config;
  config.dt_s = 0.002;
  config.duration_s = 20.0;
  config.f0_hz = 0.1;
  config.f1_hz = 10.0;
  for (std::size_t leg = 0; leg < 4; ++leg) {
    const std::size_t base = 3 * leg;
    const double leg_sentinel = 0.001 * static_cast<double>(leg);
    config.center_rad.values[base] = leg_sentinel;
    config.center_rad.values[base + 1] = 0.8 + leg_sentinel;
    config.center_rad.values[base + 2] = -1.5 - leg_sentinel;
  }
  for (std::size_t joint = 0;
       joint < config.center_rad.values.size(); ++joint) {
    config.amplitude_rad.values[joint] = 0.005;
    config.direction.values[joint] = joint % 2 == 0 ? 1.0 : -1.0;
    config.phase_rad.values[joint] = 0.0;
  }
  return config;
}

a1_base::PaceCollectorConfig make_collector_config(
    const a1_base::ChirpConfig& chirp_config) {
  a1_base::PaceCollectorConfig config;
  config.center_rad = chirp_config.center_rad;
  config.schedule.baseline_cycles = 1000;
  config.schedule.center_ramp_cycles = 1000;
  config.schedule.chirp_ramp_in_cycles = 1000;
  config.schedule.chirp_cycles = kFitRows;
  config.schedule.chirp_ramp_out_cycles = 1000;
  config.schedule.normal_damping_cycles = 1000;
  config.schedule.fault_damping_min_cycles = 1000;
  return config;
}

a1_base::A1LowState make_low_state(
    const a1_base::JointVector& measured_position,
    std::uint64_t tick) {
  a1_base::A1LowState state;
  state.tick = tick;
  state.timestamp_sec = static_cast<double>(tick) * 0.002;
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
  state.imu.quaternion[0] = 0.99;
  state.imu.quaternion[1] = 0.01;
  state.imu.quaternion[2] = 0.02;
  state.imu.quaternion[3] = 0.03;
  for (std::size_t component = 0; component < 3; ++component) {
    state.imu.gyroscope[component] =
        0.1 * static_cast<double>(component + 1);
    state.imu.accelerometer[component] =
        0.4 + 0.1 * static_cast<double>(component);
    state.imu.rpy[component] =
        0.01 * static_cast<double>(component + 1);
  }
  state.imu.valid = true;
  for (std::size_t joint = 0; joint < state.motor.size(); ++joint) {
    state.motor[joint].q = measured_position.values[joint];
    state.motor[joint].dq = 0.001 * static_cast<double>(joint + 1);
    state.motor[joint].tau_est = 0.01 * static_cast<double>(joint + 1);
    state.motor[joint].temperature =
        40.0 + 0.1 * static_cast<double>(joint);
    state.motor[joint].mode = 0x0A + static_cast<int>(joint);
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

a1_base::PaceCycleInput make_cycle_input(
    const a1_base::JointVector& measured_position,
    std::size_t cycle) {
  a1_base::PaceCycleInput input;
  input.scheduled_wake_monotonic_ns =
      kOriginNs + static_cast<std::uint64_t>(cycle) * kDtNs;
  input.now_monotonic_ns = input.scheduled_wake_monotonic_ns;
  input.recv_monotonic_ns = input.now_monotonic_ns;
  input.state_received = true;
  input.low_state = make_low_state(measured_position, cycle + 1);
  return input;
}

a1_base::PaceProtectionResult make_passthrough_protection(
    const a1_base::PaceCyclePlan& plan,
    std::uint64_t candidate_pre_send_monotonic_ns) {
  a1_base::PaceProtectionResult result;
  result.transaction_id = plan.transaction_id;
  result.pre_send_monotonic_ns = plan.command_requested
      ? candidate_pre_send_monotonic_ns
      : 0;
  result.protection_sequence =
      plan.command_mode == a1_base::PaceCommandMode::Position
          ? a1_base::PaceProtectionSequence::PositionLimitThenPowerProtect
          : a1_base::PaceProtectionSequence::Bypassed;
  result.sdk_requested_command = plan.command;
  result.post_position_limit_command = plan.command;
  result.post_power_protect_command = plan.command;
  return result;
}

bool has_fault_flag(const a1_base::PaceFaultFlags& flags) {
  return flags.stale_state || flags.duplicate_tick ||
         flags.nonfinite_state || flags.deadline_miss ||
         flags.buffer_overflow || flags.joint_clamp || flags.slew_clamp ||
         flags.power_protect_changed || flags.foot_contact ||
         flags.imu_motion || flags.ownership_fault ||
         flags.monitor_heartbeat_stale || flags.operator_fixture_stop ||
         flags.fault_active;
}

bool full_telemetry_valid(
    const a1_base::PaceRawSample& sample,
    std::size_t index,
    const a1_base::JointVector& expected_measured_position) {
  const a1_base::A1LowState& state = sample.measured_state;
  const a1_base::A1LowStateCapability& capability = state.capability;
  if (sample.recv_monotonic_ns !=
          kOriginNs + static_cast<std::uint64_t>(index) * kDtNs ||
      state.tick != index + 1 ||
      state.timestamp_sec != static_cast<double>(index + 1) * 0.002 ||
      !capability.has_motor_position ||
      !capability.has_motor_velocity ||
      !capability.has_motor_torque || !capability.has_motor_mode ||
      !capability.has_motor_temperature ||
      !capability.has_imu_quaternion || !capability.has_imu_gyro ||
      !capability.has_imu_acc || !capability.has_imu_rpy ||
      !capability.has_foot_force || !capability.has_foot_force_est ||
      !state.imu.valid || sample.power_v_valid || sample.power_a_valid) {
    return false;
  }
  for (std::size_t joint = 0; joint < state.motor.size(); ++joint) {
    const a1_base::A1MotorState& motor = state.motor[joint];
    if (!motor.valid ||
        motor.q != expected_measured_position.values[joint] ||
        motor.dq != 0.001 * static_cast<double>(joint + 1) ||
        motor.tau_est != 0.01 * static_cast<double>(joint + 1) ||
        motor.temperature != 40.0 + 0.1 * static_cast<double>(joint) ||
        motor.mode != 0x0A + static_cast<int>(joint)) {
      return false;
    }
  }
  const double expected_quaternion[4] = {0.99, 0.01, 0.02, 0.03};
  for (std::size_t component = 0; component < 4; ++component) {
    if (state.imu.quaternion[component] !=
        expected_quaternion[component]) return false;
  }
  for (std::size_t component = 0; component < 3; ++component) {
    if (state.imu.gyroscope[component] !=
            0.1 * static_cast<double>(component + 1) ||
        state.imu.accelerometer[component] !=
            0.4 + 0.1 * static_cast<double>(component) ||
        state.imu.rpy[component] !=
            0.01 * static_cast<double>(component + 1)) {
      return false;
    }
  }
  for (std::size_t foot = 0; foot < 4; ++foot) {
    if (!state.foot_force_valid[foot] ||
        !state.foot_force_est_valid[foot] ||
        state.foot_force[foot] != 10.0 + static_cast<double>(foot) ||
        state.foot_force_est[foot] != 20.0 + static_cast<double>(foot)) {
      return false;
    }
  }
  return true;
}

bool final_command_valid(const a1_base::PaceRawSample& sample) {
  if (sample.collector_state == a1_base::PaceCollectorState::Baseline) {
    return !sample.command_sent && sample.send_monotonic_ns == 0;
  }
  if (!sample.command_sent || sample.send_monotonic_ns == 0) {
    return false;
  }
  for (std::size_t joint = 0; joint < sample.sent_command.motor.size();
       ++joint) {
    const a1_base::A1MotorCmd& command = sample.sent_command.motor[joint];
    if (!command.enabled) {
      return false;
    }
    if (sample.collector_state ==
        a1_base::PaceCollectorState::NormalDamping) {
      if (command.q_des != a1_base::pace_constants::kPosStopF ||
          command.dq_des != a1_base::pace_constants::kVelStopF ||
          command.kp != 0.0 || command.kd != 4.0 ||
          command.tau_ff != 0.0) {
        return false;
      }
    } else if (command.kp != 25.0 || command.kd != 0.5 ||
               command.dq_des != 0.0 || command.tau_ff != 0.0 ||
               sample.excitation_q.values[joint] != command.q_des ||
               sample.pre_protect_command.motor[joint].q_des !=
                   command.q_des) {
      return false;
    }
  }
  return true;
}

enum class OfflineFaultCase {
  Sigint,
  StaleState,
  DuplicateTick,
  NonfiniteState,
  MotorTemperature,
  TrackingError,
  RollPitch,
  FootContact,
  DeadlineMiss,
  BufferOverflow,
  OwnershipFault,
  MonitorHeartbeatStale,
  JointClamp,
  SlewClamp,
  PowerProtectChanged,
  OperatorFixtureStop,
  ImuMotion,
};

bool exact_damping_command(const a1_base::PaceSendPlan& plan) {
  if (!plan.command_requested ||
      plan.command_mode != a1_base::PaceCommandMode::Damping) {
    return false;
  }
  for (std::size_t joint = 0; joint < plan.command.motor.size(); ++joint) {
    const a1_base::A1MotorCmd& command = plan.command.motor[joint];
    if (command.q_des != a1_base::pace_constants::kPosStopF ||
        command.dq_des != a1_base::pace_constants::kVelStopF ||
        command.kp != 0.0 || command.kd != 4.0 ||
        command.tau_ff != 0.0 || !command.enabled) {
      return false;
    }
  }
  return true;
}

bool exact_damping_snapshot(const a1_base::A1LowCmd& command) {
  for (std::size_t joint = 0; joint < command.motor.size(); ++joint) {
    const a1_base::A1MotorCmd& motor = command.motor[joint];
    if (motor.q_des != a1_base::pace_constants::kPosStopF ||
        motor.dq_des != a1_base::pace_constants::kVelStopF ||
        motor.kp != 0.0 || motor.kd != 4.0 || motor.tau_ff != 0.0 ||
        !motor.enabled) {
      return false;
    }
  }
  return true;
}

a1_base::A1LowCmd make_damping_snapshot() {
  a1_base::A1LowCmd command;
  for (std::size_t joint = 0; joint < command.motor.size(); ++joint) {
    command.motor[joint].q_des = a1_base::pace_constants::kPosStopF;
    command.motor[joint].dq_des = a1_base::pace_constants::kVelStopF;
    command.motor[joint].kp = 0.0;
    command.motor[joint].kd = 4.0;
    command.motor[joint].tau_ff = 0.0;
    command.motor[joint].enabled = true;
  }
  return command;
}

class FakeCommandSink {
 public:
  FakeCommandSink()
      : transactions_seen_(0), send_calls_(0), safety_send_calls_(0),
        external_io_calls_(0) {}

  bool consume(const a1_base::PaceSendPlan& plan,
               std::uint64_t final_pre_send_monotonic_ns,
               a1_base::PaceSendResult& result) {
    ++transactions_seen_;
    result = a1_base::PaceSendResult();
    result.transaction_id = plan.transaction_id;
    if (!plan.command_requested) {
      return plan.command_mode == a1_base::PaceCommandMode::None;
    }
    ++send_calls_;
    result.send_call_completed = true;
    result.final_pre_send_monotonic_ns = final_pre_send_monotonic_ns;
    result.send_monotonic_ns = final_pre_send_monotonic_ns;
    if (plan.command_mode == a1_base::PaceCommandMode::Position &&
        final_pre_send_monotonic_ns >
            plan.position_valid_until_monotonic_ns) {
      result.position_deadline_fallback_applied = true;
      result.sent_command_snapshot = make_damping_snapshot();
    } else {
      result.sent_command_snapshot = plan.command;
    }
    return true;
  }

  bool consume_safety(const a1_base::PaceOperationOutcome& outcome,
                      std::uint64_t final_pre_send_monotonic_ns) {
    if (!outcome.safety_send_required() ||
        !exact_damping_command(outcome.safety_send_plan)) {
      return false;
    }
    a1_base::PaceSendResult result;
    if (!consume(outcome.safety_send_plan,
                 final_pre_send_monotonic_ns, result) ||
        !result.send_call_completed ||
        result.position_deadline_fallback_applied ||
        !exact_damping_snapshot(result.sent_command_snapshot)) {
      return false;
    }
    ++safety_send_calls_;
    return true;
  }

  std::size_t transactions_seen() const { return transactions_seen_; }
  std::size_t send_calls() const { return send_calls_; }
  std::size_t safety_send_calls() const { return safety_send_calls_; }
  std::size_t external_io_calls() const { return external_io_calls_; }

 private:
  std::size_t transactions_seen_;
  std::size_t send_calls_;
  std::size_t safety_send_calls_;
  std::size_t external_io_calls_;
};

bool execute_nominal_cycle(a1_base::PaceCollector& collector,
                           a1_base::JointVector& measured_position,
                           std::size_t cycle,
                           FakeCommandSink& sink) {
  const a1_base::PaceCycleInput input =
      make_cycle_input(measured_position, cycle);
  a1_base::PaceCyclePlan cycle_plan;
  if (!collector.begin_cycle(input, cycle_plan).plan_ready()) {
    return false;
  }
  const a1_base::PaceProtectionResult protection =
      make_passthrough_protection(
          cycle_plan, input.now_monotonic_ns + 1000ULL);
  a1_base::PaceSendPlan send_plan;
  if (!collector.finalize_protection(protection, send_plan).plan_ready()) {
    return false;
  }
  a1_base::PaceSendResult send_result;
  if (!sink.consume(send_plan, input.now_monotonic_ns + 1000ULL,
                    send_result)) {
    return false;
  }
  if (!collector.finish_send(send_result).send_recorded()) {
    return false;
  }
  if (send_plan.command_mode == a1_base::PaceCommandMode::Position) {
    for (std::size_t joint = 0;
         joint < measured_position.values.size(); ++joint) {
      measured_position.values[joint] =
          send_plan.command.motor[joint].q_des;
    }
  }
  return true;
}

bool run_fault_scenario(
    OfflineFaultCase fault,
    a1_base::PaceStopReason expected_reason,
    const a1_base::ChirpConfig& chirp_config,
    const std::vector<a1_base::TimedJointTarget>& chirp,
    FakeCommandSink& sink) {
  a1_base::PaceCollectorConfig config =
      make_collector_config(chirp_config);
  config.schedule.baseline_cycles = 1;
  config.schedule.center_ramp_cycles = 10;
  config.schedule.chirp_ramp_in_cycles = 1;
  config.schedule.chirp_ramp_out_cycles = 1;
  config.schedule.normal_damping_cycles = 1000;
  config.schedule.fault_damping_min_cycles = 1000;
  a1_base::PaceSampleBuffer buffer(
      config.schedule.total_valid_cycles() +
      config.schedule.fault_damping_min_cycles);
  a1_base::PaceCollector collector(config, chirp, buffer);
  if (!collector.arm()) {
    return false;
  }
  PostArmAllocationGuard allocation_guard;

  a1_base::JointVector measured_position = chirp_config.center_rad;
  if (!execute_nominal_cycle(collector, measured_position, 0, sink) ||
      !execute_nominal_cycle(collector, measured_position, 1, sink)) {
    return false;
  }

  a1_base::PaceCycleInput input = make_cycle_input(measured_position, 2);
  switch (fault) {
    case OfflineFaultCase::Sigint:
      input.sigint_requested = true;
      break;
    case OfflineFaultCase::StaleState:
      input.state_received = false;
      break;
    case OfflineFaultCase::DuplicateTick:
      input.low_state.tick = 2;
      break;
    case OfflineFaultCase::NonfiniteState:
      input.low_state.motor[0].q =
          std::numeric_limits<double>::quiet_NaN();
      break;
    case OfflineFaultCase::MotorTemperature:
      input.low_state.motor[0].temperature = 75.0;
      break;
    case OfflineFaultCase::TrackingError:
      input.low_state.motor[0].q += 0.750001;
      break;
    case OfflineFaultCase::RollPitch:
      input.low_state.imu.rpy[0] = 0.850001;
      break;
    case OfflineFaultCase::FootContact:
      input.foot_contact = true;
      break;
    case OfflineFaultCase::DeadlineMiss:
      input.now_monotonic_ns =
          input.scheduled_wake_monotonic_ns + 500001ULL;
      input.recv_monotonic_ns = input.now_monotonic_ns;
      break;
    case OfflineFaultCase::BufferOverflow:
      input.capture_buffer_overflow = true;
      break;
    case OfflineFaultCase::OwnershipFault:
      input.ownership_fault = true;
      break;
    case OfflineFaultCase::MonitorHeartbeatStale:
      input.monitor_heartbeat_stale = true;
      break;
    case OfflineFaultCase::OperatorFixtureStop:
      input.operator_fixture_stop = true;
      break;
    case OfflineFaultCase::ImuMotion:
      input.imu_motion = true;
      break;
    case OfflineFaultCase::JointClamp:
    case OfflineFaultCase::SlewClamp:
    case OfflineFaultCase::PowerProtectChanged:
      break;
  }

  a1_base::PaceCyclePlan cycle_plan;
  if (!collector.begin_cycle(input, cycle_plan).plan_ready()) {
    return false;
  }
  a1_base::PaceProtectionResult protection =
      make_passthrough_protection(
          cycle_plan, input.now_monotonic_ns + 1000ULL);
  if (fault == OfflineFaultCase::JointClamp) {
    protection.post_position_limit_command.motor[0].q_des += 0.001;
    protection.post_power_protect_command =
        protection.post_position_limit_command;
  } else if (fault == OfflineFaultCase::SlewClamp) {
    protection.slew_clamp = true;
  } else if (fault == OfflineFaultCase::PowerProtectChanged) {
    protection.post_power_protect_command.motor[0].q_des += 0.001;
  }

  a1_base::PaceSendPlan send_plan;
  if (!collector.finalize_protection(protection, send_plan).plan_ready() ||
      !exact_damping_command(send_plan)) {
    return false;
  }
  a1_base::PaceSendResult send_result;
  if (!sink.consume(send_plan, input.now_monotonic_ns + 1000ULL,
                    send_result)) {
    return false;
  }
  const a1_base::PaceOperationOutcome finish_outcome =
      collector.finish_send(send_result);
  if (finish_outcome.safety_send_required()) {
    if (!sink.consume_safety(finish_outcome,
                             input.now_monotonic_ns + 1001ULL)) {
      return false;
    }
  } else if (!finish_outcome.send_recorded()) {
    return false;
  }
  const bool no_allocations = allocation_guard.stop() == 0;
  return no_allocations &&
         collector.state() == a1_base::PaceCollectorState::FaultDamping &&
         !collector.trial_valid() &&
         collector.stop_reason() == expected_reason &&
         buffer[buffer.size() - 1].stop_reason == expected_reason;
}

bool run_all_fault_scenarios(
    const a1_base::ChirpConfig& chirp_config,
    const std::vector<a1_base::TimedJointTarget>& chirp,
    FakeCommandSink& sink) {
  const OfflineFaultCase faults[kFaultScenarioCount] = {
      OfflineFaultCase::Sigint,
      OfflineFaultCase::StaleState,
      OfflineFaultCase::DuplicateTick,
      OfflineFaultCase::NonfiniteState,
      OfflineFaultCase::MotorTemperature,
      OfflineFaultCase::TrackingError,
      OfflineFaultCase::RollPitch,
      OfflineFaultCase::FootContact,
      OfflineFaultCase::DeadlineMiss,
      OfflineFaultCase::BufferOverflow,
      OfflineFaultCase::OwnershipFault,
      OfflineFaultCase::MonitorHeartbeatStale,
      OfflineFaultCase::JointClamp,
      OfflineFaultCase::SlewClamp,
      OfflineFaultCase::PowerProtectChanged,
      OfflineFaultCase::OperatorFixtureStop,
      OfflineFaultCase::ImuMotion,
  };
  const a1_base::PaceStopReason reasons[kFaultScenarioCount] = {
      a1_base::PaceStopReason::Sigint,
      a1_base::PaceStopReason::StaleState,
      a1_base::PaceStopReason::DuplicateTick,
      a1_base::PaceStopReason::NonfiniteState,
      a1_base::PaceStopReason::MotorTemperature,
      a1_base::PaceStopReason::TrackingError,
      a1_base::PaceStopReason::RollPitch,
      a1_base::PaceStopReason::FootContact,
      a1_base::PaceStopReason::DeadlineMiss,
      a1_base::PaceStopReason::BufferOverflow,
      a1_base::PaceStopReason::OwnershipFault,
      a1_base::PaceStopReason::MonitorHeartbeatStale,
      a1_base::PaceStopReason::JointClamp,
      a1_base::PaceStopReason::SlewClamp,
      a1_base::PaceStopReason::PowerProtectChanged,
      a1_base::PaceStopReason::OperatorFixtureStop,
      a1_base::PaceStopReason::ImuMotion,
  };
  for (std::size_t index = 0; index < kFaultScenarioCount; ++index) {
    if (!run_fault_scenario(faults[index], reasons[index],
                            chirp_config, chirp, sink)) {
      return false;
    }
  }
  return true;
}

int run_check() {
  const a1_base::ChirpConfig chirp_config = make_chirp_config();
  const std::vector<a1_base::TimedJointTarget> chirp =
      a1_base::make_linear_chirp(chirp_config);
  if (chirp.size() != kFitRows) {
    return fail("chirp_row_count");
  }

  const a1_base::PaceCollectorConfig collector_config =
      make_collector_config(chirp_config);
  if (collector_config.schedule.total_valid_cycles() != kVirtualCycles) {
    return fail("schedule_cycle_count");
  }
  a1_base::PaceSampleBuffer buffer(
      kVirtualCycles + collector_config.schedule.fault_damping_min_cycles);
  a1_base::PaceCollector collector(collector_config, chirp, buffer);
  if (!collector.arm()) {
    return fail("arm");
  }

  a1_base::JointVector measured_position = chirp_config.center_rad;
  std::size_t no_command_cycles = 0;
  std::size_t position_commands = 0;
  std::size_t damping_commands = 0;
  FakeCommandSink sink;
  PostArmAllocationGuard allocation_guard;

  for (std::size_t cycle = 0; cycle < kVirtualCycles; ++cycle) {
    const a1_base::PaceCycleInput input =
        make_cycle_input(measured_position, cycle);
    a1_base::PaceCyclePlan cycle_plan;
    if (!collector.begin_cycle(input, cycle_plan).plan_ready()) {
      return fail("begin_cycle");
    }

    const a1_base::PaceProtectionResult protection =
        make_passthrough_protection(
            cycle_plan, input.now_monotonic_ns + 1000ULL);
    a1_base::PaceSendPlan send_plan;
    if (!collector.finalize_protection(protection, send_plan).plan_ready()) {
      return fail("finalize_protection");
    }

    if (!send_plan.command_requested) {
      ++no_command_cycles;
    } else if (send_plan.command_mode == a1_base::PaceCommandMode::Position) {
      ++position_commands;
    } else if (send_plan.command_mode == a1_base::PaceCommandMode::Damping) {
      ++damping_commands;
    } else {
      return fail("invalid_send_mode");
    }

    a1_base::PaceSendResult send_result;
    if (!sink.consume(send_plan, input.now_monotonic_ns + 1000ULL,
                      send_result)) {
      return fail("fake_sink");
    }
    if (!collector.finish_send(send_result).send_recorded()) {
      return fail("finish_send");
    }

    if (send_plan.command_mode == a1_base::PaceCommandMode::Position) {
      for (std::size_t joint = 0;
           joint < measured_position.values.size(); ++joint) {
        measured_position.values[joint] =
            send_plan.command.motor[joint].q_des;
      }
    }
  }
  const std::size_t normal_post_arm_allocations = allocation_guard.stop();

  if (!collector.complete()) {
    return fail("collector_not_complete");
  }
  if (!collector.trial_valid()) {
    return fail("trial_invalid");
  }
  if (collector.stop_reason() != a1_base::PaceStopReason::None) {
    return fail("unexpected_stop_reason");
  }
  if (buffer.size() != kVirtualCycles) {
    return fail("buffer_row_count");
  }
  if (collector.fit_window_start() != 3000 ||
      collector.fit_window_end() != 13000 ||
      collector.fit_window_count() != kFitRows) {
    return fail("fit_window_contract");
  }
  if (no_command_cycles != 1000 || position_commands != 13000 ||
      damping_commands != 1000) {
    return fail("command_count");
  }

  std::size_t baseline_rows = 0;
  std::size_t center_ramp_rows = 0;
  std::size_t chirp_ramp_in_rows = 0;
  std::size_t fit_rows = 0;
  std::size_t chirp_ramp_out_rows = 0;
  std::size_t normal_damping_rows = 0;
  std::size_t full_telemetry_rows = 0;
  std::uint64_t previous_send_monotonic_ns = 0;
  a1_base::JointVector expected_measured_position =
      chirp_config.center_rad;
  for (std::size_t index = 0; index < buffer.size(); ++index) {
    const a1_base::PaceRawSample& sample = buffer[index];
    if (sample.sample_index != index || has_fault_flag(sample.flags) ||
        sample.stop_reason != a1_base::PaceStopReason::None) {
      return fail("raw_sample_integrity");
    }
    if (!full_telemetry_valid(sample, index,
                              expected_measured_position) ||
        !final_command_valid(sample)) {
      return fail("full_telemetry_contract");
    }
    ++full_telemetry_rows;
    if (sample.command_sent) {
      const std::uint64_t expected_send =
          kOriginNs + static_cast<std::uint64_t>(index) * kDtNs + 1000ULL;
      if (sample.send_monotonic_ns != expected_send ||
          (previous_send_monotonic_ns != 0 &&
           sample.send_monotonic_ns - previous_send_monotonic_ns != kDtNs)) {
        return fail("send_timestamp_sequence");
      }
      previous_send_monotonic_ns = sample.send_monotonic_ns;
    }
    const bool expected_fit = index >= 3000 && index < 13000;
    if (sample.in_fit_window != expected_fit) {
      return fail("fit_window_contiguity");
    }
    switch (sample.collector_state) {
      case a1_base::PaceCollectorState::Baseline:
        ++baseline_rows;
        break;
      case a1_base::PaceCollectorState::CenterRamp:
        ++center_ramp_rows;
        break;
      case a1_base::PaceCollectorState::ChirpRampIn:
        ++chirp_ramp_in_rows;
        break;
      case a1_base::PaceCollectorState::Chirp:
        ++fit_rows;
        break;
      case a1_base::PaceCollectorState::ChirpRampOut:
        ++chirp_ramp_out_rows;
        break;
      case a1_base::PaceCollectorState::NormalDamping:
        ++normal_damping_rows;
        break;
      default:
        return fail("unexpected_collector_state");
    }
    if (sample.collector_state == a1_base::PaceCollectorState::CenterRamp ||
        sample.collector_state ==
            a1_base::PaceCollectorState::ChirpRampIn ||
        sample.collector_state == a1_base::PaceCollectorState::Chirp ||
        sample.collector_state ==
            a1_base::PaceCollectorState::ChirpRampOut) {
      for (std::size_t joint = 0;
           joint < expected_measured_position.values.size(); ++joint) {
        expected_measured_position.values[joint] =
            sample.sent_command.motor[joint].q_des;
      }
    }
  }

  if (baseline_rows != 1000 || center_ramp_rows != 1000 ||
      chirp_ramp_in_rows != 1000 || fit_rows != kFitRows ||
      chirp_ramp_out_rows != 1000 || normal_damping_rows != 1000) {
      return fail("state_row_count");
  }
  if (full_telemetry_rows != kVirtualCycles ||
      collector.dropped_sample_count() != 0) {
    return fail("full_telemetry_row_count");
  }
  if (normal_post_arm_allocations != 0) {
    return fail("post_arm_allocation");
  }
  if (!run_all_fault_scenarios(chirp_config, chirp, sink)) {
    return fail("fault_injection");
  }
  if (sink.transactions_seen() != 15052 || sink.send_calls() != 14035 ||
      sink.safety_send_calls() != 1 ||
      sink.external_io_calls() != 0) {
    return fail("fake_sink_counts");
  }

  std::cout
      << "{\"status\":\"PASS\",\"virtual_cycles\":" << kVirtualCycles
      << ",\"virtual_duration_ns\":" << kVirtualCycles * kDtNs
      << ",\"rate_hz\":500,\"samples\":" << buffer.size()
      << ",\"fit_rows\":" << fit_rows
      << ",\"collector_complete\":true,\"trial_valid\":true"
      << ",\"position_commands\":" << position_commands
      << ",\"damping_commands\":" << damping_commands
      << ",\"no_command_cycles\":" << no_command_cycles
      << ",\"fault_scenarios\":" << kFaultScenarioCount
      << ",\"full_telemetry_rows\":" << full_telemetry_rows
      << ",\"post_arm_allocations\":" << normal_post_arm_allocations
      << ",\"fake_sink_transactions\":" << sink.transactions_seen()
      << ",\"fake_sink_send_calls\":" << sink.send_calls()
      << ",\"fake_sink_safety_send_calls\":"
      << sink.safety_send_calls()
      << ",\"external_io_calls\":" << sink.external_io_calls()
      << "}" << std::endl;
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 3 || std::strcmp(argv[1], "--stress-seconds") != 0 ||
      std::strcmp(argv[2], "30") != 0) {
    return fail("usage: --stress-seconds 30");
  }
  try {
    return run_check();
  } catch (...) {
    return fail("unexpected_exception");
  }
}
