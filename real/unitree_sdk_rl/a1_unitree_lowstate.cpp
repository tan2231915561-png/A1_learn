#include "a1_unitree_lowstate.hpp"

#include <cmath>

namespace a1_base {
namespace unitree {
namespace {

constexpr int kA1MotorCount = 12;

bool finite(float value) {
  return std::isfinite(static_cast<double>(value));
}

bool valid_quaternion(const float* quaternion) {
  double norm_squared = 0.0;
  for (int axis = 0; axis < 4; ++axis) {
    if (!finite(quaternion[axis])) {
      return false;
    }
    const double value = quaternion[axis];
    norm_squared += value * value;
  }
  const double norm = std::sqrt(norm_squared);
  return norm >= 0.5 && norm <= 1.5;
}

}  // namespace

const std::array<const char*, 12>& unitree_joint_names() {
  static const std::array<const char*, 12> names = {{
      "FR_hip", "FR_thigh", "FR_calf", "FL_hip", "FL_thigh", "FL_calf",
      "RR_hip", "RR_thigh", "RR_calf", "RL_hip", "RL_thigh", "RL_calf",
  }};
  return names;
}

const std::array<const char*, 12>& pace_joint_names() {
  static const std::array<const char*, 12> names = {{
      "FL_hip", "FR_hip", "RL_hip", "RR_hip", "FL_thigh", "FR_thigh",
      "RL_thigh", "RR_thigh", "FL_calf", "FR_calf", "RL_calf", "RR_calf",
  }};
  return names;
}

const std::array<int, 12>& pace_to_unitree_motor_indices() {
  static const std::array<int, 12> indices = {{
      3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8,
  }};
  return indices;
}

const std::array<int, 12>& unitree_motor_to_pace_indices() {
  static const std::array<int, 12> indices = {{
      1, 5, 9, 0, 4, 8, 3, 7, 11, 2, 6, 10,
  }};
  return indices;
}

bool validate_low_state(const UNITREE_LEGGED_SDK::LowState& state,
                        std::string& reason) {
  const std::array<const char*, 12>& names = unitree_joint_names();
  for (int motor = 0; motor < kA1MotorCount; ++motor) {
    if (!finite(state.motorState[motor].q) ||
        !finite(state.motorState[motor].dq) ||
        !finite(state.motorState[motor].tauEst)) {
      reason = std::string("non-finite motor state at ") + names[motor];
      return false;
    }
  }
  for (int axis = 0; axis < 4; ++axis) {
    if (!finite(state.imu.quaternion[axis])) {
      reason = "non-finite imu quaternion";
      return false;
    }
  }
  if (!valid_quaternion(state.imu.quaternion)) {
    reason = "invalid imu quaternion norm";
    return false;
  }
  for (int axis = 0; axis < 3; ++axis) {
    if (!finite(state.imu.gyroscope[axis]) ||
        !finite(state.imu.accelerometer[axis]) ||
        !finite(state.imu.rpy[axis])) {
      reason = "non-finite imu gyro/acc/rpy";
      return false;
    }
  }
  return true;
}

bool check_low_state_tick_freshness(std::uint32_t tick,
                                    bool initialized,
                                    std::uint32_t& last_tick,
                                    int& stale_tick_count,
                                    int max_stale_ticks,
                                    std::string& reason) {
  if (!initialized) {
    last_tick = tick;
    stale_tick_count = 0;
    return true;
  }
  const std::uint32_t delta = tick - last_tick;
  const bool forward = delta != 0u && delta < 0x80000000u;
  if (!forward) {
    ++stale_tick_count;
  } else {
    last_tick = tick;
    stale_tick_count = 0;
  }
  if (stale_tick_count > max_stale_ticks) {
    reason = "LowState tick stale";
    return false;
  }
  return true;
}

A1LowState to_core_low_state(const UNITREE_LEGGED_SDK::LowState& state,
                             std::uint64_t receive_monotonic_ns) {
  A1LowState result;
  for (int motor = 0; motor < kA1MotorCount; ++motor) {
    const UNITREE_LEGGED_SDK::MotorState& source = state.motorState[motor];
    A1MotorState& destination = result.motor[motor];
    destination.q = source.q;
    destination.dq = source.dq;
    destination.tau_est = source.tauEst;
    destination.temperature = source.temperature;
    destination.mode = source.mode;
    destination.valid = finite(source.q) && finite(source.dq) &&
                        finite(source.tauEst);
  }
  bool imu_valid = true;
  for (int axis = 0; axis < 4; ++axis) {
    result.imu.quaternion[axis] = state.imu.quaternion[axis];
    imu_valid = imu_valid && finite(state.imu.quaternion[axis]);
  }
  for (int axis = 0; axis < 3; ++axis) {
    result.imu.gyroscope[axis] = state.imu.gyroscope[axis];
    result.imu.accelerometer[axis] = state.imu.accelerometer[axis];
    result.imu.rpy[axis] = state.imu.rpy[axis];
    imu_valid = imu_valid && finite(state.imu.gyroscope[axis]) &&
                finite(state.imu.accelerometer[axis]) &&
                finite(state.imu.rpy[axis]);
  }
  result.imu.valid = imu_valid && valid_quaternion(state.imu.quaternion);
  for (int foot = 0; foot < 4; ++foot) {
    result.foot_force[foot] = state.footForce[foot];
    result.foot_force_valid[foot] = true;
    result.foot_force_est[foot] = state.footForceEst[foot];
    result.foot_force_est_valid[foot] = true;
  }
  result.capability.has_motor_position = true;
  result.capability.has_motor_velocity = true;
  result.capability.has_motor_torque = true;
  result.capability.has_motor_mode = true;
  result.capability.has_motor_temperature = true;
  result.capability.has_imu_quaternion = true;
  result.capability.has_imu_gyro = true;
  result.capability.has_imu_acc = true;
  result.capability.has_imu_rpy = true;
  result.capability.has_foot_force = true;
  result.capability.has_foot_force_est = true;
  result.tick = state.tick;
  result.timestamp_sec = static_cast<double>(receive_monotonic_ns) * 1.0e-9;
  return result;
}

}  // namespace unitree
}  // namespace a1_base
