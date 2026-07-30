#include "a1_dreamwaq_unitree_support.hpp"

#include "unitree_legged_sdk/quadruped.h"

#include <cmath>

namespace a1_base {
namespace unitree {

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
  static const std::array<int, 12> indices = {{3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8}};
  return indices;
}

bool validate_low_state(const UNITREE_LEGGED_SDK::LowState& state, std::string& reason) {
  for (int motor = 0; motor < 12; ++motor) {
    if (!std::isfinite(state.motorState[motor].q) || !std::isfinite(state.motorState[motor].dq) ||
        !std::isfinite(state.motorState[motor].tauEst)) {
      reason = std::string("non-finite motor state at ") + unitree_joint_names()[motor];
      return false;
    }
  }
  double norm_squared = 0.0;
  for (int axis = 0; axis < 4; ++axis) {
    if (!std::isfinite(state.imu.quaternion[axis])) { reason = "non-finite imu quaternion"; return false; }
    norm_squared += state.imu.quaternion[axis] * state.imu.quaternion[axis];
  }
  const double norm = std::sqrt(norm_squared);
  if (norm < 0.5 || norm > 1.5) { reason = "invalid imu quaternion norm"; return false; }
  for (int axis = 0; axis < 3; ++axis) {
    if (!std::isfinite(state.imu.gyroscope[axis]) || !std::isfinite(state.imu.accelerometer[axis]) ||
        !std::isfinite(state.imu.rpy[axis])) { reason = "non-finite imu gyro/acc/rpy"; return false; }
  }
  return true;
}

bool check_low_state_tick_freshness(std::uint32_t tick, bool initialized,
                                    std::uint32_t& last_tick, int& stale_tick_count,
                                    int max_stale_ticks, std::string& reason) {
  if (!initialized) { last_tick = tick; stale_tick_count = 0; return true; }
  const std::uint32_t delta = tick - last_tick;
  if (delta == 0u || delta >= 0x80000000u) ++stale_tick_count;
  else { last_tick = tick; stale_tick_count = 0; }
  if (stale_tick_count > max_stale_ticks) { reason = "LowState tick stale"; return false; }
  return true;
}

void write_damping_command(UNITREE_LEGGED_SDK::LowCmd& command, float kd) {
  for (int motor = 0; motor < 20; ++motor) {
    command.motorCmd[motor].mode = 0x0A;
    command.motorCmd[motor].q = static_cast<float>(UNITREE_LEGGED_SDK::PosStopF);
    command.motorCmd[motor].dq = static_cast<float>(UNITREE_LEGGED_SDK::VelStopF);
    command.motorCmd[motor].Kp = 0.0f;
    command.motorCmd[motor].Kd = kd;
    command.motorCmd[motor].tau = 0.0f;
  }
}

}  // namespace unitree
}  // namespace a1_base
