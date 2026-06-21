#include "a1_base_sdk/sensor_snapshot.hpp"

#include "a1_base/constants.hpp"
#include "a1_base/kinematics.hpp"

namespace a1_base_sdk {

SensorSnapshot build_sensor_snapshot_from_low_state(const a1_base::A1LowState& low_state) {
  SensorSnapshot snapshot;
  snapshot.low_state = low_state;
  snapshot.sequence = low_state.tick;
  snapshot.timestamp_sec = low_state.timestamp_sec;
  snapshot.has_a1_low_state = low_state.capability.has_motor_position;

  a1_base::JointVector q;
  bool all_motor_positions_valid = low_state.capability.has_motor_position;
  for (int i = 0; i < a1_base::constants::kJointCount; ++i) {
    q.values[i] = low_state.motor[i].q;
    all_motor_positions_valid = all_motor_positions_valid && low_state.motor[i].valid;
  }
  if (all_motor_positions_valid) {
    snapshot.feet_body = a1_base::solve_robot_fk(q);
    snapshot.has_feet_body = true;
  }

  bool any_foot_force = false;
  for (int i = 0; i < 4; ++i) {
    snapshot.foot_force[static_cast<std::size_t>(i)] = low_state.foot_force[i];
    snapshot.foot_force_valid[static_cast<std::size_t>(i)] = low_state.foot_force_valid[i];
    any_foot_force = any_foot_force || low_state.foot_force_valid[i];
  }
  snapshot.has_foot_force = any_foot_force;
  snapshot.valid = all_motor_positions_valid;
  snapshot.ready_for_control = snapshot.valid && snapshot.has_feet_body;

  return snapshot;
}

SensorSnapshot make_mock_sensor_snapshot() {
  a1_base::A1LowState low_state;
  a1_base::JointVector q;
  a1_base::solve_robot_ik_with_limits(a1_base::constants::normal_stand_feet(), q, 1e-9);
  for (int i = 0; i < a1_base::constants::kJointCount; ++i) {
    low_state.motor[i].q = q.values[i];
    low_state.motor[i].dq = 0.0;
    low_state.motor[i].tau_est = 0.0;
    low_state.motor[i].temperature = 35.0;
    low_state.motor[i].mode = 10;
    low_state.motor[i].valid = true;
  }
  low_state.imu.valid = true;
  low_state.capability.has_motor_position = true;
  low_state.capability.has_motor_velocity = true;
  low_state.capability.has_motor_torque = true;
  low_state.capability.has_imu_quaternion = true;
  low_state.capability.has_imu_gyro = true;
  low_state.capability.has_imu_acc = true;
  low_state.capability.has_imu_rpy = true;
  low_state.capability.has_motor_mode = true;
  low_state.capability.has_motor_temperature = true;
  low_state.capability.has_foot_force = true;
  low_state.tick = 1;
  low_state.timestamp_sec = 0.002;
  for (int i = 0; i < 4; ++i) {
    low_state.foot_force[i] = 20.0;
    low_state.foot_force_valid[i] = true;
  }

  return build_sensor_snapshot_from_low_state(low_state);
}

}  // namespace a1_base_sdk
