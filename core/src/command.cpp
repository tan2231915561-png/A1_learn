#include "a1_base/command.hpp"

#include "a1_base/constants.hpp"

namespace a1_base {

A1LowCmd make_disabled_command() {
  A1LowCmd cmd;
  for (int i = 0; i < constants::kJointCount; ++i) {
    cmd.motor[i].q_des = 0.0;
    cmd.motor[i].dq_des = 0.0;
    cmd.motor[i].kp = 0.0;
    cmd.motor[i].kd = 0.0;
    cmd.motor[i].tau_ff = 0.0;
    cmd.motor[i].enabled = false;
  }
  return cmd;
}

A1LowCmd make_damping_command(double kd) {
  A1LowCmd cmd;
  for (int i = 0; i < constants::kJointCount; ++i) {
    cmd.motor[i].q_des = 0.0;
    cmd.motor[i].dq_des = 0.0;
    cmd.motor[i].kp = 0.0;
    cmd.motor[i].kd = kd;
    cmd.motor[i].tau_ff = 0.0;
    cmd.motor[i].enabled = true;
  }
  return cmd;
}

A1LowCmd make_position_command(const JointVector& q_des, double kp, double kd) {
  A1LowCmd cmd;
  for (int i = 0; i < constants::kJointCount; ++i) {
    cmd.motor[i].q_des = q_des.values[i];
    cmd.motor[i].dq_des = 0.0;
    cmd.motor[i].kp = kp;
    cmd.motor[i].kd = kd;
    cmd.motor[i].tau_ff = 0.0;
    cmd.motor[i].enabled = true;
  }
  return cmd;
}

}  // namespace a1_base

