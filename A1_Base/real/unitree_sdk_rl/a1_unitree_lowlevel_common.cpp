#include "a1_unitree_lowlevel_common.hpp"

namespace a1_base {
namespace unitree {
namespace {

constexpr int kA1MotorCount = 12;
constexpr int kSdkMotorCount = 20;

void write_disabled_slots(UNITREE_LEGGED_SDK::LowCmd& command) {
  for (int motor = 0; motor < kSdkMotorCount; ++motor) {
    command.motorCmd[motor].mode = 0x0A;
    command.motorCmd[motor].q =
        static_cast<float>(UNITREE_LEGGED_SDK::PosStopF);
    command.motorCmd[motor].dq =
        static_cast<float>(UNITREE_LEGGED_SDK::VelStopF);
    command.motorCmd[motor].Kp = 0.0f;
    command.motorCmd[motor].Kd = 0.0f;
    command.motorCmd[motor].tau = 0.0f;
  }
}

bool motor_commands_equal(const UNITREE_LEGGED_SDK::MotorCmd& lhs,
                          const UNITREE_LEGGED_SDK::MotorCmd& rhs) {
  return lhs.mode == rhs.mode && lhs.q == rhs.q && lhs.dq == rhs.dq &&
         lhs.Kp == rhs.Kp && lhs.Kd == rhs.Kd && lhs.tau == rhs.tau;
}

}  // namespace

void write_damping_command(UNITREE_LEGGED_SDK::LowCmd& command, float kd) {
  write_disabled_slots(command);
  for (int motor = 0; motor < kSdkMotorCount; ++motor) {
    command.motorCmd[motor].Kd = kd;
  }
}

void write_core_command(const A1LowCmd& source,
                        PaceCommandMode mode,
                        UNITREE_LEGGED_SDK::LowCmd& destination) {
  write_disabled_slots(destination);
  if (mode == PaceCommandMode::Damping) {
    const float kd = static_cast<float>(source.motor[0].kd);
    for (int motor = 0; motor < kSdkMotorCount; ++motor) {
      destination.motorCmd[motor].Kd = kd;
    }
    return;
  }
  if (mode != PaceCommandMode::Position) {
    return;
  }
  for (int motor = 0; motor < kA1MotorCount; ++motor) {
    if (!source.motor[motor].enabled) {
      continue;
    }
    destination.motorCmd[motor].mode = 0x0A;
    destination.motorCmd[motor].q =
        static_cast<float>(source.motor[motor].q_des);
    destination.motorCmd[motor].dq =
        static_cast<float>(source.motor[motor].dq_des);
    destination.motorCmd[motor].Kp =
        static_cast<float>(source.motor[motor].kp);
    destination.motorCmd[motor].Kd =
        static_cast<float>(source.motor[motor].kd);
    destination.motorCmd[motor].tau =
        static_cast<float>(source.motor[motor].tau_ff);
  }
}

A1LowCmd to_core_command(const UNITREE_LEGGED_SDK::LowCmd& source,
                         PaceCommandMode mode) {
  A1LowCmd result;
  if (mode == PaceCommandMode::None) {
    return result;
  }
  for (int motor = 0; motor < kA1MotorCount; ++motor) {
    A1MotorCmd& destination = result.motor[motor];
    destination.enabled = true;
    destination.q_des = source.motorCmd[motor].q;
    destination.dq_des = source.motorCmd[motor].dq;
    destination.kp = source.motorCmd[motor].Kp;
    destination.kd = source.motorCmd[motor].Kd;
    destination.tau_ff = source.motorCmd[motor].tau;
  }
  return result;
}

bool unitree_command_slots_changed(const UNITREE_LEGGED_SDK::LowCmd& before,
                                   const UNITREE_LEGGED_SDK::LowCmd& after,
                                   int begin,
                                   int end) {
  if (begin < 0 || end < begin || end > kSdkMotorCount) {
    return true;
  }
  for (int motor = begin; motor < end; ++motor) {
    if (!motor_commands_equal(before.motorCmd[motor], after.motorCmd[motor])) {
      return true;
    }
  }
  return false;
}

}  // namespace unitree
}  // namespace a1_base
