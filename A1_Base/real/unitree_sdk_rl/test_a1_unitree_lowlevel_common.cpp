#include "a1_unitree_lowlevel_common.hpp"

#include "a1_base/command.hpp"

#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace {

using UNITREE_LEGGED_SDK::LowCmd;
using UNITREE_LEGGED_SDK::LowState;

bool expect(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL: " << message << "\n";
    return false;
  }
  return true;
}

bool near(double lhs, double rhs) {
  return std::abs(lhs - rhs) <= 1.0e-6;
}

struct FakeSafety {
  std::vector<std::string> calls;

  void PositionLimit(LowCmd& command) {
    calls.push_back("PositionLimit");
    command.motorCmd[0].q += 0.25f;
    command.motorCmd[12].Kd = 1.0f;
  }

  void PowerProtect(LowCmd& command, LowState&, int factor) {
    calls.push_back("PowerProtect:" + std::to_string(factor));
    command.motorCmd[1].q -= 0.5f;
    command.motorCmd[13].tau = -1.0f;
  }
};

bool test_joint_contract() {
  const std::array<int, 12>& pace_to_motor =
      a1_base::unitree::pace_to_unitree_motor_indices();
  const std::array<int, 12>& motor_to_pace =
      a1_base::unitree::unitree_motor_to_pace_indices();
  const std::array<int, 12> expected = {{3, 0, 9, 6, 4, 1, 10, 7, 5, 2, 11, 8}};
  if (!expect(pace_to_motor == expected, "PACE to Unitree mapping changed")) {
    return false;
  }
  for (int pace = 0; pace < 12; ++pace) {
    const int motor = pace_to_motor[pace];
    if (!expect(motor >= 0 && motor < 12, "mapping index outside motor range") ||
        !expect(motor_to_pace[motor] == pace, "mapping is not bijective")) {
      return false;
    }
  }
  return true;
}

bool test_low_state_conversion() {
  LowState sdk = {};
  for (int motor = 0; motor < 12; ++motor) {
    sdk.motorState[motor].mode = static_cast<std::uint8_t>(10 + motor);
    sdk.motorState[motor].q = static_cast<float>(0.1 * motor);
    sdk.motorState[motor].dq = static_cast<float>(-0.2 * motor);
    sdk.motorState[motor].tauEst = static_cast<float>(0.3 * motor);
    sdk.motorState[motor].temperature = static_cast<std::int8_t>(30 + motor);
  }
  sdk.imu.quaternion[0] = 1.0f;
  for (int axis = 0; axis < 3; ++axis) {
    sdk.imu.gyroscope[axis] = static_cast<float>(axis + 1);
    sdk.imu.accelerometer[axis] = static_cast<float>(axis + 4);
    sdk.imu.rpy[axis] = static_cast<float>(axis + 7);
  }
  for (int foot = 0; foot < 4; ++foot) {
    sdk.footForce[foot] = static_cast<std::int16_t>(100 + foot);
    sdk.footForceEst[foot] = static_cast<std::int16_t>(200 + foot);
  }
  sdk.tick = 123456u;

  std::string reason;
  if (!expect(a1_base::unitree::validate_low_state(sdk, reason),
              "valid LowState was rejected")) {
    return false;
  }
  const a1_base::A1LowState core =
      a1_base::unitree::to_core_low_state(sdk, 9876543210ull);
  for (int motor = 0; motor < 12; ++motor) {
    if (!expect(near(core.motor[motor].q, sdk.motorState[motor].q),
                "motor q conversion mismatch") ||
        !expect(near(core.motor[motor].dq, sdk.motorState[motor].dq),
                "motor dq conversion mismatch") ||
        !expect(near(core.motor[motor].tau_est, sdk.motorState[motor].tauEst),
                "motor torque conversion mismatch") ||
        !expect(core.motor[motor].temperature == 30 + motor,
                "motor temperature conversion mismatch") ||
        !expect(core.motor[motor].mode == 10 + motor,
                "motor mode conversion mismatch") ||
        !expect(core.motor[motor].valid, "finite motor was not marked valid")) {
      return false;
    }
  }
  if (!expect(core.tick == sdk.tick, "LowState tick conversion mismatch") ||
      !expect(near(core.timestamp_sec, 9.876543210),
              "receive timestamp conversion mismatch") ||
      !expect(core.imu.valid, "finite IMU was not marked valid") ||
      !expect(core.capability.has_motor_position &&
                  core.capability.has_motor_velocity &&
                  core.capability.has_motor_torque &&
                  core.capability.has_motor_mode &&
                  core.capability.has_motor_temperature &&
                  core.capability.has_imu_quaternion &&
                  core.capability.has_imu_gyro &&
                  core.capability.has_imu_acc &&
                  core.capability.has_imu_rpy &&
                  core.capability.has_foot_force &&
                  core.capability.has_foot_force_est,
              "Unitree LowState capability contract is incomplete")) {
    return false;
  }

  sdk.motorState[10].q = std::numeric_limits<float>::quiet_NaN();
  reason.clear();
  if (!expect(!a1_base::unitree::validate_low_state(sdk, reason),
              "non-finite LowState was accepted") ||
      !expect(reason.find("RL_thigh") != std::string::npos,
              "LowState failure did not identify the Unitree joint")) {
    return false;
  }
  sdk.motorState[10].q = 1.0f;
  sdk.motorState[2].tauEst = std::numeric_limits<float>::quiet_NaN();
  reason.clear();
  if (!expect(!a1_base::unitree::validate_low_state(sdk, reason),
              "non-finite torque estimate was accepted")) {
    return false;
  }
  sdk.motorState[2].tauEst = 0.0f;
  sdk.imu.accelerometer[1] = std::numeric_limits<float>::quiet_NaN();
  reason.clear();
  if (!expect(!a1_base::unitree::validate_low_state(sdk, reason),
              "non-finite accelerometer was accepted")) {
    return false;
  }
  sdk.imu.accelerometer[1] = 0.0f;
  sdk.imu.quaternion[0] = 0.1f;
  const a1_base::A1LowState invalid_core =
      a1_base::unitree::to_core_low_state(sdk, 1);
  return expect(!invalid_core.imu.valid,
                "invalid quaternion norm was marked valid in core state");
}

bool test_low_state_tick_freshness() {
  std::uint32_t last_tick = 0;
  int stale_tick_count = 0;
  std::string reason;
  if (!expect(a1_base::unitree::check_low_state_tick_freshness(
                  123u, false, last_tick, stale_tick_count, 100, reason),
              "initial LowState tick was rejected") ||
      !expect(last_tick == 123u && stale_tick_count == 0,
              "initial LowState tick state mismatch")) {
    return false;
  }
  for (int repeat = 0; repeat < 100; ++repeat) {
    reason.clear();
    if (!expect(a1_base::unitree::check_low_state_tick_freshness(
                    123u, true, last_tick, stale_tick_count, 100, reason),
                "LowState tick faulted before the frozen threshold")) {
      return false;
    }
  }
  reason.clear();
  if (!expect(!a1_base::unitree::check_low_state_tick_freshness(
                  123u, true, last_tick, stale_tick_count, 100, reason),
              "LowState tick did not fault after the frozen threshold") ||
      !expect(reason == "LowState tick stale",
              "LowState tick fault reason changed")) {
    return false;
  }
  reason.clear();
  if (!expect(a1_base::unitree::check_low_state_tick_freshness(
                  124u, true, last_tick, stale_tick_count, 100, reason),
              "fresh LowState tick was rejected") ||
      !expect(last_tick == 124u && stale_tick_count == 0,
              "fresh LowState tick did not reset stale state")) {
    return false;
  }

  last_tick = 200u;
  stale_tick_count = 0;
  for (const std::uint32_t tick : {199u, 200u}) {
    reason.clear();
    if (!expect(a1_base::unitree::check_low_state_tick_freshness(
                    tick, true, last_tick, stale_tick_count, 2, reason),
                "out-of-order tick faulted before threshold")) {
      return false;
    }
  }
  reason.clear();
  if (!expect(!a1_base::unitree::check_low_state_tick_freshness(
                  199u, true, last_tick, stale_tick_count, 2, reason),
              "alternating old packets bypassed stale detection") ||
      !expect(last_tick == 200u,
              "out-of-order packet replaced the last fresh tick")) {
    return false;
  }

  last_tick = std::numeric_limits<std::uint32_t>::max();
  stale_tick_count = 5;
  reason.clear();
  return expect(a1_base::unitree::check_low_state_tick_freshness(
                    0u, true, last_tick, stale_tick_count, 100, reason),
                "valid uint32 tick wrap was rejected") &&
         expect(last_tick == 0u && stale_tick_count == 0,
                "valid uint32 tick wrap did not reset stale state");
}

bool test_command_conversion_and_damping() {
  LowCmd sdk = {};
  a1_base::unitree::write_damping_command(sdk, 4.0f);
  for (int motor = 0; motor < 20; ++motor) {
    if (!expect(sdk.motorCmd[motor].mode == 0x0A, "damping mode mismatch") ||
        !expect(sdk.motorCmd[motor].q ==
                    static_cast<float>(UNITREE_LEGGED_SDK::PosStopF),
                "damping q sentinel mismatch") ||
        !expect(sdk.motorCmd[motor].dq ==
                    static_cast<float>(UNITREE_LEGGED_SDK::VelStopF),
                "damping dq sentinel mismatch") ||
        !expect(sdk.motorCmd[motor].Kp == 0.0f &&
                    sdk.motorCmd[motor].Kd == 4.0f &&
                    sdk.motorCmd[motor].tau == 0.0f,
                "damping gains mismatch")) {
      return false;
    }
  }
  const a1_base::A1LowCmd damping_round_trip =
      a1_base::unitree::to_core_command(
          sdk, a1_base::PaceCommandMode::Damping);
  for (int motor = 0; motor < 12; ++motor) {
    if (!expect(damping_round_trip.motor[motor].enabled,
                "damping round-trip disabled an A1 motor") ||
        !expect(damping_round_trip.motor[motor].q_des ==
                    static_cast<float>(UNITREE_LEGGED_SDK::PosStopF),
                "damping round-trip lost q sentinel") ||
        !expect(damping_round_trip.motor[motor].dq_des ==
                    static_cast<float>(UNITREE_LEGGED_SDK::VelStopF),
                "damping round-trip lost dq sentinel") ||
        !expect(damping_round_trip.motor[motor].kp == 0.0 &&
                    damping_round_trip.motor[motor].kd == 4.0 &&
                    damping_round_trip.motor[motor].tau_ff == 0.0,
                "damping round-trip gain mismatch")) {
      return false;
    }
  }

  a1_base::unitree::write_damping_command(sdk, 0.0f);
  for (int motor = 0; motor < 20; ++motor) {
    if (!expect(sdk.motorCmd[motor].mode == 0x0A,
                "zero-gain feedback mode mismatch") ||
        !expect(sdk.motorCmd[motor].q ==
                    static_cast<float>(UNITREE_LEGGED_SDK::PosStopF),
                "zero-gain feedback q sentinel mismatch") ||
        !expect(sdk.motorCmd[motor].dq ==
                    static_cast<float>(UNITREE_LEGGED_SDK::VelStopF),
                "zero-gain feedback dq sentinel mismatch") ||
        !expect(sdk.motorCmd[motor].Kp == 0.0f &&
                    sdk.motorCmd[motor].Kd == 0.0f &&
                    sdk.motorCmd[motor].tau == 0.0f,
                "zero-gain feedback frame has nonzero motor command")) {
      return false;
    }
  }

  a1_base::JointVector target;
  for (int motor = 0; motor < 12; ++motor) {
    target.values[motor] = 0.01 * (motor + 1);
  }
  const a1_base::A1LowCmd core =
      a1_base::make_position_command(target, 25.0, 0.5);
  a1_base::unitree::write_core_command(
      core, a1_base::PaceCommandMode::Position, sdk);
  for (int motor = 0; motor < 12; ++motor) {
    if (!expect(near(sdk.motorCmd[motor].q, target.values[motor]),
                "position target conversion mismatch") ||
        !expect(sdk.motorCmd[motor].Kp == 25.0f &&
                    sdk.motorCmd[motor].Kd == 0.5f,
                "position gain conversion mismatch")) {
      return false;
    }
  }
  for (int motor = 12; motor < 20; ++motor) {
    if (!expect(sdk.motorCmd[motor].q ==
                    static_cast<float>(UNITREE_LEGGED_SDK::PosStopF),
                "non-A1 motor slot was enabled")) {
      return false;
    }
  }
  const a1_base::A1LowCmd round_trip =
      a1_base::unitree::to_core_command(
          sdk, a1_base::PaceCommandMode::Position);
  for (int motor = 0; motor < 12; ++motor) {
    if (!expect(near(round_trip.motor[motor].q_des, core.motor[motor].q_des),
                "position command round-trip mismatch")) {
      return false;
    }
  }
  return true;
}

bool test_protection_order() {
  a1_base::JointVector target;
  for (int motor = 0; motor < 12; ++motor) {
    target.values[motor] = 0.02 * motor;
  }
  a1_base::PaceCyclePlan plan;
  plan.transaction_id = 42;
  plan.command_mode = a1_base::PaceCommandMode::Position;
  plan.command_requested = true;
  plan.command = a1_base::make_position_command(target, 25.0, 0.5);
  LowCmd sdk_command = {};
  LowState sdk_state = {};
  FakeSafety safety;
  const a1_base::PaceProtectionResult result =
      a1_base::unitree::apply_protection(
          safety, sdk_command, sdk_state, plan, 1, 1234);

  return expect(safety.calls.size() == 2, "protection call count mismatch") &&
         expect(safety.calls[0] == "PositionLimit",
                "PositionLimit was not first") &&
         expect(safety.calls[1] == "PowerProtect:1",
                "PowerProtect was not second") &&
         expect(result.transaction_id == 42,
                "protection transaction mismatch") &&
         expect(result.pre_send_monotonic_ns == 1234,
                "protection timestamp mismatch") &&
         expect(result.protection_sequence ==
                    a1_base::PaceProtectionSequence::PositionLimitThenPowerProtect,
                "protection sequence evidence mismatch") &&
         expect(result.position_limit_changed_outside_a1,
                "outside-A1 PositionLimit mutation was not detected") &&
         expect(result.power_protect_changed_outside_a1,
                "outside-A1 PowerProtect mutation was not detected") &&
         expect(!near(result.sdk_requested_command.motor[0].q_des,
                      result.post_position_limit_command.motor[0].q_des),
                "PositionLimit A1 mutation was not captured") &&
         expect(!near(result.post_position_limit_command.motor[1].q_des,
                      result.post_power_protect_command.motor[1].q_des),
                "PowerProtect A1 mutation was not captured");
}

bool test_damping_protection_bypass() {
  a1_base::PaceCyclePlan plan;
  plan.transaction_id = 43;
  plan.command_mode = a1_base::PaceCommandMode::Damping;
  plan.command_requested = true;
  for (int motor = 0; motor < 12; ++motor) {
    plan.command.motor[motor].enabled = true;
    plan.command.motor[motor].q_des =
        static_cast<float>(UNITREE_LEGGED_SDK::PosStopF);
    plan.command.motor[motor].dq_des =
        static_cast<float>(UNITREE_LEGGED_SDK::VelStopF);
    plan.command.motor[motor].kp = 0.0;
    plan.command.motor[motor].kd = 4.0;
    plan.command.motor[motor].tau_ff = 0.0;
  }
  LowCmd sdk_command = {};
  LowState sdk_state = {};
  FakeSafety safety;
  const a1_base::PaceProtectionResult result =
      a1_base::unitree::apply_protection(
          safety, sdk_command, sdk_state, plan, 1, 5678);
  if (!expect(safety.calls.empty(),
              "damping unexpectedly invoked position protection") ||
      !expect(result.protection_sequence ==
                  a1_base::PaceProtectionSequence::Bypassed,
              "damping protection was not marked bypassed")) {
    return false;
  }
  for (int motor = 0; motor < 12; ++motor) {
    if (!expect(result.sdk_requested_command.motor[motor].q_des ==
                    plan.command.motor[motor].q_des &&
                    result.sdk_requested_command.motor[motor].dq_des ==
                    plan.command.motor[motor].dq_des &&
                    result.sdk_requested_command.motor[motor].kp == 0.0 &&
                    result.sdk_requested_command.motor[motor].kd == 4.0,
                "damping protection snapshot changed the command")) {
      return false;
    }
  }
  return true;
}

}  // namespace

int main() {
  if (!test_joint_contract() || !test_low_state_conversion() ||
      !test_low_state_tick_freshness() ||
      !test_command_conversion_and_damping() || !test_protection_order() ||
      !test_damping_protection_bypass()) {
    return 1;
  }
  std::cout << "PASS a1_unitree_lowlevel_common\n";
  return 0;
}
