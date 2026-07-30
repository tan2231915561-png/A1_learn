#pragma once

#include "a1_unitree_lowstate.hpp"

#include "unitree_legged_sdk/comm.h"

#include <cstdint>

namespace a1_base {
namespace unitree {

void write_damping_command(UNITREE_LEGGED_SDK::LowCmd& command, float kd);
void write_core_command(const A1LowCmd& source,
                        PaceCommandMode mode,
                        UNITREE_LEGGED_SDK::LowCmd& destination);
A1LowCmd to_core_command(const UNITREE_LEGGED_SDK::LowCmd& source,
                         PaceCommandMode mode);
bool unitree_command_slots_changed(const UNITREE_LEGGED_SDK::LowCmd& before,
                                   const UNITREE_LEGGED_SDK::LowCmd& after,
                                   int begin,
                                   int end);

template <typename SafetyLike>
PaceProtectionResult apply_protection(
    SafetyLike& safety,
    UNITREE_LEGGED_SDK::LowCmd& sdk_command,
    UNITREE_LEGGED_SDK::LowState& sdk_state,
    const PaceCyclePlan& plan,
    int power_protect_factor,
    std::uint64_t pre_send_monotonic_ns) {
  PaceProtectionResult result;
  result.transaction_id = plan.transaction_id;
  result.pre_send_monotonic_ns = pre_send_monotonic_ns;
  write_core_command(plan.command, plan.command_mode, sdk_command);
  result.sdk_requested_command = to_core_command(sdk_command, plan.command_mode);
  result.post_position_limit_command = result.sdk_requested_command;
  result.post_power_protect_command = result.sdk_requested_command;

  if (!plan.command_requested || plan.command_mode != PaceCommandMode::Position ||
      power_protect_factor < 1 || power_protect_factor > 10) {
    result.protection_sequence = PaceProtectionSequence::Bypassed;
    return result;
  }

  const UNITREE_LEGGED_SDK::LowCmd before_position_limit = sdk_command;
  safety.PositionLimit(sdk_command);
  result.position_limit_changed_outside_a1 = unitree_command_slots_changed(
      before_position_limit, sdk_command, 12, 20);
  result.post_position_limit_command =
      to_core_command(sdk_command, PaceCommandMode::Position);

  const UNITREE_LEGGED_SDK::LowCmd before_power_protect = sdk_command;
  safety.PowerProtect(sdk_command, sdk_state, power_protect_factor);
  result.power_protect_changed_outside_a1 = unitree_command_slots_changed(
      before_power_protect, sdk_command, 12, 20);
  result.post_power_protect_command =
      to_core_command(sdk_command, PaceCommandMode::Position);
  result.protection_sequence =
      PaceProtectionSequence::PositionLimitThenPowerProtect;
  return result;
}

}  // namespace unitree
}  // namespace a1_base
