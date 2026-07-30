#pragma once

#include "unitree_legged_sdk/comm.h"

#include <array>
#include <cstdint>
#include <string>

namespace a1_base {
namespace unitree {
const std::array<const char*, 12>& unitree_joint_names();
const std::array<const char*, 12>& pace_joint_names();
const std::array<int, 12>& pace_to_unitree_motor_indices();
bool validate_low_state(const UNITREE_LEGGED_SDK::LowState& state, std::string& reason);
bool check_low_state_tick_freshness(std::uint32_t tick, bool initialized,
                                    std::uint32_t& last_tick, int& stale_tick_count,
                                    int max_stale_ticks, std::string& reason);
void write_damping_command(UNITREE_LEGGED_SDK::LowCmd& command, float kd);
}  // namespace unitree
}  // namespace a1_base
