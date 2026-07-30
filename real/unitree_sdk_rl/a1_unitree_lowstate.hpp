#pragma once

#include "a1_base/pace_collector.hpp"

#include "unitree_legged_sdk/comm.h"

#include <array>
#include <cstdint>
#include <string>

namespace a1_base {
namespace unitree {

const std::array<const char*, 12>& unitree_joint_names();
const std::array<const char*, 12>& pace_joint_names();
const std::array<int, 12>& pace_to_unitree_motor_indices();
const std::array<int, 12>& unitree_motor_to_pace_indices();

bool validate_low_state(const UNITREE_LEGGED_SDK::LowState& state,
                        std::string& reason);
bool check_low_state_tick_freshness(std::uint32_t tick,
                                    bool initialized,
                                    std::uint32_t& last_tick,
                                    int& stale_tick_count,
                                    int max_stale_ticks,
                                    std::string& reason);
A1LowState to_core_low_state(const UNITREE_LEGGED_SDK::LowState& state,
                             std::uint64_t receive_monotonic_ns);

}  // namespace unitree
}  // namespace a1_base
