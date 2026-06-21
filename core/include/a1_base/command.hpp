#pragma once

#include "a1_base/types.hpp"

namespace a1_base {

A1LowCmd make_disabled_command();
A1LowCmd make_damping_command(double kd);
A1LowCmd make_position_command(const JointVector& q_des, double kp, double kd);

}  // namespace a1_base

