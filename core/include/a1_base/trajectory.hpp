#pragma once

#include "a1_base/types.hpp"

#include <vector>

namespace a1_base {

std::vector<JointVector> interpolate_joint_trajectory(const JointVector& start,
                                                      const JointVector& goal,
                                                      int steps);

}  // namespace a1_base
