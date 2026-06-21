#include "a1_base/trajectory.hpp"

#include "a1_base/constants.hpp"

#include <algorithm>

namespace a1_base {

std::vector<JointVector> interpolate_joint_trajectory(const JointVector& start,
                                                      const JointVector& goal,
                                                      int steps) {
  const int safe_steps = std::max(1, steps);
  std::vector<JointVector> trajectory;
  trajectory.reserve(static_cast<std::size_t>(safe_steps + 1));

  for (int i = 0; i <= safe_steps; ++i) {
    const double ratio = static_cast<double>(i) / static_cast<double>(safe_steps);
    JointVector point;
    for (int j = 0; j < constants::kJointCount; ++j) {
      point.values[j] = start.values[j] + ratio * (goal.values[j] - start.values[j]);
    }
    trajectory.push_back(point);
  }

  return trajectory;
}

}  // namespace a1_base
