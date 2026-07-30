#include "a1_base/constants.hpp"
#include "a1_base/kinematics.hpp"
#include "a1_base/safety.hpp"
#include "a1_base/trajectory.hpp"
#include "a1_base/types.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>

namespace {

double max_abs_delta(const a1_base::JointVector& a, const a1_base::JointVector& b) {
  double max_delta = 0.0;
  for (int i = 0; i < a1_base::constants::kJointCount; ++i) {
    max_delta = std::max(max_delta, std::fabs(a.values[i] - b.values[i]));
  }
  return max_delta;
}

void print_joint_vector(const a1_base::JointVector& q) {
  std::cout << std::fixed << std::setprecision(6);
  for (int i = 0; i < a1_base::constants::kJointCount; ++i) {
    if (i != 0) {
      std::cout << " ";
    }
    std::cout << q.values[i];
  }
  std::cout << "\n";
}

}  // namespace

int main() {
  using namespace a1_base;

  JointVector start;
  for (int i = 0; i < constants::kLegCount; ++i) {
    start.set_leg(static_cast<LegId>(i), Vec3(0.0, 1.0, -2.0));
  }
  JointVector goal;
  if (!solve_robot_ik_with_limits(constants::normal_stand_feet(), goal, 1e-9)) {
    std::cerr << "normal stand IK failed or exceeded official command limits\n";
    return 1;
  }

  const int steps = 20;
  const std::vector<JointVector> trajectory = interpolate_joint_trajectory(start, goal, steps);
  for (std::size_t i = 0; i < trajectory.size(); ++i) {
    const ValidationResult limits = validate_joint_limits(trajectory[i], 1e-9);
    if (!limits.ok) {
      std::cerr << "trajectory point " << i << " limits failed: " << limits.reason << "\n";
      return 1;
    }
  }

  std::cout << "A1 offline IK stand plan\n";
  std::cout << "start_q is a legal crouch reference, not the mathematical all-zero pose\n";
  std::cout << "steps " << steps << "\n";
  std::cout << "points " << trajectory.size() << "\n";
  std::cout << "max_total_delta " << std::fixed << std::setprecision(6)
            << max_abs_delta(start, goal) << "\n";
  std::cout << "first ";
  print_joint_vector(trajectory.front());
  std::cout << "final ";
  print_joint_vector(trajectory.back());

  return 0;
}
