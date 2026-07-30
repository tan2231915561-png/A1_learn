#pragma once

#include "a1_base/types.hpp"

#include <string>
#include <vector>

namespace a1_base {

struct ValidationResult {
  bool ok;
  std::string reason;

  ValidationResult() : ok(true), reason() {}
  ValidationResult(bool ok_in, const std::string& reason_in) : ok(ok_in), reason(reason_in) {}
};

ValidationResult validate_joint_limits(const Vec3& q_leg, double tolerance_rad);
ValidationResult validate_joint_limits(const JointVector& q, double tolerance_rad);
ValidationResult validate_joint_trajectory_steps(const std::vector<JointVector>& trajectory,
                                                 double max_step_delta_rad);
ValidationResult validate_joint_total_delta(const JointVector& start,
                                            const JointVector& goal,
                                            double max_total_delta_rad);
double leg_jacobian_determinant(LegId leg, const Vec3& q_leg);
ValidationResult validate_leg_singularity(LegId leg,
                                          const Vec3& q_leg,
                                          double min_abs_det);
ValidationResult validate_robot_singularity(const JointVector& q,
                                            double min_abs_det);
ValidationResult validate_trajectory_singularity(const std::vector<JointVector>& trajectory,
                                                 double min_abs_det);

}  // namespace a1_base
