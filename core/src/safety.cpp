#include "a1_base/safety.hpp"

#include "a1_base/constants.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace a1_base {
namespace {

bool finite_joint_vector(const JointVector& q) {
  for (int i = 0; i < constants::kJointCount; ++i) {
    if (!std::isfinite(q.values[i])) {
      return false;
    }
  }
  return true;
}

ValidationResult range_check(double value,
                             double min_value,
                             double max_value,
                             double tolerance,
                             const char* name) {
  if (!std::isfinite(value)) {
    std::ostringstream out;
    out << name << " is not finite";
    return ValidationResult(false, out.str());
  }
  if (value < min_value - tolerance || value > max_value + tolerance) {
    std::ostringstream out;
    out << name << " out of range: " << value << " not in ["
        << min_value << ", " << max_value << "] with tolerance " << tolerance;
    return ValidationResult(false, out.str());
  }
  return ValidationResult();
}

}  // namespace

ValidationResult validate_joint_limits(const Vec3& q_leg, double tolerance_rad) {
  ValidationResult result = range_check(q_leg.x, constants::kHipMin, constants::kHipMax,
                                        tolerance_rad, "hip");
  if (!result.ok) {
    return result;
  }
  result = range_check(q_leg.y, constants::kThighMin, constants::kThighMax,
                       tolerance_rad, "thigh");
  if (!result.ok) {
    return result;
  }
  return range_check(q_leg.z, constants::kCalfMin, constants::kCalfMax,
                     tolerance_rad, "calf");
}

ValidationResult validate_joint_limits(const JointVector& q, double tolerance_rad) {
  for (int leg = 0; leg < constants::kLegCount; ++leg) {
    const ValidationResult result = validate_joint_limits(q.leg(static_cast<LegId>(leg)),
                                                          tolerance_rad);
    if (!result.ok) {
      return result;
    }
  }
  return ValidationResult();
}

ValidationResult validate_joint_trajectory_steps(const std::vector<JointVector>& trajectory,
                                                 double max_step_delta_rad) {
  if (!std::isfinite(max_step_delta_rad) || max_step_delta_rad <= 0.0) {
    return ValidationResult(false, "max step delta must be finite and positive");
  }
  if (trajectory.empty()) {
    return ValidationResult(false, "trajectory is empty");
  }
  for (std::size_t i = 0; i < trajectory.size(); ++i) {
    if (!finite_joint_vector(trajectory[i])) {
      return ValidationResult(false, "trajectory contains non-finite value");
    }
  }
  for (std::size_t i = 1; i < trajectory.size(); ++i) {
    for (int joint = 0; joint < constants::kJointCount; ++joint) {
      const double delta = std::fabs(trajectory[i].values[joint] -
                                     trajectory[i - 1].values[joint]);
      if (delta > max_step_delta_rad) {
        std::ostringstream out;
        out << "joint " << joint << " step delta " << delta
            << " exceeds " << max_step_delta_rad;
        return ValidationResult(false, out.str());
      }
    }
  }
  return ValidationResult();
}

ValidationResult validate_joint_total_delta(const JointVector& start,
                                            const JointVector& goal,
                                            double max_total_delta_rad) {
  if (!finite_joint_vector(start) || !finite_joint_vector(goal)) {
    return ValidationResult(false, "start or goal contains non-finite value");
  }
  for (int joint = 0; joint < constants::kJointCount; ++joint) {
    const double delta = std::fabs(goal.values[joint] - start.values[joint]);
    if (delta > max_total_delta_rad) {
      std::ostringstream out;
      out << "joint " << joint << " total delta " << delta
          << " exceeds " << max_total_delta_rad;
      return ValidationResult(false, out.str());
    }
  }
  return ValidationResult();
}

double leg_jacobian_determinant(LegId leg, const Vec3& q_leg) {
  const double l1 = constants::kAbadLinkLength * constants::side_sign(leg);
  const double l2 = -constants::kHipLinkLength;
  const double l3 = -constants::kKneeLinkLength;

  const double s1 = std::sin(q_leg.x);
  const double s2 = std::sin(q_leg.y);
  const double s3 = std::sin(q_leg.z);
  const double c1 = std::cos(q_leg.x);
  const double c2 = std::cos(q_leg.y);
  const double c3 = std::cos(q_leg.z);

  const double c23 = c2 * c3 - s2 * s3;
  const double s23 = s2 * c3 + c2 * s3;

  const double j00 = 0.0;
  const double j01 = l3 * c23 + l2 * c2;
  const double j02 = l3 * c23;

  const double j10 = -l3 * c1 * c23 - l2 * c1 * c2 - l1 * s1;
  const double j11 = l3 * s1 * s23 + l2 * s1 * s2;
  const double j12 = l3 * s1 * s23;

  const double j20 = -l3 * s1 * c23 - l2 * c2 * s1 + l1 * c1;
  const double j21 = -l3 * c1 * s23 - l2 * c1 * s2;
  const double j22 = -l3 * c1 * s23;

  return j00 * (j11 * j22 - j12 * j21)
       - j01 * (j10 * j22 - j12 * j20)
       + j02 * (j10 * j21 - j11 * j20);
}

ValidationResult validate_leg_singularity(LegId leg,
                                          const Vec3& q_leg,
                                          double min_abs_det) {
  if (!std::isfinite(min_abs_det) || min_abs_det <= 0.0) {
    return ValidationResult(false, "minimum determinant threshold must be finite and positive");
  }
  if (!std::isfinite(q_leg.x) || !std::isfinite(q_leg.y) || !std::isfinite(q_leg.z)) {
    return ValidationResult(false, "joint vector contains non-finite value");
  }

  const double det = leg_jacobian_determinant(leg, q_leg);
  if (!std::isfinite(det)) {
    return ValidationResult(false, "Jacobian determinant is not finite");
  }
  if (std::fabs(det) < min_abs_det) {
    std::ostringstream out;
    out << "leg " << leg_index(leg)
        << " abs(detJ) " << std::fabs(det)
        << " below threshold " << min_abs_det;
    return ValidationResult(false, out.str());
  }
  return ValidationResult();
}

ValidationResult validate_robot_singularity(const JointVector& q,
                                            double min_abs_det) {
  for (int leg = 0; leg < constants::kLegCount; ++leg) {
    const LegId leg_id = static_cast<LegId>(leg);
    const ValidationResult result = validate_leg_singularity(leg_id, q.leg(leg_id),
                                                             min_abs_det);
    if (!result.ok) {
      return result;
    }
  }
  return ValidationResult();
}

ValidationResult validate_trajectory_singularity(const std::vector<JointVector>& trajectory,
                                                 double min_abs_det) {
  if (trajectory.empty()) {
    return ValidationResult(false, "trajectory is empty");
  }
  for (std::size_t i = 0; i < trajectory.size(); ++i) {
    const ValidationResult result = validate_robot_singularity(trajectory[i], min_abs_det);
    if (!result.ok) {
      std::ostringstream out;
      out << "trajectory point " << i << " failed singularity check: "
          << result.reason;
      return ValidationResult(false, out.str());
    }
  }
  return ValidationResult();
}

}  // namespace a1_base
