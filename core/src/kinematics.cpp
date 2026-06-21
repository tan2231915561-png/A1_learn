#include "a1_base/kinematics.hpp"

#include "a1_base/constants.hpp"
#include "a1_base/safety.hpp"

#include <algorithm>
#include <cmath>

namespace a1_base {
namespace {

bool finite_vec(const Vec3& value) {
  return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
}

double clamp_unit(double value) {
  return std::max(-1.0, std::min(1.0, value));
}

}  // namespace

Vec3 foot_position_in_hip_frame(LegId leg, const Vec3& q) {
  const double l1 = constants::side_sign(leg) * constants::kAbadLinkLength;
  const double l2 = -constants::kHipLinkLength;
  const double l3 = -constants::kKneeLinkLength;

  const double s1 = std::sin(q.x);
  const double s2 = std::sin(q.y);
  const double s3 = std::sin(q.z);
  const double c1 = std::cos(q.x);
  const double c2 = std::cos(q.y);
  const double c3 = std::cos(q.z);

  const double c23 = c2 * c3 - s2 * s3;
  const double s23 = s2 * c3 + c2 * s3;

  return Vec3(l3 * s23 + l2 * s2,
              -l3 * s1 * c23 + l1 * c1 - l2 * c2 * s1,
              l3 * c1 * c23 + l1 * s1 + l2 * c1 * c2);
}

Vec3 foot_position_in_body_frame(LegId leg, const Vec3& q) {
  return constants::hip_position_in_body(leg) + foot_position_in_hip_frame(leg, q);
}

FeetPosition solve_robot_fk(const JointVector& q) {
  FeetPosition feet;
  for (int leg = 0; leg < constants::kLegCount; ++leg) {
    const LegId leg_id = static_cast<LegId>(leg);
    feet[leg_id] = foot_position_in_body_frame(leg_id, q.leg(leg_id));
  }
  return feet;
}

bool solve_leg_ik_in_hip_frame(LegId leg, const Vec3& foot_hip, Vec3& q_out) {
  if (!finite_vec(foot_hip)) {
    return false;
  }

  const double px = foot_hip.x;
  const double py = foot_hip.y;
  const double pz = foot_hip.z;
  const double b2y = constants::kAbadLinkLength * constants::side_sign(leg);
  const double b3z = -constants::kHipLinkLength;
  const double b4z = -constants::kKneeLinkLength;
  const double a = constants::kAbadLinkLength;

  const double c2 = px * px + py * py + pz * pz;
  const double shoulder_distance2 = c2 - a * a;
  if (shoulder_distance2 < -1e-12) {
    return false;
  }

  const double b = std::sqrt(std::max(0.0, shoulder_distance2));
  const double min_reach = std::fabs(std::fabs(b3z) - std::fabs(b4z));
  const double max_reach = std::fabs(b3z) + std::fabs(b4z);
  if (b < min_reach - 1e-9 || b > max_reach + 1e-9) {
    return false;
  }

  const double lateral_plane = py * py + pz * pz - b2y * b2y;
  if (lateral_plane < -1e-12) {
    return false;
  }

  const double l = std::sqrt(std::max(0.0, lateral_plane));
  const double q1 = std::atan2(pz * b2y + py * l, py * b2y - pz * l);

  const double temp = clamp_unit((b3z * b3z + b4z * b4z - b * b) /
                                 (2.0 * std::fabs(b3z * b4z)));
  const double q3 = -(constants::kPi - std::acos(temp));

  const double a1 = py * std::sin(q1) - pz * std::cos(q1);
  const double a2 = px;
  const double m1 = b4z * std::sin(q3);
  const double m2 = b3z + b4z * std::cos(q3);
  const double q2 = std::atan2(m1 * a1 + m2 * a2, m1 * a2 - m2 * a1);

  q_out = Vec3(q1, q2, q3);
  return finite_vec(q_out);
}

bool solve_leg_ik_in_body_frame(LegId leg, const Vec3& foot_body, Vec3& q_out) {
  return solve_leg_ik_in_hip_frame(leg, foot_body - constants::hip_position_in_body(leg), q_out);
}

bool solve_robot_ik(const FeetPosition& feet_body, JointVector& q_out) {
  JointVector result;
  for (int leg = 0; leg < constants::kLegCount; ++leg) {
    const LegId leg_id = static_cast<LegId>(leg);
    Vec3 q_leg;
    if (!solve_leg_ik_in_body_frame(leg_id, feet_body[leg_id], q_leg)) {
      return false;
    }
    result.set_leg(leg_id, q_leg);
  }
  q_out = result;
  return true;
}

bool solve_robot_ik_with_limits(const FeetPosition& feet_body,
                                JointVector& q_out,
                                double tolerance_rad) {
  JointVector result;
  if (!solve_robot_ik(feet_body, result)) {
    return false;
  }
  if (!validate_joint_limits(result, tolerance_rad).ok) {
    return false;
  }
  q_out = result;
  return true;
}

}  // namespace a1_base
