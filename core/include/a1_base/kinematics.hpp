#pragma once

#include "a1_base/types.hpp"

namespace a1_base {

Vec3 foot_position_in_hip_frame(LegId leg, const Vec3& q);
Vec3 foot_position_in_body_frame(LegId leg, const Vec3& q);
FeetPosition solve_robot_fk(const JointVector& q);

bool solve_leg_ik_in_hip_frame(LegId leg, const Vec3& foot_hip, Vec3& q_out);
bool solve_leg_ik_in_body_frame(LegId leg, const Vec3& foot_body, Vec3& q_out);
bool solve_robot_ik(const FeetPosition& feet_body, JointVector& q_out);
bool solve_robot_ik_with_limits(const FeetPosition& feet_body,
                                JointVector& q_out,
                                double tolerance_rad);

}  // namespace a1_base
