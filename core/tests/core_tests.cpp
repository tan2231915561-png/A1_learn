#include "a1_base/constants.hpp"
#include "a1_base/kinematics.hpp"
#include "a1_base/safety.hpp"
#include "a1_base/trajectory.hpp"
#include "a1_base/types.hpp"

#include <cmath>
#include <cstdlib>
#include <limits>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kEps = 1e-6;

void fail(const std::string& message) {
  std::cerr << "FAIL: " << message << std::endl;
  std::exit(1);
}

void expect_true(bool value, const std::string& message) {
  if (!value) {
    fail(message);
  }
}

void expect_near(double actual, double expected, double eps, const std::string& message) {
  if (std::fabs(actual - expected) > eps) {
    std::ostringstream out;
    out << message << " actual=" << actual << " expected=" << expected;
    fail(out.str());
  }
}

void expect_vec_near(const a1_base::Vec3& actual,
                     const a1_base::Vec3& expected,
                     double eps,
                     const std::string& message) {
  expect_near(actual.x, expected.x, eps, message + ".x");
  expect_near(actual.y, expected.y, eps, message + ".y");
  expect_near(actual.z, expected.z, eps, message + ".z");
}

a1_base::Vec3 q_leg(double hip, double thigh, double calf) {
  return a1_base::Vec3(hip, thigh, calf);
}

}  // namespace

int main() {
  using namespace a1_base;

  expect_near(constants::kLegOffsetX, 0.1805, kEps, "leg_offset_x");
  expect_near(constants::kLegOffsetY, 0.047, kEps, "leg_offset_y");
  expect_near(constants::kAbadLinkLength, 0.0838, kEps, "abad length");
  expect_near(constants::kHipLinkLength, 0.2, kEps, "hip link length");
  expect_near(constants::kKneeLinkLength, 0.2, kEps, "knee link length");

  expect_true(joint_index(LegId::FR, JointId::Hip) == 0, "FR hip index");
  expect_true(joint_index(LegId::FR, JointId::Thigh) == 1, "FR thigh index");
  expect_true(joint_index(LegId::FR, JointId::Calf) == 2, "FR calf index");
  expect_true(joint_index(LegId::FL, JointId::Hip) == 3, "FL hip index");
  expect_true(joint_index(LegId::RR, JointId::Hip) == 6, "RR hip index");
  expect_true(joint_index(LegId::RL, JointId::Calf) == 11, "RL calf index");

  A1LowStateCapability default_capability;
  expect_true(!default_capability.has_motor_position, "motor position capability defaults false");
  expect_true(!default_capability.has_motor_velocity, "motor velocity capability defaults false");
  expect_true(!default_capability.has_motor_torque, "motor torque capability defaults false");
  expect_true(!default_capability.has_imu_gyro, "imu gyro capability defaults false");
  expect_true(!default_capability.has_imu_acc, "imu acc capability defaults false");

  expect_vec_near(hip_position_in_body(LegId::FR), Vec3(0.1805, -0.047, 0.0), kEps, "FR hip body");
  expect_vec_near(hip_position_in_body(LegId::FL), Vec3(0.1805, 0.047, 0.0), kEps, "FL hip body");
  expect_vec_near(hip_position_in_body(LegId::RR), Vec3(-0.1805, -0.047, 0.0), kEps, "RR hip body");
  expect_vec_near(hip_position_in_body(LegId::RL), Vec3(-0.1805, 0.047, 0.0), kEps, "RL hip body");

  expect_vec_near(foot_position_in_hip_frame(LegId::FR, q_leg(0.0, 0.0, 0.0)),
                  Vec3(0.0, -0.0838, -0.4), kEps, "FR zero FK hip");
  expect_vec_near(foot_position_in_hip_frame(LegId::FL, q_leg(0.0, 0.0, 0.0)),
                  Vec3(0.0, 0.0838, -0.4), kEps, "FL zero FK hip");
  expect_vec_near(foot_position_in_body_frame(LegId::FR, q_leg(0.0, 0.0, 0.0)),
                  Vec3(0.1805, -0.1308, -0.4), kEps, "FR zero FK body");
  expect_vec_near(foot_position_in_body_frame(LegId::RL, q_leg(0.0, 0.0, 0.0)),
                  Vec3(-0.1805, 0.1308, -0.4), kEps, "RL zero FK body");

  expect_vec_near(foot_position_in_body_frame(LegId::FR, q_leg(0.1, 0.7, -1.2)),
                  Vec3(0.147541570273, -0.097587574191, -0.335209933632),
                  1e-9, "FR nonzero FK oracle");
  expect_vec_near(foot_position_in_body_frame(LegId::FL, q_leg(-0.12, 0.85, -1.6)),
                  Vec3(0.166571670977, 0.096877337943, -0.286364681877),
                  1e-9, "FL nonzero FK oracle");
  expect_vec_near(foot_position_in_body_frame(LegId::RR, q_leg(0.2, 1.0, -2.0)),
                  Vec3(-0.1805, -0.086192980210, -0.228461382685),
                  1e-9, "RR nonzero FK oracle");
  expect_vec_near(foot_position_in_body_frame(LegId::RL, q_leg(-0.15, 0.65, -1.3)),
                  Vec3(-0.1805, 0.082272905872, -0.327380769749),
                  1e-9, "RL nonzero FK oracle");

  JointVector normal_q;
  expect_true(solve_robot_ik(constants::normal_stand_feet(), normal_q), "normal stand IK succeeds");
  for (int leg = 0; leg < constants::kLegCount; ++leg) {
    const LegId leg_id = static_cast<LegId>(leg);
    expect_vec_near(normal_q.leg(leg_id),
                    Vec3(0.0, 0.651788953653, -1.303577907307),
                    1e-6, "normal stand IK oracle");
  }
  for (int leg = 0; leg < constants::kLegCount; ++leg) {
    const LegId leg_id = static_cast<LegId>(leg);
    const Vec3 q = normal_q.leg(leg_id);
    const Vec3 foot = foot_position_in_body_frame(leg_id, q);
    expect_vec_near(foot, constants::normal_stand_foot(leg_id), 1e-6, "normal stand FK round trip");
    expect_true(validate_joint_limits(q, 1e-9).ok, "normal stand q within official limits");
  }

  JointVector zero_pose_q;
  expect_true(solve_robot_ik(solve_robot_fk(zero_pose_q), zero_pose_q),
              "zero-pose feet are geometrically reachable");
  expect_true(!solve_robot_ik_with_limits(solve_robot_fk(JointVector()), zero_pose_q, 0.0),
              "zero-pose feet are not command-range reachable");

  Vec3 unreachable_q;
  expect_true(!solve_leg_ik_in_hip_frame(LegId::FR, Vec3(2.0, 0.0, 0.0), unreachable_q),
              "unreachable IK should fail");

  JointVector start;
  JointVector goal;
  start.values[0] = 0.0;
  goal.values[0] = 1.0;
  const std::vector<JointVector> trajectory = interpolate_joint_trajectory(start, goal, 4);
  expect_true(trajectory.size() == 5, "trajectory includes start and goal");
  expect_near(trajectory.front().values[0], 0.0, kEps, "trajectory start");
  expect_near(trajectory.back().values[0], 1.0, kEps, "trajectory goal");
  expect_near(trajectory[2].values[0], 0.5, kEps, "trajectory midpoint");

  expect_true(!validate_joint_limits(q_leg(0.0, 0.0, 0.0), 0.0).ok, "calf zero rejected");
  expect_true(validate_joint_trajectory_steps(trajectory, 0.26).ok, "trajectory max step accepted");
  expect_true(!validate_joint_trajectory_steps(trajectory, 0.24).ok, "trajectory max step rejected");
  expect_true(!validate_joint_trajectory_steps(trajectory, 0.0).ok, "zero max step rejected");
  expect_true(!validate_joint_trajectory_steps(trajectory, -1.0).ok, "negative max step rejected");

  std::vector<JointVector> single_bad_point(1);
  single_bad_point[0].values[0] = std::numeric_limits<double>::quiet_NaN();
  expect_true(!validate_joint_trajectory_steps(single_bad_point, 0.1).ok,
              "single non-finite trajectory point rejected");

  expect_near(leg_jacobian_determinant(LegId::FR, q_leg(0.0, 0.651788953653, -1.303577907307)),
              -0.01226855, 1e-6, "normal stand detJ oracle");
  expect_true(validate_robot_singularity(normal_q, 0.003).ok,
              "normal stand singularity accepted");

  JointVector low_q;
  for (int leg = 0; leg < constants::kLegCount; ++leg) {
    low_q.set_leg(static_cast<LegId>(leg), q_leg(0.0, 1.186399552299, -2.372799104598));
  }
  expect_true(validate_robot_singularity(low_q, 0.003).ok,
              "15cm low pose singularity accepted");

  JointVector near_straight_q;
  for (int leg = 0; leg < constants::kLegCount; ++leg) {
    near_straight_q.set_leg(static_cast<LegId>(leg), q_leg(0.0, 0.0, -0.01));
  }
  expect_true(!validate_robot_singularity(near_straight_q, 0.003).ok,
              "near-straight knee singularity rejected");

  std::vector<JointVector> singular_trajectory = trajectory;
  singular_trajectory.push_back(near_straight_q);
  expect_true(!validate_trajectory_singularity(singular_trajectory, 0.003).ok,
              "trajectory containing singular point rejected");

  std::cout << "a1_base_core_tests passed" << std::endl;
  return 0;
}
