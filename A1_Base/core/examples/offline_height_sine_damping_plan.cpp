#include "a1_base/constants.hpp"
#include "a1_base/kinematics.hpp"
#include "a1_base/safety.hpp"
#include "a1_base/types.hpp"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr double kControlDtSec = 0.002;
constexpr double kJointLimitToleranceRad = 1e-9;
constexpr double kMinAbsDetJ = 0.003;
constexpr double kMaxStepDeltaRad = 0.003;

const char* leg_name(a1_base::LegId leg) {
  switch (leg) {
    case a1_base::LegId::FR:
      return "FR";
    case a1_base::LegId::FL:
      return "FL";
    case a1_base::LegId::RR:
      return "RR";
    case a1_base::LegId::RL:
      return "RL";
  }
  return "?";
}

a1_base::FeetPosition feet_for_body_height(double height_m) {
  a1_base::FeetPosition feet;
  feet[a1_base::LegId::FR] = a1_base::Vec3(a1_base::constants::kLegOffsetX, -0.1308, -height_m);
  feet[a1_base::LegId::FL] = a1_base::Vec3(a1_base::constants::kLegOffsetX, 0.1308, -height_m);
  feet[a1_base::LegId::RR] = a1_base::Vec3(-a1_base::constants::kLegOffsetX, -0.1308, -height_m);
  feet[a1_base::LegId::RL] = a1_base::Vec3(-a1_base::constants::kLegOffsetX, 0.1308, -height_m);
  return feet;
}

bool solve_height_target(double height_m, a1_base::JointVector& q_out, std::string& reason) {
  if (!a1_base::solve_robot_ik_with_limits(feet_for_body_height(height_m),
                                           q_out,
                                           kJointLimitToleranceRad)) {
    reason = "IK failed or joint limits rejected target";
    return false;
  }

  const a1_base::ValidationResult singularity =
      a1_base::validate_robot_singularity(q_out, kMinAbsDetJ);
  if (!singularity.ok) {
    reason = singularity.reason;
    return false;
  }

  reason.clear();
  return true;
}

double max_abs_delta(const a1_base::JointVector& a, const a1_base::JointVector& b) {
  double max_delta = 0.0;
  for (int i = 0; i < a1_base::constants::kJointCount; ++i) {
    max_delta = std::max(max_delta, std::fabs(a.values[i] - b.values[i]));
  }
  return max_delta;
}

bool append_checked_point(const a1_base::JointVector& point,
                          std::vector<a1_base::JointVector>& trajectory,
                          double max_step_delta_rad,
                          std::string& reason) {
  const a1_base::ValidationResult limits =
      a1_base::validate_joint_limits(point, kJointLimitToleranceRad);
  if (!limits.ok) {
    reason = limits.reason;
    return false;
  }

  const a1_base::ValidationResult singularity =
      a1_base::validate_robot_singularity(point, kMinAbsDetJ);
  if (!singularity.ok) {
    reason = singularity.reason;
    return false;
  }

  if (!trajectory.empty()) {
    const double step_delta = max_abs_delta(trajectory.back(), point);
    if (step_delta > max_step_delta_rad) {
      std::ostringstream out;
      out << "max step delta " << step_delta
          << " exceeds " << max_step_delta_rad;
      reason = out.str();
      return false;
    }
  }

  trajectory.push_back(point);
  reason.clear();
  return true;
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

void print_leg_summary(double height_m, const a1_base::JointVector& q) {
  std::cout << "height " << std::fixed << std::setprecision(3) << height_m << " q_by_leg\n";
  for (int i = 0; i < a1_base::constants::kLegCount; ++i) {
    const a1_base::LegId leg = static_cast<a1_base::LegId>(i);
    const a1_base::Vec3 q_leg = q.leg(leg);
    std::cout << "  " << leg_name(leg) << " "
              << std::fixed << std::setprecision(6)
              << q_leg.x << " " << q_leg.y << " " << q_leg.z
              << " detJ=" << a1_base::leg_jacobian_determinant(leg, q_leg)
              << "\n";
  }
}

a1_base::A1LowCmd damping_command() {
  a1_base::A1LowCmd cmd;
  for (int i = 0; i < a1_base::constants::kJointCount; ++i) {
    cmd.motor[i].enabled = true;
    cmd.motor[i].q_des = 0.0;
    cmd.motor[i].dq_des = 0.0;
    cmd.motor[i].kp = 0.0;
    cmd.motor[i].kd = 3.0;
    cmd.motor[i].tau_ff = 0.0;
  }
  return cmd;
}

}  // namespace

int main() {
  using namespace a1_base;

  JointVector start_q;
  for (int i = 0; i < constants::kLegCount; ++i) {
    start_q.set_leg(static_cast<LegId>(i), Vec3(0.0, 1.0, -2.0));
  }

  std::vector<JointVector> trajectory;
  std::string reason;
  if (!append_checked_point(start_q, trajectory, kMaxStepDeltaRad, reason)) {
    std::cerr << "start_q rejected: " << reason << "\n";
    return 1;
  }

  JointVector q35;
  JointVector q20;
  JointVector q15;
  if (!solve_height_target(0.35, q35, reason)) {
    std::cout << "A1 offline height sine damping plan\n";
    std::cout << "control_dt_sec " << kControlDtSec << "\n";
    std::cout << "min_abs_detJ " << kMinAbsDetJ << "\n";
    std::cout << "max_step_delta_rad " << kMaxStepDeltaRad << "\n";
    std::cout << "phase_1 interpolate_to_35cm_sec 3.000\n";
    std::cout << "phase_2 sine_35_to_20cm_sec 5.000\n";
    std::cout << "phase_3 interpolate_to_15cm_sec 2.000\n";
    std::cout << "phase_4 damping_mode\n\n";
    std::cout << "interpolate_to_35cm BLOCKED target_check: " << reason << "\n";
    const A1LowCmd damp = damping_command();
    std::cout << "damping_cmd kp " << damp.motor[0].kp
              << " kd " << damp.motor[0].kd
              << " tau_ff " << damp.motor[0].tau_ff
              << " enabled " << (damp.motor[0].enabled ? "true" : "false")
              << "\n";
    return 0;
  }
  if (!solve_height_target(0.20, q20, reason)) {
    std::cerr << "20cm target rejected: " << reason << "\n";
    return 1;
  }

  std::cout << "A1 offline height sine damping plan\n";
  std::cout << "control_dt_sec " << kControlDtSec << "\n";
  std::cout << "min_abs_detJ " << kMinAbsDetJ << "\n";
  std::cout << "max_step_delta_rad " << kMaxStepDeltaRad << "\n";
  std::cout << "phase_1 interpolate_to_35cm_sec 3.000\n";
  std::cout << "phase_2 sine_35_to_20cm_sec 5.000\n";
  std::cout << "phase_3 interpolate_to_15cm_sec 2.000\n";
  std::cout << "phase_4 damping_mode\n\n";

  print_leg_summary(0.35, q35);
  print_leg_summary(0.20, q20);

  const int rise_steps = static_cast<int>(3.0 / kControlDtSec);
  for (int step = 1; step <= rise_steps; ++step) {
    const double ratio = static_cast<double>(step) / static_cast<double>(rise_steps);
    JointVector q;
    for (int joint = 0; joint < constants::kJointCount; ++joint) {
      q.values[joint] = start_q.values[joint] + ratio * (q35.values[joint] - start_q.values[joint]);
    }
    if (!append_checked_point(q, trajectory, kMaxStepDeltaRad, reason)) {
      std::cerr << "rise phase point " << step << " rejected: " << reason << "\n";
      return 1;
    }
  }

  const int sine_steps = static_cast<int>(5.0 / kControlDtSec);
  for (int step = 1; step <= sine_steps; ++step) {
    const double t = static_cast<double>(step) * kControlDtSec;
    const double phase = 2.0 * constants::kPi * t / 5.0;
    const double height = 0.275 + 0.075 * std::cos(phase);
    JointVector q;
    if (!solve_height_target(height, q, reason)) {
      std::cerr << "sine phase point " << step << " height " << height
                << " rejected: " << reason << "\n";
      return 1;
    }
    if (!append_checked_point(q, trajectory, kMaxStepDeltaRad, reason)) {
      std::cerr << "sine phase point " << step << " height " << height
                << " rejected: " << reason << "\n";
      return 1;
    }
  }

  const bool q15_ok = solve_height_target(0.15, q15, reason);
  std::cout << "\n";
  if (!q15_ok) {
    std::cout << "interpolate_to_15cm BLOCKED target_check: " << reason << "\n";
  } else {
    print_leg_summary(0.15, q15);
    const int descend_steps = static_cast<int>(2.0 / kControlDtSec);
    const JointVector descend_start = trajectory.back();
    bool descend_ok = true;
    for (int step = 1; step <= descend_steps; ++step) {
      const double ratio = static_cast<double>(step) / static_cast<double>(descend_steps);
      JointVector q;
      for (int joint = 0; joint < constants::kJointCount; ++joint) {
        q.values[joint] = descend_start.values[joint] + ratio * (q15.values[joint] - descend_start.values[joint]);
      }
      if (!append_checked_point(q, trajectory, kMaxStepDeltaRad, reason)) {
        std::cout << "interpolate_to_15cm BLOCKED trajectory_check point "
                  << step << ": " << reason << "\n";
        descend_ok = false;
        break;
      }
    }
    if (descend_ok) {
      std::cout << "interpolate_to_15cm accepted points " << descend_steps << "\n";
    }
  }

  const ValidationResult singularity = validate_trajectory_singularity(trajectory, kMinAbsDetJ);
  if (!singularity.ok) {
    std::cerr << "trajectory singularity check failed: " << singularity.reason << "\n";
    return 1;
  }

  const A1LowCmd damp = damping_command();

  std::cout << "\nplanned_command_points " << trajectory.size() << "\n";
  std::cout << "first_q ";
  print_joint_vector(trajectory.front());
  std::cout << "last_safe_q ";
  print_joint_vector(trajectory.back());
  std::cout << "damping_cmd kp " << damp.motor[0].kp
            << " kd " << damp.motor[0].kd
            << " tau_ff " << damp.motor[0].tau_ff
            << " enabled " << (damp.motor[0].enabled ? "true" : "false")
            << "\n";

  return 0;
}
