#include "a1_base/constants.hpp"
#include "a1_base/kinematics.hpp"
#include "a1_base/types.hpp"

#include <iomanip>
#include <iostream>

namespace {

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

void print_vec3(const a1_base::Vec3& value) {
  std::cout << std::fixed << std::setprecision(6)
            << value.x << " " << value.y << " " << value.z;
}

}  // namespace

int main() {
  using namespace a1_base;

  std::cout << "A1 offline FK/IK example\n";
  std::cout << "Joint order: FR hip/thigh/calf, FL hip/thigh/calf, "
            << "RR hip/thigh/calf, RL hip/thigh/calf\n\n";

  for (int i = 0; i < constants::kLegCount; ++i) {
    const LegId leg = static_cast<LegId>(i);
    const Vec3 zero_q(0.0, 0.0, 0.0);
    std::cout << leg_name(leg) << " zero foot body: ";
    print_vec3(foot_position_in_body_frame(leg, zero_q));
    std::cout << "\n";
  }

  JointVector q_stand;
  if (!solve_robot_ik(constants::normal_stand_feet(), q_stand)) {
    std::cerr << "normal stand IK failed\n";
    return 1;
  }

  std::cout << "\nNormal stand q:\n";
  for (int i = 0; i < constants::kLegCount; ++i) {
    const LegId leg = static_cast<LegId>(i);
    std::cout << leg_name(leg) << " ";
    print_vec3(q_stand.leg(leg));
    std::cout << "\n";
  }

  std::cout << "\nNormal stand FK round trip:\n";
  const FeetPosition feet = solve_robot_fk(q_stand);
  for (int i = 0; i < constants::kLegCount; ++i) {
    const LegId leg = static_cast<LegId>(i);
    std::cout << leg_name(leg) << " ";
    print_vec3(feet[leg]);
    std::cout << "\n";
  }

  return 0;
}
