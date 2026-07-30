#include "a1_base_sdk/sensor_snapshot.hpp"

#include "a1_base/constants.hpp"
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

}  // namespace

int main() {
  const a1_base_sdk::SensorSnapshot snapshot = a1_base_sdk::make_mock_sensor_snapshot();

  std::cout << "A1_Base SDK sensor snapshot mock demo\n";
  std::cout << "valid " << (snapshot.valid ? "true" : "false") << "\n";
  std::cout << "ready_for_control " << (snapshot.ready_for_control ? "true" : "false") << "\n";
  std::cout << "has_a1_low_state " << (snapshot.has_a1_low_state ? "true" : "false") << "\n";
  std::cout << "has_feet_body " << (snapshot.has_feet_body ? "true" : "false") << "\n";
  std::cout << "has_foot_force " << (snapshot.has_foot_force ? "true" : "false") << "\n";
  std::cout << "has_camera_imu " << (snapshot.has_camera_imu ? "true" : "false") << "\n";

  std::cout << std::fixed << std::setprecision(6);
  for (int leg = 0; leg < a1_base::constants::kLegCount; ++leg) {
    const a1_base::LegId leg_id = static_cast<a1_base::LegId>(leg);
    const a1_base::Vec3 foot = snapshot.feet_body[leg_id];
    std::cout << leg_name(leg_id) << " foot_body "
              << foot.x << " " << foot.y << " " << foot.z
              << " foot_force " << snapshot.foot_force[static_cast<std::size_t>(leg)]
              << "\n";
  }

  return 0;
}
