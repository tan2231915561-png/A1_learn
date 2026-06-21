#include "a1_base_sdk/sensor_snapshot.hpp"
#include "a1_base_sdk/platform_adapter.hpp"

#include "a1_base/command.hpp"
#include "a1_base/constants.hpp"
#include "a1_base/kinematics.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <sstream>
#include <string>

namespace {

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

}  // namespace

int main() {
  using namespace a1_base;
  using namespace a1_base_sdk;

  A1LowState empty_state;
  SensorSnapshot empty_snapshot = build_sensor_snapshot_from_low_state(empty_state);
  expect_true(!empty_snapshot.valid, "empty snapshot invalid");
  expect_true(!empty_snapshot.has_feet_body, "empty snapshot has no feet body");
  expect_true(!empty_snapshot.ready_for_control, "empty snapshot not ready for control");

  SensorSnapshot snapshot = make_mock_sensor_snapshot();
  expect_true(snapshot.valid, "mock snapshot valid");
  expect_true(snapshot.ready_for_control, "mock snapshot ready for control");
  expect_true(snapshot.has_a1_low_state, "mock has A1 low state");
  expect_true(snapshot.has_feet_body, "mock has feet body");
  expect_true(snapshot.has_foot_force, "mock has foot force");
  expect_true(!snapshot.has_camera_imu, "mock has no camera imu by default");

  for (int leg = 0; leg < constants::kLegCount; ++leg) {
    const LegId leg_id = static_cast<LegId>(leg);
    const Vec3 expected = constants::normal_stand_foot(leg_id);
    const Vec3 actual = snapshot.feet_body[leg_id];
    expect_near(actual.x, expected.x, 1e-6, "foot x");
    expect_near(actual.y, expected.y, 1e-6, "foot y");
    expect_near(actual.z, expected.z, 1e-6, "foot z");
  }

  SensorSnapshot with_camera = snapshot;
  with_camera.camera_imu.valid = true;
  with_camera.camera_imu.gyroscope[0] = 1.0;
  with_camera.has_camera_imu = true;
  expect_true(with_camera.has_camera_imu, "camera imu flag");
  expect_near(with_camera.camera_imu.gyroscope[0], 1.0, 1e-12, "camera gyro x");

  A1LowCmd disabled = make_disabled_command();
  for (int i = 0; i < constants::kJointCount; ++i) {
    expect_true(!disabled.motor[i].enabled, "disabled command joint disabled");
    expect_near(disabled.motor[i].kp, 0.0, 1e-12, "disabled kp");
    expect_near(disabled.motor[i].kd, 0.0, 1e-12, "disabled kd");
    expect_near(disabled.motor[i].tau_ff, 0.0, 1e-12, "disabled tau");
  }

  A1LowCmd damping = make_damping_command(2.5);
  for (int i = 0; i < constants::kJointCount; ++i) {
    expect_true(damping.motor[i].enabled, "damping command joint enabled");
    expect_near(damping.motor[i].kp, 0.0, 1e-12, "damping kp");
    expect_near(damping.motor[i].kd, 2.5, 1e-12, "damping kd");
  }

  JointVector q_des;
  q_des.values[0] = 0.1;
  A1LowCmd position = make_position_command(q_des, 20.0, 1.0);
  expect_true(position.motor[0].enabled, "position command enabled");
  expect_near(position.motor[0].q_des, 0.1, 1e-12, "position q_des");
  expect_near(position.motor[0].kp, 20.0, 1e-12, "position kp");
  expect_near(position.motor[0].kd, 1.0, 1e-12, "position kd");

  PlatformAdapterCapabilities caps;
  expect_true(!caps.can_read, "adapter caps read default false");
  expect_true(!caps.can_write, "adapter caps write default false");

  std::cout << "a1_base_sdk_tests passed" << std::endl;
  return 0;
}
