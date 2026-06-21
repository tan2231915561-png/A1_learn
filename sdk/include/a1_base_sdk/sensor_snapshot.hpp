#pragma once

#include "a1_base/types.hpp"

#include <array>
#include <cstdint>

namespace a1_base_sdk {

struct CameraImuSample {
  double gyroscope[3];
  double accelerometer[3];
  double timestamp_sec;
  bool valid;

  CameraImuSample()
      : gyroscope{0.0, 0.0, 0.0}, accelerometer{0.0, 0.0, 0.0},
        timestamp_sec(0.0), valid(false) {}
};

struct SensorSnapshot {
  a1_base::A1LowState low_state;
  a1_base::FeetPosition feet_body;
  std::array<double, 4> foot_force;
  CameraImuSample camera_imu;
  std::uint64_t sequence;
  double timestamp_sec;
  bool valid;
  bool ready_for_control;
  bool has_a1_low_state;
  bool has_feet_body;
  bool has_foot_force;
  std::array<bool, 4> foot_force_valid;
  bool has_camera_imu;

  SensorSnapshot()
      : foot_force{{0.0, 0.0, 0.0, 0.0}}, sequence(0), timestamp_sec(0.0),
        valid(false), ready_for_control(false), has_a1_low_state(false),
        has_feet_body(false), has_foot_force(false),
        foot_force_valid{{false, false, false, false}}, has_camera_imu(false) {}
};

SensorSnapshot build_sensor_snapshot_from_low_state(const a1_base::A1LowState& low_state);
SensorSnapshot make_mock_sensor_snapshot();

}  // namespace a1_base_sdk
