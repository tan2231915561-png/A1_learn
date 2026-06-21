#pragma once

#include "a1_base/types.hpp"
#include "a1_base_sdk/sensor_snapshot.hpp"

namespace a1_base_sdk {

struct PlatformAdapterCapabilities {
  bool can_read;
  bool can_write;
  bool has_motor_position;
  bool has_motor_velocity;
  bool has_motor_torque;
  bool has_imu;
  bool has_foot_force;

  PlatformAdapterCapabilities()
      : can_read(false), can_write(false), has_motor_position(false),
        has_motor_velocity(false), has_motor_torque(false), has_imu(false),
        has_foot_force(false) {}
};

class PlatformAdapter {
public:
  virtual ~PlatformAdapter() {}
  virtual PlatformAdapterCapabilities capabilities() const = 0;
  virtual bool read(SensorSnapshot& snapshot_out) = 0;
  virtual bool write(const a1_base::A1LowCmd& command) = 0;
};

}  // namespace a1_base_sdk

