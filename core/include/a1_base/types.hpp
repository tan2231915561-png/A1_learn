#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>

namespace a1_base {

struct Vec3 {
  double x;
  double y;
  double z;

  Vec3() : x(0.0), y(0.0), z(0.0) {}
  Vec3(double x_in, double y_in, double z_in) : x(x_in), y(y_in), z(z_in) {}

  double& operator[](std::size_t index) {
    assert(index < 3);
    return index == 0 ? x : (index == 1 ? y : z);
  }

  const double& operator[](std::size_t index) const {
    assert(index < 3);
    return index == 0 ? x : (index == 1 ? y : z);
  }
};

inline Vec3 operator+(const Vec3& lhs, const Vec3& rhs) {
  return Vec3(lhs.x + rhs.x, lhs.y + rhs.y, lhs.z + rhs.z);
}

inline Vec3 operator-(const Vec3& lhs, const Vec3& rhs) {
  return Vec3(lhs.x - rhs.x, lhs.y - rhs.y, lhs.z - rhs.z);
}

inline Vec3 operator*(double scale, const Vec3& value) {
  return Vec3(scale * value.x, scale * value.y, scale * value.z);
}

enum class LegId {
  FR = 0,
  FL = 1,
  RR = 2,
  RL = 3
};

enum class JointId {
  Hip = 0,
  Thigh = 1,
  Calf = 2
};

inline int leg_index(LegId leg) {
  return static_cast<int>(leg);
}

inline int joint_axis_index(JointId joint) {
  return static_cast<int>(joint);
}

inline int joint_index(LegId leg, JointId joint) {
  return 3 * leg_index(leg) + joint_axis_index(joint);
}

struct JointVector {
  std::array<double, 12> values;

  JointVector() {
    values.fill(0.0);
  }

  Vec3 leg(LegId leg_id) const {
    const int base = 3 * leg_index(leg_id);
    return Vec3(values[base], values[base + 1], values[base + 2]);
  }

  void set_leg(LegId leg_id, const Vec3& q) {
    const int base = 3 * leg_index(leg_id);
    values[base] = q.x;
    values[base + 1] = q.y;
    values[base + 2] = q.z;
  }
};

struct FeetPosition {
  std::array<Vec3, 4> feet;

  Vec3& operator[](LegId leg_id) {
    return feet[leg_index(leg_id)];
  }

  const Vec3& operator[](LegId leg_id) const {
    return feet[leg_index(leg_id)];
  }
};

struct A1MotorState {
  double q;
  double dq;
  double tau_est;
  double temperature;
  int mode;
  bool valid;

  A1MotorState()
      : q(0.0), dq(0.0), tau_est(0.0), temperature(0.0), mode(0), valid(false) {}
};

struct A1ImuState {
  double quaternion[4];
  double gyroscope[3];
  double accelerometer[3];
  double rpy[3];
  bool valid;

  A1ImuState() : quaternion{1.0, 0.0, 0.0, 0.0}, gyroscope{0.0, 0.0, 0.0},
                 accelerometer{0.0, 0.0, 0.0}, rpy{0.0, 0.0, 0.0}, valid(false) {}
};

struct A1LowStateCapability {
  bool has_motor_position;
  bool has_motor_velocity;
  bool has_motor_torque;
  bool has_motor_mode;
  bool has_motor_temperature;
  bool has_imu_quaternion;
  bool has_imu_gyro;
  bool has_imu_acc;
  bool has_imu_rpy;
  bool has_foot_force;

  A1LowStateCapability()
      : has_motor_position(false), has_motor_velocity(false), has_motor_torque(false),
        has_motor_mode(false), has_motor_temperature(false),
        has_imu_quaternion(false), has_imu_gyro(false), has_imu_acc(false),
        has_imu_rpy(false), has_foot_force(false) {}
};

struct A1LowState {
  std::array<A1MotorState, 12> motor;
  A1ImuState imu;
  double foot_force[4];
  bool foot_force_valid[4];
  A1LowStateCapability capability;
  std::uint64_t tick;
  double timestamp_sec;

  A1LowState()
      : foot_force{0.0, 0.0, 0.0, 0.0}, foot_force_valid{false, false, false, false},
        tick(0), timestamp_sec(0.0) {}
};

struct A1MotorCmd {
  double q_des;
  double dq_des;
  double kp;
  double kd;
  double tau_ff;
  bool enabled;

  A1MotorCmd()
      : q_des(0.0), dq_des(0.0), kp(0.0), kd(0.0), tau_ff(0.0), enabled(false) {}
};

struct A1LowCmd {
  std::array<A1MotorCmd, 12> motor;
};

}  // namespace a1_base
