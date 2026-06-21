#pragma once

#include "a1_base/types.hpp"

namespace a1_base {
namespace constants {

constexpr int kLegCount = 4;
constexpr int kJointsPerLeg = 3;
constexpr int kJointCount = 12;

constexpr double kPi = 3.14159265358979323846;
constexpr double kDegToRad = kPi / 180.0;

constexpr double kLegOffsetX = 0.1805;
constexpr double kLegOffsetY = 0.047;
constexpr double kAbadLinkLength = 0.0838;
constexpr double kHipLinkLength = 0.2;
constexpr double kKneeLinkLength = 0.2;

constexpr double kHipMin = -46.0 * kDegToRad;
constexpr double kHipMax = 46.0 * kDegToRad;
constexpr double kThighMin = -60.0 * kDegToRad;
constexpr double kThighMax = 240.0 * kDegToRad;
constexpr double kCalfMin = -154.5 * kDegToRad;
constexpr double kCalfMax = -52.5 * kDegToRad;

inline Vec3 hip_position_in_body(LegId leg) {
  switch (leg) {
    case LegId::FR:
      return Vec3(kLegOffsetX, -kLegOffsetY, 0.0);
    case LegId::FL:
      return Vec3(kLegOffsetX, kLegOffsetY, 0.0);
    case LegId::RR:
      return Vec3(-kLegOffsetX, -kLegOffsetY, 0.0);
    case LegId::RL:
      return Vec3(-kLegOffsetX, kLegOffsetY, 0.0);
  }
  return Vec3();
}

inline double side_sign(LegId leg) {
  return (leg == LegId::FR || leg == LegId::RR) ? -1.0 : 1.0;
}

inline Vec3 normal_stand_foot(LegId leg) {
  switch (leg) {
    case LegId::FR:
      return Vec3(kLegOffsetX, -0.1308, -0.3180);
    case LegId::FL:
      return Vec3(kLegOffsetX, 0.1308, -0.3180);
    case LegId::RR:
      return Vec3(-kLegOffsetX, -0.1308, -0.3180);
    case LegId::RL:
      return Vec3(-kLegOffsetX, 0.1308, -0.3180);
  }
  return Vec3();
}

inline FeetPosition normal_stand_feet() {
  FeetPosition feet;
  feet[LegId::FR] = normal_stand_foot(LegId::FR);
  feet[LegId::FL] = normal_stand_foot(LegId::FL);
  feet[LegId::RR] = normal_stand_foot(LegId::RR);
  feet[LegId::RL] = normal_stand_foot(LegId::RL);
  return feet;
}

}  // namespace constants

using constants::hip_position_in_body;

}  // namespace a1_base
