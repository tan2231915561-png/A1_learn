#include "gogo_policy_fp32.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <iostream>

namespace {

constexpr int kJointCount = 12;
constexpr int kObsDim = GOGO_RK_POLICY_OBS_DIM;
constexpr int kActionDim = GOGO_RK_POLICY_ACTION_DIM;

constexpr std::array<int, kJointCount> kPolicyToMotor = {{
    3, 0, 9, 6,
    4, 1, 10, 7,
    5, 2, 11, 8,
}};

constexpr std::array<float, kJointCount> kDefaultPolicyPos = {{
    0.1f, -0.1f, 0.1f, -0.1f,
    0.8f, 0.8f, 1.0f, 1.0f,
    -1.5f, -1.5f, -1.5f, -1.5f,
}};

constexpr std::array<float, kJointCount> kPolicyActionScale = {{
    0.25f, 0.25f, 0.25f, 0.25f,
    0.45f, 0.45f, 0.45f, 0.45f,
    0.45f, 0.45f, 0.45f, 0.45f,
}};

constexpr std::array<float, kJointCount> kPolicyLowerLimit = {{
    -0.802851f, -0.802851f, -0.802851f, -0.802851f,
    -1.047198f, -1.047198f, -1.047198f, -1.047198f,
    -2.696534f, -2.696534f, -2.696534f, -2.696534f,
}};

constexpr std::array<float, kJointCount> kPolicyUpperLimit = {{
    0.802851f, 0.802851f, 0.802851f, 0.802851f,
    4.188790f, 4.188790f, 4.188790f, 4.188790f,
    -0.916298f, -0.916298f, -0.916298f, -0.916298f,
}};

constexpr std::array<float, kJointCount> kDefaultMotorPos = {{
    -0.1f, 0.8f, -1.5f,
     0.1f, 0.8f, -1.5f,
    -0.1f, 1.0f, -1.5f,
     0.1f, 1.0f, -1.5f,
}};

float clamp_float(float value, float lo, float hi)
{
    return std::min(std::max(value, lo), hi);
}

}  // namespace

int main()
{
    std::array<float, kObsDim> obs{};
    std::array<float, kActionDim> actions{};
    std::array<float, kJointCount> targets_algo{};

    // Standing, zero command observation: projected gravity down, zero gyro, zero joint rel,
    // zero last_action, zero velocity command, phase=[0, 1].
    obs[2] = -1.0f;
    obs[45] = 0.0f;
    obs[46] = 1.0f;

    gogo_rk_policy_run(obs.data(), actions.data());
    float max_abs_action = 0.0f;
    for (int i = 0; i < kActionDim; ++i) {
        if (!std::isfinite(actions[i])) {
            std::cerr << "non-finite action at " << i << "\n";
            return 1;
        }
        if (actions[i] < -1.0001f || actions[i] > 1.0001f) {
            std::cerr << "action outside clamp range at " << i << ": " << actions[i] << "\n";
            return 1;
        }
        max_abs_action = std::max(max_abs_action, std::abs(actions[i]));
    }

    for (int i = 0; i < kJointCount; ++i) {
        const float policy_target = clamp_float(
            kDefaultPolicyPos[i] + kPolicyActionScale[i] * actions[i],
            kPolicyLowerLimit[i],
            kPolicyUpperLimit[i]);
        targets_algo[kPolicyToMotor[i]] = policy_target;
        if (!std::isfinite(policy_target)) {
            std::cerr << "non-finite target at policy index " << i << "\n";
            return 1;
        }
    }
    for (int i = 0; i < kJointCount; ++i) {
        if (!std::isfinite(targets_algo[i])) {
            std::cerr << "non-finite motor target at " << i << "\n";
            return 1;
        }
    }

    std::cout << std::fixed << std::setprecision(6)
              << "PASS policy_offline_check"
              << " checksum=0x" << std::hex << GOGO_RK_POLICY_CHECKSUM << std::dec
              << " obs_dim=" << kObsDim
              << " action_dim=" << kActionDim
              << " max_abs_action=" << max_abs_action
              << " target0=" << targets_algo[0]
              << " target1=" << targets_algo[1]
              << " target2=" << targets_algo[2]
              << " default0=" << kDefaultMotorPos[0]
              << "\n";
    return 0;
}
