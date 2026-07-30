#pragma once

#include <stdint.h>

#define GOGO_RK_POLICY_OBS_DIM 47
#define GOGO_RK_POLICY_ACTION_DIM 12
#define GOGO_RK_POLICY_LAYER_COUNT 4
#define GOGO_RK_POLICY_HIDDEN_DIM 256
#define GOGO_RK_POLICY_CHECKSUM 0x3e298892u

extern const char gogo_rk_policy_checkpoint[];
extern const float gogo_rk_policy_l0_weight[12032];
extern const float gogo_rk_policy_l0_bias[256];
extern const float gogo_rk_policy_l1_weight[65536];
extern const float gogo_rk_policy_l1_bias[256];
extern const float gogo_rk_policy_l2_weight[65536];
extern const float gogo_rk_policy_l2_bias[256];
extern const float gogo_rk_policy_l3_weight[3072];
extern const float gogo_rk_policy_l3_bias[12];
