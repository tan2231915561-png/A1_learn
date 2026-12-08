#pragma once

#include <stdint.h>

#define GOGO_POLICY_OBS_DIM 47
#define GOGO_POLICY_ACTION_DIM 12
#define GOGO_POLICY_LAYER_COUNT 4
#define GOGO_POLICY_HIDDEN_DIM 128
#define GOGO_POLICY_CHECKSUM 0x2daac9bfu

extern const char gogo_policy_checkpoint[];
extern const int8_t gogo_policy_l0_weight[6016];
extern const float gogo_policy_l0_weight_scale[128];
extern const float gogo_policy_l0_bias[128];
extern const int8_t gogo_policy_l1_weight[16384];
extern const float gogo_policy_l1_weight_scale[128];
extern const float gogo_policy_l1_bias[128];
extern const int8_t gogo_policy_l2_weight[16384];
extern const float gogo_policy_l2_weight_scale[128];
extern const float gogo_policy_l2_bias[128];
extern const int8_t gogo_policy_l3_weight[1536];
extern const float gogo_policy_l3_weight_scale[12];
extern const float gogo_policy_l3_bias[12];
