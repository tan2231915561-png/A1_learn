#pragma once
#ifdef __cplusplus
extern "C" {
#endif
#define DREAMWAQ_OBS_DIM 45
#define DREAMWAQ_HISTORY_LENGTH 5
#define DREAMWAQ_HISTORY_DIM 225
#define DREAMWAQ_ACTION_DIM 12
#define DREAMWAQ_VELOCITY_DIM 3
#define DREAMWAQ_CONTEXT_DIM 16
#define DREAMWAQ_CENET_H0 128
#define DREAMWAQ_CENET_H1 64
#define DREAMWAQ_CENET_OUT 35
#define DREAMWAQ_ACTOR_INPUT_DIM 64
#define DREAMWAQ_ACTOR_H0 512
#define DREAMWAQ_ACTOR_H1 256
#define DREAMWAQ_ACTOR_H2 128
extern const char dreamwaq_checkpoint[];
extern const char dreamwaq_checkpoint_sha256[];
extern const float dreamwaq_cenet_l0_weight[28800];
extern const float dreamwaq_cenet_l0_bias[128];
extern const float dreamwaq_cenet_l1_weight[8192];
extern const float dreamwaq_cenet_l1_bias[64];
extern const float dreamwaq_cenet_l2_weight[2240];
extern const float dreamwaq_cenet_l2_bias[35];
extern const float dreamwaq_actor_l0_weight[32768];
extern const float dreamwaq_actor_l0_bias[512];
extern const float dreamwaq_actor_l1_weight[131072];
extern const float dreamwaq_actor_l1_bias[256];
extern const float dreamwaq_actor_l2_weight[32768];
extern const float dreamwaq_actor_l2_bias[128];
extern const float dreamwaq_actor_l3_weight[1536];
extern const float dreamwaq_actor_l3_bias[12];
void dreamwaq_policy_run(const float history[DREAMWAQ_HISTORY_DIM], float actions[DREAMWAQ_ACTION_DIM]);
#ifdef __cplusplus
}
#endif
