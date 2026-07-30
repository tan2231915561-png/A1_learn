#pragma once

#include "a1_policy_model_fp32.h"

#ifdef __cplusplus
extern "C" {
#endif

void gogo_rk_policy_run(const float obs[GOGO_RK_POLICY_OBS_DIM],
                        float actions[GOGO_RK_POLICY_ACTION_DIM]);

#ifdef __cplusplus
}
#endif
