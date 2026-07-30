#pragma once

#include "a1_policy_model.h"

void gogo_policy_run(const float obs[GOGO_POLICY_OBS_DIM], float actions[GOGO_POLICY_ACTION_DIM]);
