#include "gogo_policy_fp32.h"

static float hidden0[GOGO_RK_POLICY_HIDDEN_DIM];
static float hidden1[GOGO_RK_POLICY_HIDDEN_DIM];
static float hidden2[GOGO_RK_POLICY_HIDDEN_DIM];

static void linear_fp32(const float *input, int input_size, float *output, int output_size,
                        const float *weights, const float *bias, int relu)
{
    for (int out_index = 0; out_index < output_size; ++out_index) {
        const float *row = weights + out_index * input_size;
        float value = bias[out_index];
        for (int in_index = 0; in_index < input_size; ++in_index) {
            value += row[in_index] * input[in_index];
        }
        output[out_index] = relu && value < 0.0f ? 0.0f : value;
    }
}

void gogo_rk_policy_run(const float obs[GOGO_RK_POLICY_OBS_DIM],
                        float actions[GOGO_RK_POLICY_ACTION_DIM])
{
    linear_fp32(obs, GOGO_RK_POLICY_OBS_DIM, hidden0, GOGO_RK_POLICY_HIDDEN_DIM,
                gogo_rk_policy_l0_weight, gogo_rk_policy_l0_bias, 1);
    linear_fp32(hidden0, GOGO_RK_POLICY_HIDDEN_DIM, hidden1, GOGO_RK_POLICY_HIDDEN_DIM,
                gogo_rk_policy_l1_weight, gogo_rk_policy_l1_bias, 1);
    linear_fp32(hidden1, GOGO_RK_POLICY_HIDDEN_DIM, hidden2, GOGO_RK_POLICY_HIDDEN_DIM,
                gogo_rk_policy_l2_weight, gogo_rk_policy_l2_bias, 1);
    linear_fp32(hidden2, GOGO_RK_POLICY_HIDDEN_DIM, actions, GOGO_RK_POLICY_ACTION_DIM,
                gogo_rk_policy_l3_weight, gogo_rk_policy_l3_bias, 0);

    for (int i = 0; i < GOGO_RK_POLICY_ACTION_DIM; ++i) {
        if (actions[i] > 1.0f) {
            actions[i] = 1.0f;
        } else if (actions[i] < -1.0f) {
            actions[i] = -1.0f;
        }
    }
}
