#include "gogo_policy.h"

#include <math.h>
#include <stdint.h>

#define QUANT_MAX 127.0f

static int8_t quantized[GOGO_POLICY_HIDDEN_DIM];
static float hidden0[GOGO_POLICY_HIDDEN_DIM];
static float hidden1[GOGO_POLICY_HIDDEN_DIM];
static float hidden2[GOGO_POLICY_HIDDEN_DIM];

static float quantize_vector(const float *input, int size)
{
    float max_abs = 0.0f;
    for (int i = 0; i < size; ++i) {
        float value = fabsf(input[i]);
        if (value > max_abs) {
            max_abs = value;
        }
    }

    float scale = max_abs > 0.0f ? max_abs / QUANT_MAX : 1.0f;
    for (int i = 0; i < size; ++i) {
        float scaled = roundf(input[i] / scale);
        if (scaled > 127.0f) {
            scaled = 127.0f;
        } else if (scaled < -127.0f) {
            scaled = -127.0f;
        }
        quantized[i] = (int8_t)scaled;
    }
    return scale;
}

static void linear_i8(const float *input, int input_size, float *output, int output_size, const int8_t *weights,
                      const float *weight_scales, const float *bias, int relu)
{
    float input_scale = quantize_vector(input, input_size);
    for (int out_index = 0; out_index < output_size; ++out_index) {
        const int8_t *row = weights + out_index * input_size;
        int32_t acc = 0;
        for (int in_index = 0; in_index < input_size; ++in_index) {
            acc += (int32_t)row[in_index] * (int32_t)quantized[in_index];
        }
        float value = (float)acc * input_scale * weight_scales[out_index] + bias[out_index];
        output[out_index] = relu && value < 0.0f ? 0.0f : value;
    }
}

void gogo_policy_run(const float obs[GOGO_POLICY_OBS_DIM], float actions[GOGO_POLICY_ACTION_DIM])
{
    linear_i8(obs, GOGO_POLICY_OBS_DIM, hidden0, GOGO_POLICY_HIDDEN_DIM, gogo_policy_l0_weight,
              gogo_policy_l0_weight_scale, gogo_policy_l0_bias, 1);
    linear_i8(hidden0, GOGO_POLICY_HIDDEN_DIM, hidden1, GOGO_POLICY_HIDDEN_DIM, gogo_policy_l1_weight,
              gogo_policy_l1_weight_scale, gogo_policy_l1_bias, 1);
    linear_i8(hidden1, GOGO_POLICY_HIDDEN_DIM, hidden2, GOGO_POLICY_HIDDEN_DIM, gogo_policy_l2_weight,
              gogo_policy_l2_weight_scale, gogo_policy_l2_bias, 1);
    linear_i8(hidden2, GOGO_POLICY_HIDDEN_DIM, actions, GOGO_POLICY_ACTION_DIM, gogo_policy_l3_weight,
              gogo_policy_l3_weight_scale, gogo_policy_l3_bias, 0);

    for (int i = 0; i < GOGO_POLICY_ACTION_DIM; ++i) {
        if (actions[i] > 1.0f) {
            actions[i] = 1.0f;
        } else if (actions[i] < -1.0f) {
            actions[i] = -1.0f;
        }
    }
}
