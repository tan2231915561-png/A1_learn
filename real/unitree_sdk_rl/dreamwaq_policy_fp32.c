#include "dreamwaq_policy_fp32.h"

#include <math.h>

static float enc0[DREAMWAQ_CENET_H0];
static float enc1[DREAMWAQ_CENET_H1];
static float encoded[DREAMWAQ_CENET_OUT];
static float actor_input[DREAMWAQ_ACTOR_INPUT_DIM];
static float actor0[DREAMWAQ_ACTOR_H0];
static float actor1[DREAMWAQ_ACTOR_H1];
static float actor2[DREAMWAQ_ACTOR_H2];

static float elu(float x) { return x >= 0.0f ? x : expm1f(x); }

static void linear(const float *input, int input_size, float *output, int output_size,
                   const float *weight, const float *bias, int apply_elu)
{
    for (int o = 0; o < output_size; ++o) {
        float value = bias[o];
        const float *row = weight + o * input_size;
        for (int i = 0; i < input_size; ++i) value += row[i] * input[i];
        output[o] = apply_elu ? elu(value) : value;
    }
}

void dreamwaq_policy_run(const float history[DREAMWAQ_HISTORY_DIM],
                         float actions[DREAMWAQ_ACTION_DIM])
{
    linear(history, DREAMWAQ_HISTORY_DIM, enc0, DREAMWAQ_CENET_H0,
           dreamwaq_cenet_l0_weight, dreamwaq_cenet_l0_bias, 1);
    linear(enc0, DREAMWAQ_CENET_H0, enc1, DREAMWAQ_CENET_H1,
           dreamwaq_cenet_l1_weight, dreamwaq_cenet_l1_bias, 1);
    linear(enc1, DREAMWAQ_CENET_H1, encoded, DREAMWAQ_CENET_OUT,
           dreamwaq_cenet_l2_weight, dreamwaq_cenet_l2_bias, 0);

    const float *current = history + DREAMWAQ_HISTORY_DIM - DREAMWAQ_OBS_DIM;
    for (int i = 0; i < DREAMWAQ_OBS_DIM; ++i) actor_input[i] = current[i];
    for (int i = 0; i < DREAMWAQ_VELOCITY_DIM; ++i)
        actor_input[DREAMWAQ_OBS_DIM + i] = encoded[i];
    /* encoded[3:19] is latent_mu; encoded[19:35] is latent_logvar. */
    for (int i = 0; i < DREAMWAQ_CONTEXT_DIM; ++i)
        actor_input[DREAMWAQ_OBS_DIM + DREAMWAQ_VELOCITY_DIM + i] =
            encoded[DREAMWAQ_VELOCITY_DIM + i];

    linear(actor_input, DREAMWAQ_ACTOR_INPUT_DIM, actor0, DREAMWAQ_ACTOR_H0,
           dreamwaq_actor_l0_weight, dreamwaq_actor_l0_bias, 1);
    linear(actor0, DREAMWAQ_ACTOR_H0, actor1, DREAMWAQ_ACTOR_H1,
           dreamwaq_actor_l1_weight, dreamwaq_actor_l1_bias, 1);
    linear(actor1, DREAMWAQ_ACTOR_H1, actor2, DREAMWAQ_ACTOR_H2,
           dreamwaq_actor_l2_weight, dreamwaq_actor_l2_bias, 1);
    linear(actor2, DREAMWAQ_ACTOR_H2, actions, DREAMWAQ_ACTION_DIM,
           dreamwaq_actor_l3_weight, dreamwaq_actor_l3_bias, 0);
}
