# A1 task0.7 AMP0.3 continuation

The user authorizes stopping the current run, resuming the latest saved checkpoint, changing task/AMP from0.8/0.2 to0.7/0.3, and1000 new iterations. Inspection showed the preceding run had completed normally at model_51994.pt immediately before the request; no trainer remained to stop. Its1000 events, final checkpoint, policy and AMP states are verified finite.

Resume original saved51994 with full learning/curriculum state into a separate experiment. Set GOGO_AMP_TASK_REWARD_LERP=0.7 in lerp mode; style weight is its complement0.3. Keep AMP enabled and discriminator training, AMPcoefficient0.5, batch24576/replay1000000. Keep4096 environments,200 terrain columns,75% complex/25%flat, XYweight2.48832/std0.25, action-rate-0.02, command ranges and contact1s. Final expected52993.

Verify saved env.yaml is unchanged except log directory; agent.yaml differs only by run name and amp_task_reward_lerp. Confirm restored policy/critic/CENet/AMP and increasing optimizer/event steps. Give exact-run TensorBoard6059 and a full manual-control latest-model command. This changes reward mixing coefficients; realized contribution shares still depend on actual task/style values. No production code change, GUI, or automatic reward adjustment is required.
