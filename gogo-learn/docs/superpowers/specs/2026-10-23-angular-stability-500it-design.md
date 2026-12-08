# A1 angular stability continuation

The user approved the preceding recommendation: increase roll/pitch angular velocity penalty from-0.10 to-0.20 and continue500 iterations. Resume the latest verified completed model_52993.pt. The penalty remains the existing sum of squared body-frame x/y angular velocities; no implementation changes.

Retain XY reward2.48832/std0.25, action-rate-0.02, second-order action smoothing-0.01, orientation-0.5, task/AMP0.7/0.3, AMPcoefficient0.5, replay1e6/batch24576,4096 environments,200 columns,75% complex terrain and trunk contact termination after continuous1s. Restore all optimizer/CENet/AMP and both curriculum states. The user's existing CPU manual inference stays open.

Run500 updates52993..53492 into a distinct directory. Verify the sole substantive env.yaml difference is angular-velocity weight; agent.yaml changes only max_iterations and run_name. Prove finite saved policy/critic/CENet/discriminator tensors, increasing optimizer and real scalar steps. Verify TensorBoard6060 and an exact-run inference wrapper before delivery. This is a training trial; metrics must distinguish less shaking from slower recovery and cannot establish stair pass rate from curriculum grades.
