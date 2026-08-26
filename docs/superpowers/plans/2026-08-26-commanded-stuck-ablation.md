# Commanded-Stuck Ablation Result

The single-factor experiment enabled `commanded_stuck` at `-0.25` while keeping `forward_velocity=0` and `termination_penalty=0`.

```text
random init, OnlineRMS, FlatStart, seed 42
128 environments, 50 iterations
```

The run initially reduced velocity error, but base-contact termination rose to `1.0` by the later iterations. It was therefore rejected and the default FlatStart configuration was restored to `commanded_stuck=0.0`.

Interpretation: a binary anti-stall penalty is unsafe before the policy has a stable exploratory gait. At random initialization, nearly every forward-commanded environment is initially below the speed threshold, so the penalty supplies dense negative pressure before the actor has learned a viable action. The next experiment must first establish a walking policy with smooth positive velocity shaping and only then enable `commanded_stuck` with a curriculum or delayed activation.
