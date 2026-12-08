# 四足机器狗强化学习训练与 ESP32-S3 部署架构文档

版本: v0.1  
日期: 2026-06-03  
目标平台: IsaacLab / RSL-RL / ESP32-S3 / ESP-IDF

## 1. 架构总览

系统由四个主要部分组成:

```text
训练环境层
  IsaacLab + Unitree A1 model + actuator model + reward manager

强化学习层
  RSL-RL PPO teacher training + student distillation

模型部署层
  ONNX/export + INT8 quantization + closed-loop validation

嵌入式控制层
  ESP32-S3/ESP-IDF + realtime loop + INT8 inference + safety controller
```

核心设计原则:

- 训练端可以使用丰富仿真状态。
- 部署端 actor 只能使用真机可获得状态。
- policy 输出位置 residual，不输出 torque。
- gait phase 作为节律先验，不作为硬轨迹控制器。
- reward 不只追速度，还约束运动质量。
- 小模型从训练第一天就作为硬约束。
- 真机测试按速度逐级解锁。

## 2. 训练架构

### 2.1 训练栈

主训练栈:

```text
Isaac Sim / IsaacLab
RSL-RL
PyTorch
Unitree A1 URDF/USD
```

训练任务类型:

```text
manager-based velocity tracking locomotion task
```

核心组件:

- Scene: A1 robot, ground plane, optional roughness, randomized terrain properties.
- Commands: velocity command generator.
- Observations: teacher observation group, student observation group.
- Actions: 12 DOF joint position residual target.
- Rewards: task, gait, smoothness, safety, aesthetics.
- Events: randomization, pushes, reset perturbation.
- Terminations: fall, collision, joint limit, invalid state.
- Curriculum: speed, randomization, terrain, disturbance.

### 2.2 Robot model pipeline

模型处理流程:

```text
A1 URDF
-> IsaacLab asset import
-> joint name/order validation
-> default pose validation
-> collision simplification
-> actuator parameter assignment
-> simulation smoke test
```

必须校验:

- 12 个关节名称和顺序。
- 关节方向和真机方向一致。
- 关节零位和默认站姿一致。
- 关节限位正确。
- 足端 link 名称正确。
- 非足端碰撞体合理。
- 质量、惯量、质心接近真实硬件。

### 2.3 Actuator model

由于真机采用位置控制，仿真中不能使用理想位置源。

推荐 actuator chain:

```text
policy action
-> action scale
-> q_nominal + residual
-> target clamp
-> action delay buffer
-> low-pass / motor bandwidth model
-> PD position controller
-> torque clamp
-> joint dynamics
```

需要建模:

- PD kp/kd。
- kp/kd 随机偏差。
- torque limit。
- joint velocity limit。
- motor response bandwidth。
- command delay。
- observation delay。
- control cycle jitter。
- joint damping/friction。

训练中应记录:

- q_des。
- q_actual。
- position tracking error。
- estimated torque。
- joint velocity。
- joint acceleration。
- power。

## 3. 强化学习架构

### 3.1 Teacher-student structure

采用 teacher-student 架构:

```text
Privileged teacher policy
  输入: 完整仿真状态 + privileged information
  目标: 学到高质量高速 trot

Deployable student policy
  输入: 真机可用观测 + history + gait phase
  目标: 模仿 teacher 并保持闭环稳定
```

部署端只使用 student actor。

### 3.2 Teacher observation

Teacher 可使用:

```text
base linear velocity
base angular velocity
projected gravity
joint position
joint velocity
last action
velocity command
gait phase
foot contact
foot position
foot velocity
contact force
terrain/friction information
randomization parameters
```

Teacher 使用 privileged observation 的目的不是部署，而是帮助学习高质量 locomotion 行为。

### 3.3 Student observation

Student observation 必须部署可实现:

```text
projected gravity / orientation estimate: 3
IMU gyro: 3
joint position: 12
estimated joint velocity: 12
last action: 12
velocity command: 3
gait phase sin/cos: 2
```

基础维度约:

```text
3 + 3 + 12 + 12 + 12 + 3 + 2 = 47
```

可选增强:

- last 2-4 actions。
- recent joint position history。
- recent IMU gyro history。
- history encoder。

ESP32-S3 第一版建议先避免复杂 RNN。若需要历史，优先使用固定帧堆叠。

### 3.4 Action space

Action:

```text
a_t in R^12
```

Action meaning:

```text
q_target = q_nominal + action_scale * clamp(a_t)
```

推荐设计:

- 髋外展 action scale 较小。
- 髋前后和膝关节 action scale 较大。
- final actor 输出 linear，不在网络内放 tanh。
- 固件侧执行 clamp、scale、rate limit。

禁止第一版使用:

- torque action。
- 足端目标直接 IK action。
- 大幅绝对关节角 action。

## 4. Gait phase 架构

### 4.1 Phase generator

phase 在训练端和部署端都由本地时钟积分生成:

```text
phase = phase + gait_frequency(command_vx) * dt
phase = phase mod 1.0
```

输入给 policy:

```text
sin(2*pi*phase)
cos(2*pi*phase)
```

每条腿 phase offset:

```text
FL: 0.0
RR: 0.0
FR: 0.5
RL: 0.5
```

### 4.2 Frequency schedule

gait frequency 可随速度调整:

```text
low speed: lower frequency
high speed: higher frequency
```

第一版可以使用简单线性关系:

```text
f = clamp(f_min + k * vx_cmd, f_min, f_max)
```

具体参数需要通过仿真调试确定。不要把步频固定死，否则速度覆盖能力和灵活性会下降。

### 4.3 Phase reward gate

phase 用于判断每条腿当前应处于:

- stance
- swing
- transition

Reward 中使用 soft gate:

- stance phase: 奖励足端接触，惩罚足端水平滑移。
- swing phase: 奖励足端离地和 clearance，惩罚拖地。
- touchdown window: 惩罚过大的垂向落地速度和冲击。
- liftoff window: 奖励干净离地。

不使用过硬的逐帧接触约束，避免策略在扰动下失去调整空间。

## 5. Reward 架构

### 5.1 Reward groups

Reward 分为六组:

```text
task rewards
body stability rewards
gait timing rewards
foot quality rewards
smoothness rewards
safety penalties
```

### 5.2 Task rewards

目的: 让机器人按命令运动。

包含:

- forward velocity tracking。
- yaw rate tracking。
- lateral velocity penalty。
- command smoothness。

注意:

- vx tracking 权重不能压倒所有 reward。
- 高速阶段要奖励稳定跟踪，而不是无条件最大速度。

### 5.3 Body stability rewards

目的: 让动作看起来稳定、优雅。

包含:

- roll/pitch penalty。
- base angular velocity xy penalty。
- base vertical velocity penalty。
- base height tracking。
- body angular acceleration penalty。

注意:

- 高速时允许轻微 pitch 和高度周期变化。
- roll/yaw 摆动应严格控制。

### 5.4 Gait timing rewards

目的: 获得清晰 trot 节律。

包含:

- diagonal pair contact timing。
- trot phase contact reward。
- stance/swing phase consistency。
- left-right symmetry。
- diagonal synchronization。

注意:

- symmetry 不可过强，否则转向和抗扰动变差。
- phase reward 应允许 transition tolerance。

### 5.5 Foot quality rewards

目的: 避免拖脚、滑冰、砸地。

包含:

- swing foot clearance。
- swing phase contact penalty。
- stance foot slip penalty。
- touchdown vertical velocity penalty。
- peak contact force penalty。
- undesired contact penalty。

注意:

- feet air time reward 不能过强，否则可能学成跳跃。
- clearance 不宜过高，否则动作不自然且耗能。

### 5.6 Smoothness rewards

目的: 让动作适合真机和 MCU 部署。

包含:

- action rate penalty。
- action acceleration penalty。
- joint velocity penalty。
- joint acceleration penalty。
- torque penalty。
- mechanical power penalty。
- torque rate penalty。

注意:

- smoothness 太强会跑不快。
- 推荐先训出速度，再在 fine-tune 阶段提高 smoothness 权重。

### 5.7 Safety penalties and terminations

Penalties:

- joint limit penalty。
- joint position tracking error penalty。
- non-foot collision penalty。
- high contact force penalty。
- excessive action saturation penalty。

Terminations:

- base height too low。
- roll/pitch too high。
- non-foot collision。
- joint limit violation。
- invalid observation。
- persistent severe velocity error, optional。

## 6. Curriculum 架构

### 6.1 Training stages

训练分阶段:

```text
Stage 0: model validation
Stage 1: stand and low-speed trot
Stage 2: medium-speed trot
Stage 3: high-speed curriculum
Stage 4: robustness training
Stage 5: aesthetics fine-tune
Stage 6: student distillation
Stage 7: quantized closed-loop validation
```

### 6.2 Speed curriculum

推荐速度范围:

```text
Stage 1: 0.0-0.8 m/s
Stage 2: 0.5-1.5 m/s
Stage 3: 1.0-2.0 m/s
Stage 4: 1.5-3.0 m/s
```

最终 student 应覆盖:

```text
vx: 0.0-3.0 m/s
vy: first version 0.0, optional later -0.3 to 0.3 m/s
yaw_rate: first version -0.5 to 0.5 rad/s, optional later -1.0 to 1.0 rad/s
```

### 6.3 Randomization curriculum

随机化逐步增加:

```text
basic mass/friction randomization
-> actuator kp/kd randomization
-> torque/velocity limit randomization
-> observation/action delay
-> IMU noise and joint offset
-> pushes and command changes
-> mild terrain variation
```

不要一开始随机过大，否则策略可能学不到高速 trot 或变得过度保守。

## 7. Model export and quantization architecture

### 7.1 Export flow

推荐流程:

```text
trained PyTorch student actor
-> freeze observation normalization parameters
-> export ONNX
-> validate ONNX output against PyTorch
-> quantize INT8
-> validate INT8 output offline
-> run INT8 policy in IsaacLab closed loop
-> generate ESP-IDF deployable artifact
```

### 7.2 Quantization strategy

优先级:

```text
QAT
PTQ + representative calibration set
```

校准集必须覆盖:

- stand。
- start。
- stop。
- 0.5 m/s。
- 1.0 m/s。
- 2.0 m/s。
- 3.0 m/s。
- small yaw。
- perturbation。
- joint near limit。
- high action magnitude。

### 7.3 Runtime backend

推荐顺序:

```text
1. ESP-DL INT8
2. TFLite Micro + ESP-NN
3. hand-written fixed-point MLP
```

第一版建议 ESP-DL，原因:

- 适合 ESP-IDF。
- 支持静态内存规划。
- 对 ESP32-S3 有优化。
- 便于从 ONNX 固定工具链。

手写定点 MLP 适合作为最终优化版，不建议在训练验证链路未稳定前过早手写。

## 8. ESP32-S3 固件架构

### 8.1 Runtime loops

推荐频率:

```text
IMU sampling/filtering: 500-1000 Hz
joint state update: 500-1000 Hz, depends on bus
safety loop: 500-1000 Hz
policy inference: 100 Hz first, 200 Hz target
motor command update: 500-1000 Hz, depends on hardware
```

### 8.2 Core assignment

建议双核分工:

```text
Core 0:
  realtime control task
  sensor snapshot
  state estimation
  observation normalization
  INT8 inference
  action postprocess
  motor command send
  safety checks

Core 1:
  telemetry
  logging
  parameter update
  debug shell
  OTA / communication
```

实时控制任务中禁止:

- malloc/free。
- printf 或阻塞日志。
- 文件系统访问。
- Wi-Fi/BLE 重任务。
- 不确定耗时操作。

### 8.3 Data flow

固件数据流:

```text
IMU driver
  -> attitude/gravity estimation

joint driver
  -> joint position
  -> filtered joint velocity

command interface
  -> vx_cmd, vy_cmd, yaw_rate_cmd

phase generator
  -> sin_phase, cos_phase

observation builder
  -> normalize
  -> quantize

INT8 policy
  -> 12 action residuals

postprocessor
  -> dequantize
  -> clamp
  -> action rate limit
  -> low-pass filter
  -> q_target

motor command sender
  -> position commands
```

### 8.4 Safety controller

Safety controller 独立于 neural policy，拥有最高优先级。

触发条件:

- roll/pitch 超阈值。
- IMU timeout。
- joint state timeout。
- motor command timeout。
- inference deadline miss。
- action NaN 或异常值。
- action saturation 连续过多。
- joint target 超限。
- joint position error 过大。
- low voltage。
- over current。
- over temperature。

Fallback 行为:

- 降低速度命令。
- 冻结并衰减 action。
- 切换安全站姿。
- 软趴。
- 断使能，由硬件急停兜底。

### 8.5 Timing instrumentation

必须记录:

- sensor timestamp。
- observation ready timestamp。
- inference start/end。
- postprocess done。
- command send done。
- loop deadline miss。
- P50/P95/P99/P999 latency。

这些数据用于判断问题来自 policy、总线、IMU、日志还是调度。

## 9. Evaluation architecture

### 9.1 Simulation metrics

仿真指标:

- velocity tracking error。
- fall rate。
- episode length。
- termination reason。
- diagonal phase error。
- duty factor。
- contact timing accuracy。
- swing clearance min/mean。
- stance foot slip distance。
- touchdown vertical velocity。
- peak contact force。
- roll/pitch RMS。
- base height RMS。
- action rate RMS。
- joint acceleration RMS。
- torque RMS。
- mechanical power。

### 9.2 Quantized policy metrics

量化评估:

- PyTorch FP32 vs ONNX action error。
- FP32 student vs INT8 action error。
- FP32 closed-loop reward。
- INT8 closed-loop reward。
- INT8 fall rate。
- INT8 action saturation rate。
- INT8 velocity tracking loss。
- INT8 gait timing degradation。

目标:

```text
INT8 closed-loop performance >= 95% of FP32 student baseline
```

此数值是工程目标，不是硬性数学保证。若达不到，需要回到 QAT 或调整网络结构。

### 9.3 Real-world test metrics

真机指标:

- control loop P99 latency。
- missed deadline count。
- current/temperature。
- joint tracking error。
- IMU roll/pitch peak。
- fall protection trigger。
- speed tracking。
- foot slip observed。
- subjective gait quality video score。

视频评估视角:

- side view。
- front view。
- 45-degree view。
- top or rear view if possible。

慢放检查:

- touchdown。
- liftoff。
- swing clearance。
- stance slip。
- body pitch/roll oscillation。

## 10. Repository structure proposal

第一版最小项目结构:

```text
README.md

configs/
  a1_interface.toml
  environment.toml

docs/
  requirements.md
  architecture.md
  execution.md
  review.md

gogo_learn/
  a1_interface.py
  urdf.py

isaaclab_ext/
  a1_locomotion/
    README.md

training/
  train_teacher.py
  train_student.py
  export_policy.py
  evaluate_policy.py

deployment/
  esp32s3/
    main/
    components/
    models/
    README.md

tools/
  check_joint_order.py

tests/
  test_a1_interface.py
```

后续 IsaacLab 接入后扩展结构:

```text
isaaclab_ext/
  a1_locomotion/
    __init__.py
    assets/
    config/
    envs/
    mdp/
    rewards/
    scripts/

tools/
  compare_policy_outputs.py
  collect_calibration_rollouts.py
  latency_report.py
```

第一版只建立最小结构，避免过早复杂化。训练和部署共享
`configs/a1_interface.toml` 作为 joint order、action space、observation size
和默认站姿的接口契约。

## 11. Implementation priorities

推荐优先级:

1. A1 模型导入与关节校验。
2. position residual action 接口。
3. phase-conditioned trot reward。
4. 低速 trot teacher。
5. 执行器和延迟随机化。
6. 高速 curriculum。
7. student observation 固定。
8. student distillation。
9. INT8 量化闭环验证。
10. ESP32-S3 推理 benchmark。
11. 吊架真机测试。

## 12. Key decisions

当前架构固定以下决策:

- 主训练库: RSL-RL。
- 主环境: IsaacLab。
- gait: phase-conditioned trot。
- action: 12 DOF joint position residual。
- deploy actor: small MLP student。
- inference backend first choice: ESP-DL INT8。
- target policy rate: 100 Hz first, 200 Hz target。
- true high-speed testing: staged unlock, not immediate 3 m/s。
