# PACE A1 Policy Convergence Plan

日期: 2026-07-28

基线提交:

```text
42ad332 Add PACE encoder bias actuator
```

## 目标

把 PACE A1 策略从“能跑”收敛到“电机模型正确、四腿姿态一致、输出平滑、速度更高、动作优雅、足端受阻后不易摔倒”的训练链路。

这不是修某一条右后腿。右后髋外翻只是症状，后续设计必须约束四条腿的整体一致性，避免把问题转移到其它腿或其它关节。

## 不变量

1. PACE 电机 `encoder_bias` 只在 actuator 内部参与 PD 误差。

   ```text
   q_encoder = q_physical - encoder_bias
   tau = Kp * (q_target - q_encoder) - Kd * qdot
       = Kp * (q_target - q_physical + encoder_bias) - Kd * qdot
   ```

2. 外部 policy 不知道 `encoder_bias`。policy 输出仍是 12 维 action，经过默认站姿和 action scale 变成 `q_target`。

3. policy 观测 frame、policy action target frame、实机 I/O frame 必须一致。不能只说“不补偿 bias”，还必须证明训练时 `joint_pos_rel` 和实机喂给 policy 的 `q_algo - q0` 是同一坐标约定。

4. 实机外层 I/O 不再额外对 PACE `encoder_bias` 做加减。否则会形成双重补偿。速度 `qdot/dq` 不加常量偏置。

5. PACE 识别参数必须来自 fit 结果，而不是 checkpoint 或手填:

   ```text
   /home/cb/a1_motor_id_flow_20260726_clean/results/fit/fit_parameters_readable.json
   sha256 = 32281a46e77c0556bd94aa0d1d14c6d73c1a398742d64276ee9d9bc1de826be2
   source_mean = mean_199.pt
   manifest status = PASS
   manifest task = Isaac-Pace-A1-v0
   ```

6. 固定电机常量沿用 PACE A1 配置:

   ```text
   Kp = 25.0
   Kd = 2.0
   effort_limit = 33.5
   saturation_effort = 33.5
   velocity_limit = 21.0
   sim.dt = 0.002
   control decimation = 10
   ```

7. 任何新 reward 或扰动不能特化右后腿。允许用 A1 的结构对称关系，但不允许写 `RR-only` 修补项。

## 当前事实

当前 PACE speed impact checkpoint 目录没有 `model_3879.pt`，实际末尾 checkpoint 是:

```text
model_3875.pt
model_3897.pt
```

旧 `model_3897.pt` 是在无 PD-bias、无完整对称约束下训练得到的。用新 actuator 推理可以诊断，但不能代表最终策略质量。

当前已加入的基础修复:

- `PaceBiasedDCMotor`: actuator 内部把 `joint_pos` 转到 encoder frame 后计算 PD。
- PACE 运行时检查: PACE 任务必须使用 `PaceBiasedDCMotor`。
- 评估诊断: 输出 action/joint target/joint pos 的 per-joint 均值。
- 基础髋外展对称项: `pace_hip_abduction_symmetry`。

当前必须处理的风险:

- 训练和实机 policy I/O 坐标已由人工确认一致。后续不再阻塞在 frame 假设上，但代码和部署 metadata 仍必须明确 `encoder_bias_runtime_mode=actuator_pd`，避免未来误加外部补偿。
- fit 中的 `delay_steps_continuous=3.5116794` 目前进入 evidence；RL wrapper 用 `GOGO_A1_MAX_COMMAND_DELAY_MS=7ms` 采样 `0..4` sim steps。需要写清楚这是随机延迟包络，不是直接把 fitted delay 作为 actuator 固定 delay。

## 问题拆解

### 1. 姿态不对称

症状:

- 右后髋外翻明显。
- policy 的髋关节 action 均值已有明显不对称。
- 单独修 RR 会导致问题转移。

设计方向:

- 姿态对称: 四条腿实际 joint position 大体一致。
- action 对称: policy 输出本身不要偏向某一条腿。
- 接触/步态对称: trot 对角腿相位一致，左右脚清地高度和落地速度接近。
- 转弯和横移时降低对称项权重，避免把合理的转弯姿态也惩罚掉。

### 2. 高频小幅输出

症状:

- 实机部署容易抖动，怀疑 action 存在小幅高频变化。
- 仅靠 `action_rate_l2` 只能惩罚一阶变化，不足以压制高频振荡。

设计方向:

- 接入已有 `gogo_mdp.action_smoothness_l2` 二阶 action penalty。
- 增加 joint target rate / target acceleration penalty。
- 增加 torque rate 或 applied effort rate penalty。
- 评估脚本输出 action 高频指标，而不是只看 action 均值。

### 3. 速度上限不足

症状:

- 当前速度范围偏保守，前向上限约 `1.65 m/s`。
- 直接拉高上限可能破坏姿态和落地稳定性。

设计方向:

- 用 curriculum 分阶段拓宽速度分布。
- 同步提高 gait phase 频率上限，否则步频跟不上速度。
- 速度奖励必须和能耗、足端清地、落地速度一起调，避免学成拍地冲刺。
- 优先使用 gait-gated velocity reward 或 low-clearance velocity penalty，速度奖励不能绕过清脚质量。

### 4. 动作不够优雅灵动

症状:

- 运动看起来不够轻快。
- 足端清地、摆腿轨迹、落地速度需要更细地约束。

设计方向:

- 保持低 roll/pitch，但不要把躯干压得过僵。
- 鼓励足端有足够清地，但惩罚过高摆腿。
- 惩罚 touchdown 速度和拖脚。
- 保持能耗和关节速度软限制，避免“暴力跑”。

### 5. 足端受阻鲁棒性弱

症状:

- 足端受到阻力时类似绊倒，很容易摔。
- 旧 FR-foot-damage 思路过于单腿特化，不适合作为通用鲁棒性方案。

设计方向:

- 任意足端随机阻力，不特化某条腿。
- 扰动在 near-ground / swing / early-stance 等阶段随机出现。
- 阻力包括水平反向 drag、短时 downward force、短时阻尼增大。
- 强度 curriculum，从轻微拖拽到明显绊脚。
- 增加 recovery 指标: base 姿态、速度恢复、无非足端碰撞、无摔倒。

## 实施阶段

### Stage 0: 模型和诊断锁定

状态: 已完成基础提交；坐标一致性已确认，delay 语义和断言仍是长训练前 blocker。

要求:

- PACE task runtime actuator 必须是 `PaceBiasedDCMotor`。
- 启动日志打印 fit 文件 SHA、manifest、delay、encoder bias 最大值。
- 断言 PACE action joint order 等于 `A1_PACE_JOINT_ORDER`。
- 断言 fit 参数 finite 且不是 bool，joint key 没有缺失/多余。
- 断言 manifest 的 task、joint order、fit mean SHA 与本地 `mean_199.pt` 一致。
- 记录 policy observation/action frame 与实机 I/O frame 已确认一致:
  - 不在外部 policy 或实机 I/O 中额外加减 PACE `encoder_bias`。
  - 训练和部署 metadata 写明 `encoder_bias_runtime_mode=actuator_pd`，外部 policy/实机 I/O 不感知该修正。
- 审核 fitted delay 与 runtime latency:
  - `delay_steps_continuous=3.5116794`。
  - 当前随机 command latency 是 `0..4` sim steps。
  - 文档和启动日志必须明确这是包络随机化，不是固定 replay delay。
- 评估脚本输出:
  - action mean / abs mean by joint
  - joint target mean / delta mean by joint
  - joint pos mean / delta mean by joint
  - foot clearance by foot
  - action delta RMS / action jerk RMS
  - joint target delta RMS / target jerk RMS

验收:

- `python -m py_compile` 通过。
- headless evaluation 能跑 `model_3875.pt` 和 `model_3897.pt`。
- reward 列表包含对称项。
- 训练和实机部署 metadata 均能说明 `encoder_bias_runtime_mode=actuator_pd`，且不会外部双重补偿。

### Stage 1: 四腿一致性和平滑输出

实现:

1. 新增全局 12 关节姿态对称 penalty。

   关节顺序固定为:

   ```text
   FL_hip, FR_hip, RL_hip, RR_hip,
   FL_thigh, FR_thigh, RL_thigh, RR_thigh,
   FL_calf, FR_calf, RL_calf, RR_calf
   ```

   约束:

   - hip abduction: 左右符号镜像，前后同侧接近。
   - thigh/calf: 左右和前后对应关节数值接近。
   - diagonal: FL/RR、FR/RL 在 trot 相位下接近。
   - 关节 mirror sign: hip abduction 左右取反，thigh/calf 不取反，即每条腿局部向量符号约为 `(-1, 1, 1)`。
   - 对称权重按命令衰减: `abs(command_y)` 或 `abs(command_yaw)` 大时降低，不惩罚合理转弯/横移姿态。

2. 新增 action 对称 penalty。

   - 同一套镜像规则作用在 `env.action_manager.action`。
   - 不针对 RR，直接约束四腿输出结构。
   - 同时评估 action rate symmetry，避免动作均值对称但高频补偿不对称。

3. 接入已有 action jerk penalty。

   - 使用已有 `gogo_mdp.action_smoothness_l2`。
   - 它惩罚 `a_t - 2 a_{t-1} + a_{t-2}`。
   - 只作为小权重正则，避免把步态压死。

4. 新增 joint target jerk 或 target rate penalty。

   - 如果能稳定读取 `robot.data.joint_pos_target`，优先对 target 做。
   - 否则先对 action 做。

建议初始权重:

```text
full_joint_symmetry: -0.05 到 -0.20
action_symmetry: -0.005 到 -0.020
action_smoothness_l2: -0.010 到 -0.020
target_rate: -0.002 到 -0.008
action_rate_l2: 至少恢复到 -0.012，必要时 -0.015
dof_acc_l2: -6.0e-7 到 -1.0e-6
```

验收:

- 四个 hip 的均值满足左右镜像误差下降。
- action 二阶差分 RMS 下降。
- body vx 不显著下降。
- 不出现某条腿单独补偿更大的情况。

### Stage 2: 提速 curriculum

实现:

1. 扩大 command range:

   ```text
   stage2a: lin_vel_x = (-0.85, 1.90)
   stage2b: lin_vel_x = (-0.90, 2.10)
   stage2c: lin_vel_x = (-1.00, 2.20)
   ```

2. 同步调整 gait phase:

   ```text
   f_max: 3.50 -> 3.80 -> 4.10
   gain: 1.05 -> 1.15
   ```

3. 速度奖励调节:

   - 提高 forward progress 上限。
   - 保持 touchdown velocity、energy、joint speed soft limit。
   - 不因为速度奖励牺牲 foot clearance。
   - 优先接入或替换为 `gait_gated_commanded_planar_velocity_reward`。
   - 补充 `low_clearance_velocity_progress_penalty`，防止低清脚时仍靠速度奖励过关。
   - forward 先扩，backward/yaw/lateral 后扩。

验收:

- `command_x = 0.35 / 1.0 / 1.6 / 2.0` 固定评估。
- 无摔倒率上升。
- 高速下 foot clearance 和 touchdown velocity 不恶化。

### Stage 3: 优雅和足端鲁棒性

实现:

1. 通用随机足端阻力事件。

   参数:

   ```text
   body_names = A1_PACE_FOOT_BODY_ORDER
   event_interval_s: 1.4 到 3.2
   duration: 0.06s 到 0.16s
   force_magnitude: 8 到 38 N
   downward_force: 0 到 10 N
   start_after_s: 20s
   ramp_duration_s: 600s
   ramp_start_scale: 0.20
   ```

   规则:

   - 每次随机足端，不固定 FR/RR。
   - 按足端水平速度加权随机选脚，兼顾四条腿，不固定 FR/RR。
   - 力方向优先取 `-normalize(foot_vel_xy)`；速度太小时 fallback 到 `-root_lin_vel_xy`。
   - 支持短时事件，不做永久单脚损坏。
   - 通过共享 external wrench channel 合成 body impact 与 foot resistance，避免一个事件 reset 掉另一个事件。

2. recovery reward:

   - 扰动后保持 base roll/pitch。
   - 降低非足端碰撞。
   - 鼓励速度恢复，但不鼓励硬冲。

3. 优雅动作 reward:

   - 轻落地: touchdown velocity 更强。
   - 少拖脚: swing foot drag 更强。
   - 不抬腿过高: swing foot height 上限随速度轻微增加。

验收:

- 随机足端阻力评估 5 个 seed。
- `envs_with_done` 和 `done_rate` 明显低于旧策略。
- 足端受阻后 base 姿态恢复，不靠单腿大外翻找平衡。

### Stage 4: 训练与选择 checkpoint

推荐训练顺序:

1. 从 `model_3897.pt` 继续，先跑 Stage 1。
2. Stage 1 收敛后保存新 baseline。
3. 从新 baseline 进入 Stage 2 提速。
4. 从高速稳定 checkpoint 进入 Stage 3 扰动鲁棒。
5. 每阶段保留 best-by-metrics checkpoint，不只看 reward。

每个阶段固定评估:

```text
command_x = 0.0, 0.35, 1.0, 1.6, 2.0
command_y = 0.0
command_yaw = 0.0, 0.5
num_envs = 64
steps >= 500
seeds = 3 到 5 个
```

关键指标:

```text
hip_mirror_error
joint_symmetry_error
action_symmetry_error
action_delta_rms
action_jerk_rms
target_delta_rms
target_jerk_rms
body_vx_tracking_error
roll_abs_mean
pitch_abs_mean
root_height_mean
foot_clearance_min/p10/mean
touchdown_velocity
non_foot_collision_rate
done_rate
envs_with_done
```

## 不做的事

- 不写 `RR_hip_joint` 专用 reward。
- 不在 policy 外部或实机 I/O 外部补偿 PACE `encoder_bias`。
- 不先盲目加大速度上限。
- 不只看平均 reward 选 checkpoint。
- 不用视觉上“站得正”的单次 GUI 判断作为唯一验收。

## Agent 审核收敛结论

- 电机/论文一致性审核已合并:
  - `PaceBiasedDCMotor.compute()` 在进入 IsaacLab `DCMotor` 前使用 `joint_pos - encoder_bias`，等价于 `Kp * (q_target - q_physical + encoder_bias) - Kd * qdot`。
  - 本地 PACE replay 用 `measured + bias` 初始化 physical q，并用 `physical - bias` 对齐真实 encoder q，和当前 actuator 符号一致。
  - 识别参数来自 `fit_parameters_readable.json`；固定常量为 joint order、`Kp/Kd`、力矩/速度限制。
  - policy observation/action frame 与实机 encoder frame 已由人工确认一致，后续只保留 metadata/断言防回归。
  - 还需补强 loader/启动断言: finite 非 bool、manifest `kp/kd/dt/decimation/fix_root_link/joint_order`、`source_mean`、runtime action joint order、delay 配置关系。
- reward/训练收敛审核已合并:
  - 当前 PACE speed range 是 `lin_vel_x=(-0.85, 1.65)`, `lin_vel_y=(-0.45, 0.45)`, `ang_vel_z=(-1.00, 1.00)`。
  - 当前 standing env 仅 `0.03`，优雅/平滑阶段应提高到 `0.10 到 0.15`。
  - PACE foot order `FL, RR, FR, RL` 与 trot phase offsets `(0, 0, 0.5, 0.5)` 是匹配的。
  - 现有 `pace_hip_abduction_symmetry` 只约束髋外展，不足以防止整腿动作特化。
  - 训练应先 elegance/base gait，再 speed no-impact，再 gait-gated speed，最后 robustness。

## 2026-07-28 执行结果

已完成两段继续训练:

1. 从旧 `model_3897.pt` 继续 Stage 1/2，对称、平滑、速度上限扩展到 `1.90 m/s`。
   - run: `logs/rsl_rl/gogo_a1_pace_paper_flat_speed_impact_v0/2026-07-28_02-42-20_pace_sym_smooth_speed_from3897_20260728`
   - 产物: `model_4496.pt`
2. 从 `model_4496.pt` 继续 Stage 3，加入通用四足随机足端阻力。
   - run: `logs/rsl_rl/gogo_a1_pace_paper_flat_speed_impact_v0/2026-07-28_03-09-24_pace_foot_resistance_from4496_20260728`
   - 产物: `model_4500.pt` 到 `model_4995.pt`

最终推荐 checkpoint:

```text
logs/rsl_rl/gogo_a1_pace_paper_flat_speed_impact_v0/2026-07-28_03-09-24_pace_foot_resistance_from4496_20260728/model_4900.pt
```

选择原因:

- `model_4900.pt` 不是最后一个 checkpoint，但在干净步态、扰动稳定性、action 高频和平衡对称上最均衡。
- 末期 `4950/4995` 没有摔倒，但 action 高频和髋镜像误差略差，训练日志末期 base contact 也更高，不作为首选。

关键评估结果:

```text
Clean 0.35 m/s, 16 env, 240 steps, seed 42
old model_3897: body_vx=0.3336, action_delta=0.3522, action_jerk=0.4155, hip_mirror=0.2526, joint_sym=0.6365, done=0
model_4496:    body_vx=0.3461, action_delta=0.2892, action_jerk=0.2999, hip_mirror=0.0500, joint_sym=0.4066, done=0
model_4900:    body_vx=0.3424, action_delta=0.2767, action_jerk=0.2767, hip_mirror=0.0436, joint_sym=0.4032, done=0
model_4950:    body_vx=0.3389, action_delta=0.2769, action_jerk=0.2839, hip_mirror=0.0423, joint_sym=0.4036, done=0
model_4995:    body_vx=0.3444, action_delta=0.2793, action_jerk=0.2879, hip_mirror=0.0442, joint_sym=0.4048, done=0

Disturbed 0.35 m/s, 32 env, 360 steps, seed 44, body impact + random foot resistance every 0.6s
model_4496: body_vx=0.3508, action_delta=0.4572, action_jerk=0.6956, hip_mirror=0.0686, joint_sym=0.3987, done=0
model_4900: body_vx=0.3461, action_delta=0.4402, action_jerk=0.6640, hip_mirror=0.0571, joint_sym=0.3958, done=0
model_4950: body_vx=0.3481, action_delta=0.4431, action_jerk=0.6669, hip_mirror=0.0584, joint_sym=0.4012, done=0
model_4995: body_vx=0.3507, action_delta=0.4462, action_jerk=0.6740, hip_mirror=0.0595, joint_sym=0.4016, done=0

High-speed clean eval for selected model_4900, 16 env, 240 steps, seed 42
command_x=1.00: body_vx=1.0011, done=0
command_x=1.60: body_vx=1.5936, done=0
command_x=1.85: body_vx=1.8400, done=0
command_x=1.90: body_vx=1.8914, done=0
```

交付判断:

- `model_4900.pt` 相比旧 `model_3897.pt`，干净 0.35 m/s 下髋外展镜像误差从 `0.2526` 降到 `0.0436`，action delta RMS 从 `0.3522` 降到 `0.2767`。
- 相比 `model_4496.pt`，`model_4900.pt` 在足端阻力扰动下仍无摔倒，并进一步降低 action 高频与髋外展不对称。
- 高速回归达到当前 `1.90 m/s` 上限且无 done，但高速下 action/joint velocity 明显升高，实机部署应先从 `0.35/1.0/1.6` 递进，不直接上 `1.90`。
