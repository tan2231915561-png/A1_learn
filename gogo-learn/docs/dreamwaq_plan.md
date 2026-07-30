# DreamWaQ 复现计划与审核记录

日期: 2026-06-14
目标: 在当前 A1 IsaacLab / RSL-RL 工程中实现 DreamWaQ 思想的只靠本体感知部署策略。

## 论文结论

论文: DreamWaQ: Learning Robust Quadrupedal Locomotion With Implicit Terrain Imagination via Deep Reinforcement Learning, arXiv:2301.10602。

我反复核对后的关键点如下:

- DreamWaQ 不是先训练 teacher 再 behavior cloning student。它使用 asymmetric actor-critic: actor 只看历史本体感知，critic 在训练时看 privileged state。
- Actor 输入是 `o_t^H`, CENet 估计的 body velocity `v_t` 和 latent context `z_t`。部署时没有 height map、相机、LiDAR、真值 base linear velocity。
- Critic 输入是当前本体感知 `o_t`、真值 body velocity `v_t`、随机扰动 `d_t`、height scan `h_t`。height scan 只用于训练 critic，不给部署 actor。
- CENet 是共享 encoder + 两个 head: 一个 MSE 估计 body velocity，另一个 beta-VAE 重建下一帧本体感知，用 KL 约束 latent。
- AdaBoot 根据 domain-randomized env 的 episodic reward CV 调节 bootstrapping 概率: `p_boot = 1 - tanh(CV(R))`。早期奖励波动大时少用 estimator 输出，策略稳定后更多使用 estimator 输出提升鲁棒性。
- 论文仿真: 4096 agents, PPO 1000 iterations, 50 Hz policy/CENet, 200 Hz PD, A1, Kp=28, Kd=0.7。地形包括 smooth/rough/discretized/stairs，坡度 curriculum 到 22 度。

## 实现边界

本仓库里能马上完成:

- 实现 DreamWaQ actor/critic/CENet 网络和 CENet loss。
- 实现 RSL-RL PPO auxiliary loss 接入，包括 velocity estimation loss、VAE reconstruction loss、KL loss、AdaBoot 概率计算和日志。
- 增加 IsaacLab 任务: actor 只接历史本体感知；critic 接本体感知、base linear velocity、height scan。
- 增加粗糙地形 curriculum/domain randomization/reward 配置，作为论文方法的最小复现环境。
- 增加 smoke test: 纯 PyTorch 形状/梯度测试、IsaacLab 短训练入口、play 入口。

不能在单次会话里诚实宣称完成:

- 训练到论文级收敛性能。
- 证明“各种地形完美奔跑”。
- 真机 zero-shot sim-to-real 验证。
- 430 m / 465 m 户外长距离测试、湿滑楼梯、山路、过热鲁棒性统计。

这些必须靠长时间 GPU 训练、系统评估和真机安全验证。代码会提供完整入口，但结果必须以真实训练日志和评估数据为准。

## 架构计划

1. 核心模型
   - `gogo_learn/dreamwaq/model.py`
   - `ContextAidedEstimator`: 输入历史本体感知，输出 estimated velocity、latent context、next observation reconstruction、KL 项。
   - `DreamWaQPolicyCore`: 使用 `current_obs + selected_velocity + latent` 输出 12 维 joint residual action mean。
   - `DreamWaQValueCore`: 使用 critic privileged observation 输出 value。
   - `DreamWaQActorCritic`: RSL-RL 兼容接口，保留 `act/evaluate/act_inference/get_actions_log_prob`。

2. PPO 接入
   - `gogo_learn/dreamwaq/rsl_rl.py`
   - `DreamWaQPPO` 继承 RSL-RL PPO，update 时叠加 CENet loss。
   - rollout collection 期间保持和 RSL-RL 原有 storage 兼容。
   - mini-batch update 内对 `obs_batch` 计算:
     - `L_est = MSE(v_pred, v_gt)`
     - `L_rec = MSE(o_next_hat, o_next)`
     - `L_kl = KL(q(z|o^H) || N(0, I))`
     - `L_CE = est_coef * L_est + rec_coef * L_rec + beta * L_kl`
   - AdaBoot:
     - 用最近 completed episode reward 估计 CV。
     - `p_boot` 随 CV 更新。
     - 训练 actor 时按 `p_boot` 在 estimator velocity 和 critic 真值 velocity 间采样，早期降低 estimator 噪声伤害。

3. IsaacLab 任务
   - `GogoA1DreamWaQObservationsCfg`
   - `policy`: projected gravity, base angular velocity, velocity command, joint pos, joint vel, last action，历史长度 H=5。
   - `critic`: policy 当前帧可见量 + base linear velocity + height scan。
   - 不给 policy height scan；不把 base linear velocity 放入 policy observation。
   - 使用 A1 rough terrain generator，开启 terrain curriculum。

4. 训练入口
   - 新任务 `Gogo-A1-DreamWaQ-Rough-v0` 和 Play 任务。
   - 训练脚本 import/注册自定义 RSL-RL class 到 `rsl_rl.runners.on_policy_runner` 的 eval namespace。
   - 新脚本 `training/train_dreamwaq.py` 用环境变量包装短跑和正式训练。

5. 验证
   - 本地无 IsaacLab Python 时，至少做语法级检查。
   - 有 IsaacLab 时:
     - `isaaclab.sh -p training/smoke_dreamwaq.py`
     - `GOGO_TASK=Gogo-A1-DreamWaQ-Rough-v0 GOGO_MAX_ITERATIONS=2 GOGO_NUM_ENVS=64 python3 training/train_dreamwaq.py`
     - 确认 loss 中出现 `cenet_estimation`, `cenet_reconstruction`, `cenet_kl`, `adaboot_probability`。

## 审核回合

### 自审 1: 论文结构

已确认论文核心公式:

- `o_t = [omega_t, g_t, c_t, theta_t, theta_dot_t, a_{t-1}]`
- `s_t = [o_t, v_t, d_t, h_t]`
- CENet: `L_CE = L_est + L_VAE`
- AdaBoot: `p_boot = 1 - tanh(CV(R))`

实现中保留 gait phase 是本仓库现有部署约束和控制先验，但 DreamWaQ 原文 observation 公式没有 gait phase。DreamWaQ 任务默认不把 gait phase 放入 policy，以避免把现有 trot policy 伪装成论文方法。

### 自审 2: 和前人方法比较

- RMA/AdaptationNet: teacher-student 或 adaptation module，容易受 teacher performance 上限约束。
- EstimatorNet: 同步估计 body velocity，但缺少 context/forward-backward dynamics 约束。
- DreamWaQ: CENet 通过 VAE latent 和 next observation reconstruction 让 encoder 学到环境上下文；critic 的特权信息通过 asymmetric actor-critic 间接塑形 actor。

因此实现重点不是再做 teacher distillation，而是让 PPO、critic 特权信息、CENet 同步训练。

### 外部审阅 1: 论文到工程清单

审阅意见已收到并采纳:

- 论文/公开实现的 deployable 单帧 observation 是 45 维，不含本仓库已有 gait phase。
- 当前实现不把 gait phase 放入 DreamWaQ 任务，避免把现有 trot prior 混入论文方法。
- 公开实现使用 `num_observation_history = 5`，工程上按 5 帧滚动窗口处理。
- CENet VAE decoder 使用 `z + v` 重建 next observation，不应把 current observation 作为 shortcut。
- 必须保留“不能声称真机和论文级收敛”的边界。

### 外部审阅 2: RSL-RL 接入风险

审阅意见已收到并采纳:

- `OnPolicyRunner` 直接在 `rsl_rl.runners.on_policy_runner` 模块里 `eval(class_name)`，所以自定义 `DreamWaQActorCritic` 和 `DreamWaQPPO` 必须注入该模块 globals。
- 不给现有任务的整个 policy group 加 history；新增 DreamWaQ 专用 observation group。
- height scanner 只恢复到 critic，并在 `super().__post_init__()` 后手动设置 update period。
- smoke test 必须覆盖 class visibility、rollout+update、checkpoint load、inference。

## 风险清单

- RSL-RL `OnPolicyRunner` 使用 `eval(class_name)`，自定义类必须注入其模块 namespace。
- IsaacLab observation history 是 oldest-to-newest；CENet 输入需要明确按这个顺序 reshape。
- `critic` 的 height scan 是训练特权信息，play/export 时不能被 actor 使用。
- 如果 current obs 与 history obs 同时存在，actor 不应重复读取 exteroception。
- 长时间训练可能暴露 reward/curriculum 不足，这需要通过日志迭代，不应在代码完成时宣称完美。

## 实现与验证记录

已实现:

- DreamWaQ 核心网络: `ContextAidedEstimator`, `DreamWaQPolicyCore`, `DreamWaQValueCore`, `DreamWaQActorCritic`。
- RSL-RL 接入: `DreamWaQPPO`、保存 next observation 的 rollout storage、CENet auxiliary loss、AdaBoot 概率。
- IsaacLab 任务: `Gogo-A1-DreamWaQ-Rough-v0` 和 `Gogo-A1-DreamWaQ-Rough-Play-v0`。
- 训练入口: `training/train_dreamwaq.py`。
- smoke 入口: `training/smoke_dreamwaq.py`。
- 单元测试: `tests/test_dreamwaq_model.py`。

已验证:

- `python3 -m py_compile ...` 通过。
- IsaacLab Python 下 `python -m unittest tests.test_dreamwaq_model` 通过。
- `training/smoke_dreamwaq.py --task Gogo-A1-DreamWaQ-Rough-v0 --num_envs 4 --headless --device cuda:0` 通过，loss 包含 `cenet_estimation`, `cenet_reconstruction`, `cenet_kl`, `adaboot_probability`。
- 1 iteration 训练通过，生成 smoke checkpoint:
  `/home/cb/IsaacLab/logs/rsl_rl/dreamwaq_smoke/2026-06-14_02-00-51_smoke2/model_0.pt`
- Play/export 通过，部署 actor 只接收 225 维历史本体感知，导出:
  `/home/cb/IsaacLab/logs/rsl_rl/dreamwaq_smoke/2026-06-14_02-00-51_smoke2/exported/policy.pt`
  `/home/cb/IsaacLab/logs/rsl_rl/dreamwaq_smoke/2026-06-14_02-00-51_smoke2/exported/policy.onnx`

当前验证边界:

- smoke checkpoint 只证明训练、loss、checkpoint、inference、JIT/ONNX export 链路跑通。
- 它不是收敛策略，不能代表论文中的最终性能。
- 正式结果需要按 4096 env、约 1000 iterations 或更长训练后，用独立 rough/stair/slope/discrete terrain evaluation 统计验证。

## 训练诊断记录

### 2026-06-14 GUI / 站立策略诊断

用户要求打开 GUI 后，warm-up checkpoint 在画面中基本不动。停止 GUI 后做无渲染定量评估，确认这不是渲染或窗口问题:

- `Gogo-A1-DreamWaQ-Warmup-Play-v0`, `model_599.pt`, 固定 `command_x=0.35`, 600 steps。
- 结果: `base_vx_mean = 0.0004 m/s`, `final_dx_mean = -0.001 m`, `done_rate = 0`。

结论: 旧 warm-up 策略学到了稳定站立，而不是学到前进。不能继续把它当作有效初始化。

### 2026-06-14 Observation History 审核

进一步核对 IsaacLab observation manager 输出，发现 flatten history 是 term-major:

- `base_ang_vel: 15`
- `projected_gravity: 15`
- `velocity_commands: 15`
- `joint_pos: 60`
- `joint_vel: 60`
- `actions: 60`

原实现直接取 `history[:, -45:]` 会拿到最近几帧 action 的尾部，而不是论文中的当前本体观测 `o_t`。已修正为先把 term-major history 重排成 frame-major history，再送入 CENet / actor。新增单元测试覆盖该排列。

### 2026-06-14 FlatStart 诊断

引入平地 FlatStart 阶段后，100 iteration probe 能保持不摔:

- 最后训练日志: `mean_episode_length = 1000`, `base_contact = 0.1288`, `time_out = 0.8712`。

但对 `model_99.pt` 做确定性评估仍显示几乎不前进:

- `Gogo-A1-DreamWaQ-FlatStart-Play-v0`, 固定 `command_x=0.35`, 600 steps。
- 结果: `base_vx_mean = 0.0083 m/s`, `final_dx_mean = 0.0238 m`, `done_rate = 0`。

结论: FlatStart 已解决“马上摔倒”，但还没有解决“确定性策略走起来”。训练日志里的 episode length 不能单独作为成功指标；必须同时看固定命令下的速度和位移。

下一步按腿式 RL/DreamWaQ 的课程逻辑处理: 先让平地 locomotion prior 成立，再逐级恢复 rough terrain、domain randomization、critic privileged height scan。为避免站立局部最优，FlatStart 已收紧速度跟踪 `std`，提高 forward velocity reward 和 commanded-stuck penalty，并减小过强的姿态/动作保守项。

### 2026-06-14 证据链复核与回滚

用户要求后续行动必须来自论文和可靠实现，不再凭经验调参。已重新核对:

- DreamWaQ 论文 Table I 明确 reward 表中的 `x/y/z` 定义在机器人 body frame，而不是 world frame。
- DreamWaQ 论文中 `Lest = MSE(v_pred, v_t)`，其中 `v_t` 是 simulator ground-truth body velocity。
- DreamWaQ 论文中 CENet 重建目标是 `o_{t+1}`，AdaBoot 使用 episodic reward CV 控制 bootstrapping 概率。
- 公开实现 `Manaro-Alpha/DreamWaQ` commit `c8a6709d9f4437d3146a0a392ca26838b87e5864` 中，`base_lin_vel` 先由 world velocity 旋转到 body frame，再用于 privileged observation 和 tracking reward。

基于这些证据，撤回上面“强 forward/stuck shaping”的经验性尝试，不作为后续训练依据。`flatstart_rewardfix_probe_120` 已证伪:

- 训练后期 `base_contact = 1.0`。
- 录制视频: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_flat_start_v0/2026-06-14_03-14-05_flatstart_rewardfix_probe_120/videos/play/rl-video-step-0.mp4`
- 抽帧确认机器人低趴/失稳: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_flat_start_v0/2026-06-14_03-14-05_flatstart_rewardfix_probe_120/videos/play/rl-video-step-0/frame_0159.png`

### 2026-06-14 两个外部审查结论

外部只读审查 1 和 2 均指出以下优先级:

1. CENet latent 在 rollout 与 PPO update 中不一致。RSL-RL rollout 使用 `torch.inference_mode()`，旧实现的 `reparameterize()` 在无梯度时返回 `mu`，但 update 时重新采样 latent，导致同一个 observation 下新 log-prob 不是同一个条件分布。小脚本验证: 修复前同一 obs 的 `rollout_vs_update_abs_mean = 0.103687`, `update_repeat_abs_mean = 0.159524`, deterministic 路径为 0。
2. CENet velocity target 不应来自带噪 critic obs。旧配置给 critic `base_lin_vel` 加了 `Unoise(-0.1, 0.1)`，这污染了论文中的 simulator ground-truth body velocity target。
3. `forward_velocity_reward` / `commanded_stuck_penalty` 用 world-x 与论文 body-frame reward 定义不一致。已改成 `root_lin_vel_b[:, 0]`。
4. terminal `next_obs` 未 mask 会污染 CENet reconstruction，但它不是 eval `done_rate=0` 仍不动的直接原因；后续训练稳定后再补 mask。
5. `feet_air_time.threshold=0.5` 不能凭经验改，因为公开 DreamWaQ/legged_gym 实现也使用 0.5 air-time 逻辑。后续必须先看真实 foot air-time 分布和 reward 日志。

已按证据修正:

- Actor/PPO 路径使用 deterministic CENet context；随机 reparameterization 只保留在 CENet auxiliary loss 中。
- Critic `base_lin_vel` 去掉 observation noise，作为干净 velocity target。
- Forward/stuck 辅助项改成 body-frame，并在 FlatStart 中权重置 0，避免未被论文支持的额外 shaping 影响诊断。
- FlatStart 奖励恢复到论文 Table I / 公开实现支持的尺度族: linear tracking、yaw tracking、z velocity、xy angular velocity、orientation、base height、dof acc、joint power、action rate、smoothness、power distribution、feet air time。
- Play/export 修复 TorchScript 路径，并在 wrapper 增加 `GOGO_SKIP_EXPORT=1` 只用于诊断录制。

已验证:

- `python -m unittest tests.test_dreamwaq_model` 通过，新增同 observation actor mean deterministic 测试。
- Play/export smoke 通过，不再因 TorchScript 类型注解失败退出。

### 2026-06-14 Post-Fix FlatStart Probe

运行 `flatstart_paperfix_probe_80`，路径:

`/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_flat_start_v0/2026-06-14_03-33-40_flatstart_paperfix_probe_80`

训练日志:

- 中途 `base_contact` 一度接近 0.95。
- 后期恢复到 `time_out ≈ 0.91`, `base_contact ≈ 0.09`, `mean_episode_length ≈ 882`。
- 说明实现修正后没有像 `flatstart_rewardfix_probe_120` 那样彻底崩溃，但还不能说明确定性部署会走。

固定命令评估:

- checkpoint: `model_79.pt`
- `command_x=0.35`, 600 steps, 16 envs
- `base_vx_mean = 0.0175 m/s`
- `final_dx_mean = 0.0333 m`
- `done_rate = 0`

随后对同一 run 的 checkpoint 做 300-step 趋势评估:

| checkpoint | deterministic `base_vx_mean` | sampled `base_vx_mean` | sampled done |
| --- | ---: | ---: | ---: |
| 25 | 0.0042 m/s | 0.0770 m/s | 11/16 envs |
| 50 | 0.0056 m/s | 0.0697 m/s | 1/16 envs |
| 75 | 0.0361 m/s | 0.2077 m/s | 0/16 envs |
| 79 | 0.0387 m/s | 0.2142 m/s | 0/16 envs |

checkpoint 中的 learned action std 从 `model_0` 的 mean `0.6014` 降到 `model_79` 的 mean `0.3571`。这说明训练中的 stochastic action 已经能诱发前向步态雏形，但 deterministic mean action 仍没有把该步态吸收进去。

结论: 该 checkpoint 不摔，但 deterministic deployment 仍基本不前进。不能进入正式长训。下一步要解释“训练 stochastic action / tracking 项提升，但 deterministic deployment 不动”的差异，优先检查:

- 训练中的 stochastic action 与 deterministic mean action 差异。
- training command distribution 与 fixed command eval 是否一致。
- policy action mean 是否收敛到近似站立，但训练依靠 action noise 获得 tracking reward。
- 终止/timeout 统计是否混入 reset 后短片段导致日志解释偏差。

基于 PPO/RSL-RL 常规流程，下一步允许做“受控续训”，但不能叫最终长训: 从 `model_79.pt` 继续训练，每 50-100 iterations 固定命令评估 deterministic 与 sampled 两条曲线。只有 deterministic `base_vx_mean` 明显跟随 sampled 上升，并且 `done_rate` 维持接近 0，才继续扩大到论文级 4096 env / 1000 iterations / rough terrain curriculum。

### 2026-06-14 FlatStart Controlled Resume

从 `flatstart_paperfix_probe_80/model_79.pt` 继续 200 iterations，未使用 action std / entropy 人工 override，路径:

`/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_flat_start_v0/2026-06-14_03-42-43_flatstart_paperfix_resume_200`

训练末段:

- `mean_episode_length = 1000`
- `time_out ≈ 0.9985`
- `base_contact ≈ 0.0015`
- learned action std 从约 `0.36` 降到约 `0.15`
- `track_lin_vel_xy_exp ≈ 0.974`

固定 `command_x=0.35`、300 steps、16 envs:

| checkpoint | deterministic `base_vx_mean` | sampled `base_vx_mean` | done |
| --- | ---: | ---: | ---: |
| 100 | 0.2786 m/s | 0.3230 m/s | 0 |
| 150 | 0.3402 m/s | 0.3539 m/s | 0 |
| 200 | 0.3517 m/s | 0.3605 m/s | 0 |
| 250 | 0.3375 m/s | 0.3345 m/s | 0 |
| 278 | 0.3559 m/s | 0.3548 m/s | 0 |

结论: “GUI 中不动”不是正常最终行为；它来自前序 checkpoint 训练不足且 deterministic mean 尚未吸收 stochastic gait。受控续训后，FlatStart deterministic 策略已经能在 body-frame 速度上跟踪 0.35 m/s，且 sampled/deterministic gap 基本闭合。下一阶段可以从 `model_278.pt` 进入 rough terrain curriculum，但还不能宣称 DreamWaQ 论文复现完成，因为 rough terrain、domain randomization、CENet terrain context 和最终部署导出还未完成长训验证。

同轮审查还发现 AdaBoot mask 在 rollout 与 update 中重新采样，会让 PPO old/new log-prob 比较的条件变量不一致。已修复:

- `DreamWaQRolloutStorage` 保存 rollout 时的 `adaboot_use_estimator_mask`。
- `DreamWaQPPO.update()` 复用 minibatch 中的 mask，不再重新采样。
- 新增单元测试 `test_rollout_storage_preserves_adaboot_mask`。

验证:

- `python -m unittest tests.test_dreamwaq_model`: 6 tests OK。
- `training/smoke_dreamwaq.py --task Gogo-A1-DreamWaQ-FlatStart-v0 --num_envs 4 --headless --device cuda:0`: 通过。

### 2026-06-14 Rough Transfer / Warmup 复核

从 FlatStart `model_278.pt` 直接恢复到 full Rough 的 `rough_from_flat278_probe_300` 已证伪，不作为后续训练主线:

- 训练中 `base_contact` 快速升到约 `0.98-1.0`，terrain curriculum 降到接近 0。
- 录制视频路径: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_rough_v0/2026-06-14_03-52-20_rough_from_flat278_probe_300/videos/play/rl-video-step-0.mp4`
- 抽帧确认机器人低趴/近似失稳。

已根据公开 DreamWaQ A1 和 IsaacLab A1 rough 配置修正 DreamWaQ rough action scale:

- 公开 DreamWaQ A1: `action_scale = 0.25`。
- IsaacLab A1 rough 默认 action scale: `0.25`。
- 本仓库 DreamWaQ FlatStart/Warmup/Forward/Rough 均改为 `_apply_dreamwaq_action_scale()`，不再使用部署用 hip/thigh/calf 非均匀 scale。

修正 action scale 后，FlatStart `model_278.pt` 在 `Forward-Play` 固定 `command_x=0.35` 可达 `base_vx_mean = 0.3397 m/s`，但在粗糙地形仍有少量 done。Hooke 只读审查结论: 不应直接进入 full Rough 长训，应先 EasyRough/课程过渡，只降低 terrain/domain 难度，reward/action scale 优先保持 DreamWaQ/公开实现风格。

Warmup 续训 `warmup_from_flat278_paper_rewards_200` 已结束，但不作为主线继续:

- 训练后期 `time_out ≈ 0.99`, `base_contact ≈ 0.01`, `track_lin_vel_xy_exp ≈ 0.83`。
- 固定 `command_x=0.35` 评估 `model_477.pt`: deterministic `base_vx_mean = 0.0112 m/s`, sampled `0.0168 m/s`, privileged velocity `0.0116 m/s`。
- 同一评估脚本评 FlatStart `model_278.pt`: `base_vx_mean = 0.3558 m/s`，因此评估脚本不是根因。
- 视频抽帧路径: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_warmup_v0/2026-06-14_04-01-06_warmup_from_flat278_paper_rewards_200/videos/play/warmup_model477_frame_150.png`，视觉确认不是摔倒，而是基本不前进。
- Warmup 命令分布 `rel_standing_envs=0.20`, `lin_vel_x=(-0.25, 0.45)`, `lin_vel_y=(-0.20, 0.20)`。按 DreamWaQ/legged_gym 的 `exp(-error/sigma)` tracking 形式，站立不动在该分布上的期望 linear tracking 约 `0.83`，与训练日志吻合；这解释了“日志高但固定前向命令不走”的矛盾。

下一步采用 `Gogo-A1-DreamWaQ-Forward-v0` 作为 EasyRough 过渡:

- 从可走的 FlatStart `model_278.pt` 恢复。
- 使用 `GOGO_LOAD_OPTIMIZER=0`，只继承 policy/value/CENet 参数，不继承 FlatStart optimizer 状态。
- 保持 action scale `0.25`、论文/公开实现支持的 reward 家族、无 forward/stuck shaping 权重。
- 保持正向命令 `lin_vel_x=(0.28, 0.55)`、`rel_standing_envs=0.0`，避免 Warmup 站立局部最优。
- 只降低 terrain/domain 难度，待 fixed command done 率低且 `base_vx` 跟踪稳定后，再逐步提高 terrain 初始等级并进入 full Rough。

### 2026-06-14 Forward 迁移失稳根因复核

按用户要求，后续判断必须来自论文、公开实现和可观察证据。已完成一次外部只读审查和本地复核:

- 论文公式中 CENet 重建目标是同一条时间序列的 `o_{t+1}`。
- IsaacLab `ManagerBasedRLEnv.step()` 在 done 后先 reset，再计算并返回 observation。
- 因此本仓库原先把 `env.step()` 返回的 `obs` 无条件作为 `next_obs`，会在 terminal transition 上把新 episode 初始状态误当成旧 episode 的下一帧监督。
- 公开 DreamWaQ 代码没有显式保存 IsaacLab 语义下的 reset 后 `next_obs`，其 autoencoder target 是当前 `obs_batch`，所以没有同样的跨 episode 污染路径。

已修复:

- `DreamWaQRolloutStorage` 新增 `next_observation_mask`，默认用 `~done` 屏蔽 terminal transition。
- `DreamWaQActorCritic.cenet_loss()` 将该 mask 传入 CENet reconstruction loss。
- 新增单元测试 `test_next_observation_mask_excludes_done_transitions`。

验证:

- `python -m py_compile gogo_learn/dreamwaq/model.py gogo_learn/dreamwaq/storage.py gogo_learn/dreamwaq/rsl_rl.py tests/test_dreamwaq_model.py` 通过。
- `isaaclab.sh -p -m unittest tests.test_dreamwaq_model`: 7 tests OK。
- `training/smoke_dreamwaq.py --task Gogo-A1-DreamWaQ-Forward-v0 --num_envs 8 --headless --device cuda:0` 通过。

但该修复不是全部根因。进一步做了最小对照:

- 从 FlatStart `model_278.pt` 恢复到 Forward，`GOGO_LR=1e-3`，即使关闭 CENet auxiliary loss，只做一次 PPO update，固定 `command_x=0.35` 也从 `base_vx≈0.298, done=0/16` 变成 16/16 done。
- 同样的一次 PPO-only update 在 FlatStart 任务中也会破坏 deterministic eval。
- TensorBoard 显示第一次 update 后 adaptive KL 已将 logged learning rate 降到 `1e-5`，但第一轮内的实际参数变化已发生；actor core 若干层相对变化达到约 10%，足以破坏已有 gait。

低学习率对照:

- FlatStart, PPO-only, `GOGO_LR=1e-5`, 1 update 后固定 `command_x=0.35`: `base_vx_mean=0.343`, `done=0/16`。
- Forward, 保留 CENet auxiliary + terminal mask, `GOGO_LR=1e-5`, 20 iterations 后:
  - run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_forward_v0/2026-06-14_04-42-11_forward_low_lr_maskfix_probe_20`
  - checkpoint: `model_297.pt`
  - training `base_contact`: 从 `0.0` 到 `0.0488`，没有出现之前的 `0.99` 坍塌。
  - training reward: 从 `0.038` 到 `9.494`，episode length 从 `11.67` 到 `421.87`。
  - CENet reconstruction loss 从 `1.015` 降到 `0.563`。
  - 固定 `command_x=0.35`、Forward-v0、300 steps、16 envs: `base_vx_mean=0.3031`, `done=0/16`。
  - 视频: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_forward_v0/2026-06-14_04-42-11_forward_low_lr_maskfix_probe_20/videos/play/rl-video-step-0.mp4`
  - 抽帧: `.../frames_model297/frame_060.png`, `.../frames_model297/frame_150.png`，未见翻倒/躺地。

结论:

- `1e-3` 是 DreamWaQ 论文从头训练时的 PPO 学习率；在本工程“从已收敛 FlatStart checkpoint 迁移到 Forward/EasyRough”时，首轮 update 太大，会破坏已学 gait。
- 继续训练应从 `forward_low_lr_maskfix_probe_20/model_297.pt` 开始，用 `GOGO_LOAD_OPTIMIZER=0` 和低学习率继续，并每 50-100 iterations 做固定命令 eval 与视频抽帧。
- 若 `base_contact` 快速超过约 `0.2` 或 fixed-command done 明显上升，应立即停止并截图/复盘，不应继续长训。

### 2026-06-14 Forward 低学习率续训 100 iter 结果

继续从 `forward_low_lr_maskfix_probe_20/model_297.pt` 恢复，用 `GOGO_LOAD_OPTIMIZER=0` 和 `GOGO_LR=1e-5` 跑 `Gogo-A1-DreamWaQ-Forward-v0` 100 iterations:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_forward_v0/2026-06-14_04-45-17_forward_low_lr_maskfix_resume_100`
- checkpoint: `model_396.pt`
- training reward: `0.0219 -> 21.688`
- training episode length: `10.57 -> 995.95`
- training `base_contact`: `0.0 -> 0.0142`
- curriculum terrain level: `0.980 -> 1.239`
- policy std: `0.1608 -> 0.2057`

固定命令定量评估:

- task: `Gogo-A1-DreamWaQ-Forward-v0`
- checkpoint: `model_396.pt`
- command: `x=0.35, y=0.0, yaw=0.0`
- 16 envs, 300 steps, deterministic inference
- `base_vx_mean=0.4540`, `base_vx_std=0.1408`, `envs_with_done=0/16`

GUI/视频复核:

- 为避免 play 默认随机命令造成误判，`training/isaaclab_play.py` 增加只影响回放的 `GOGO_PLAY_COMMAND_X/Y/YAW` 固定命令开关。
- 视频: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_forward_v0/2026-06-14_04-45-17_forward_low_lr_maskfix_resume_100/videos/play/rl-video-step-0.mp4`
- 抽帧: `.../frames_model396_fixed_cmd/frame_060.png`, `.../frame_150.png`
- 视觉确认机身保持站姿，在地形网格上移动；未见前一阶段的趴地/翻倒。

解释用户观察到“GUI 里好像没动”的最可能原因:

- 官方 play 默认使用环境随机命令，不固定 `command_x`，且相机较远；这会让轻微位移和随机命令变化不易观察。
- 当前固定命令评估和视频帧均显示 `model_396.pt` 已能在 Forward/EasyRough 任务中稳定前进。
- 但这还不是完整 DreamWaQ rough 复现。terrain curriculum 平均等级只有约 `1.24`，下一阶段应继续提升 terrain 难度，而不是直接声称“各种地形完美跑起来”。

Rough-Play 外部验证:

- 用同一个 `model_396.pt` 在 `Gogo-A1-DreamWaQ-Rough-Play-v0` 做固定 `command_x=0.35` 评估。
- 结果: `base_vx_mean=0.3051`, `base_vx_std=0.2733`, `envs_with_done=5/16`, `done_rate_per_step_env=0.001042`。
- 解释: 策略已经能在 full Rough play 地形上部分前进，但稳定性不足；不能直接宣称 full Rough 复现完成。

下一步:

- 按 DreamWaQ/legged_gym 地形 curriculum 思路，先做 full Rough 的低学习率短探针，而不是直接长训。
- 使用 `model_396.pt`、`GOGO_LOAD_OPTIMIZER=0`、`GOGO_LR=1e-5`，先跑 25 iterations。
- 继续条件: training `base_contact < 0.2` 且固定命令评估 `envs_with_done` 不高于 Rough-Play 基线。
- 停止/改阶段条件: `base_contact` 快速升高到约 `0.2` 以上、episode length 坍塌、或固定命令 done 显著上升；届时应新增介于 Forward 和 Rough 之间的 terrain/domain randomization stage，而不是继续 full Rough。
- 曾尝试唤起旁路 agent 做只读复核，但当前 agent 线程池已满，无法新增；后续若仍卡住，先截图/视频确认姿态，再复用或关闭已有 agent。

### 2026-06-14 Full Rough 直接迁移探针失败

按上面的停止条件，从 Forward `model_396.pt` 直接进入 `Gogo-A1-DreamWaQ-Rough-v0` 做 25 iteration 低学习率探针:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_rough_v0/2026-06-14_04-53-53_rough_low_lr_probe_25`
- checkpoint: `model_420.pt`
- training `base_contact`: `0.0635 -> 0.9645`
- episode length: `23.06 -> 108.84`
- terrain level: `3.487 -> 0.648`
- 结论: 第二个 update 后 `base_contact` 已超过 `0.5`，满足停止条件，full Rough 直接迁移失败。

截图/视频复核:

- 视频: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_rough_v0/2026-06-14_04-53-53_rough_low_lr_probe_25/videos/play/rl-video-step-0.mp4`
- 抽帧: `.../frames_model420_fixed_cmd/frame_100.png`
- 视觉确认机器人在粗块状地形上低趴/姿态异常，和 `base_contact` 指标一致。

配置复核:

- 公开 DreamWaQ/legged_gym 默认使用 terrain curriculum；`max_init_terrain_level=5` 是从头大规模训练时的起始分布。
- 公开 DreamWaQ/legged_gym base reward 中 termination scale 为 `-0.0`，`feet_air_time=0.1`，并用 only-positive reward 避免早期 termination 主导。
- 本仓库 full Rough 当前含 `termination_penalty=-25.0`、`feet_air_time=0.01`、外力/推扰/actuator gain 随机化、宽命令范围；这和 Forward 稳定阶段不是同一奖励面/难度面。
- 因此下一步不应继续 full Rough，而应增加中间地形阶段，只逐步放开 terrain/domain randomization，保持 DreamWaQ reward 家族和本体观测结构不变。

### 2026-06-14 MidRough 中间阶段

已新增:

- task: `Gogo-A1-DreamWaQ-MidRough-v0`
- play task: `Gogo-A1-DreamWaQ-MidRough-Play-v0`
- runner experiment: `gogo_a1_dreamwaq_midrough_v0`
- 设计: 继承 Forward 的 DreamWaQ 观测、CENet/AdaBoot/PPO、reward 权重；地形从 Forward/EasyRough 提升到 5 rows/12 cols、`max_init_terrain_level=1`，命令范围扩到 `x=(0.20,0.75), y=(-0.20,0.20), yaw=(-0.35,0.35)`，暂不启用 full Rough 外力/推扰/actuator gain 随机化。

验证:

- `python -m py_compile isaaclab_ext/a1_locomotion/env_cfg.py isaaclab_ext/a1_locomotion/__init__.py isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py` 通过。
- `training/smoke_dreamwaq.py --task Gogo-A1-DreamWaQ-MidRough-v0 --num_envs 8 --headless --device cuda:0` 通过。
- Forward `model_396.pt` 在 `MidRough-Play` 固定 `command_x=0.35`: `base_vx_mean=0.3135`, `envs_with_done=0/16`。

MidRough 50 iteration 探针:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_midrough_v0/2026-06-14_04-59-21_midrough_low_lr_probe_50`
- checkpoint: `model_445.pt`
- training reward: `-0.0013 -> 20.8424`
- episode length: `12.21 -> 995.72`
- `base_contact`: `0.0 -> 0.0458`, max `0.0470`
- terrain level: `1.479 -> 1.504`
- MidRough-Play fixed `command_x=0.35`: `base_vx_mean=0.3603`, `envs_with_done=0/16`
- Rough-Play fixed `command_x=0.35`: `base_vx_mean=0.3344`, `envs_with_done=5/16`

结论:

- MidRough 当前阶段稳定，但还不足以让策略在 full Rough play 分布中稳定通过。
- 继续训练应从 `midrough_low_lr_probe_50/model_445.pt` 开始，仍用 `GOGO_LOAD_OPTIMIZER=0` 和低学习率，目标是把 MidRough curriculum level 继续推高并周期性复测 Rough-Play。

MidRough 继续 100 iterations:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_midrough_v0/2026-06-14_05-01-47_midrough_low_lr_resume_100`
- checkpoint: `model_544.pt`
- training reward: `0.0091 -> 18.9627`, max `20.9916`
- episode length: `13.00 -> 989.62`
- `base_contact`: `0.0 -> 0.0413`, max `0.0413`
- terrain level: `1.477 -> 2.373`
- MidRough-Play fixed `command_x=0.35`: `base_vx_mean=0.3009`, `envs_with_done=0/16`
- Rough-Play fixed `command_x=0.35`: `base_vx_mean=0.2987`, `envs_with_done=6/16`

结论更新:

- MidRough 训练本身仍稳定，terrain level 推到约 `2.37`。
- 但 full Rough-Play 泛化没有改善，`envs_with_done` 从 `5/16` 变成 `6/16`。
- 继续盲目延长同一 MidRough 训练不是充分依据；下一步要拆分验证 full Rough 失败来自地形难度、startup actuator gain 随机化、还是训练/评估任务不一致。

Rough-Play 失败来源对照:

- 评估脚本新增只影响诊断的 `--terrain_difficulty_min/max`、`--disable_actuator_gains`、`--nominal_dynamics`。
- `model_544.pt` 在原始 Rough-Play: `envs_with_done=6/16`。
- `model_544.pt` 在 Rough-Play + nominal dynamics: `envs_with_done=7/16`。
- `model_544.pt` 在 Rough-Play + nominal dynamics + `difficulty_range=(0.0,0.45)`: `envs_with_done=3/16`。
- 结论: 主要瓶颈是 full Rough 的几何地形难度，而不是 startup actuator gain/friction/base-mass 随机化。下一步应提高中间阶段的地形几何上限，让训练逐步见到更接近 full Rough 的 stair/box/rough/slope 参数；不应靠 reward shaping 解决。

### 2026-06-14 HardRough 几何难度阶段

依据:

- DreamWaQ 论文和公开 legged_gym/DreamWaQ 实现都使用地形 curriculum，而不是把未收敛策略直接暴露到完整 rough 分布。
- IsaacLab TerrainGenerator 文档和 A1 rough 配置显示，完整 Rough-Play 的几何上限明显高于 Forward/MidRough: stair、box、random rough、slope 都会随 difficulty 增大。
- 上一轮对照显示 nominal dynamics 不能显著降低 done，降低 terrain difficulty 可以降低 done，因此优先扩展几何 curriculum。

已新增:

- task: `Gogo-A1-DreamWaQ-HardRough-v0`
- play task: `Gogo-A1-DreamWaQ-HardRough-Play-v0`
- runner experiment: `gogo_a1_dreamwaq_hardrough_v0`
- 设计: 继承 DreamWaQ 本体观测、CENet/AdaBoot/PPO 和论文/公开实现支持的 reward 权重；地形比 MidRough 更接近 full Rough，但暂不恢复外力/推扰/actuator-gain 随机化。训练地形使用 curriculum，`difficulty_range=(0.0,0.85)`，`max_init_terrain_level=2`。

验证:

- `python -m py_compile isaaclab_ext/a1_locomotion/env_cfg.py isaaclab_ext/a1_locomotion/__init__.py isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py training/evaluate_dreamwaq_locomotion.py` 通过。
- `training/smoke_dreamwaq.py --task Gogo-A1-DreamWaQ-HardRough-v0 --num_envs 8 --headless --device cuda:0` 通过。
- MidRough `model_544.pt` 在 `HardRough-Play` 固定 `command_x=0.35`: `base_vx_mean=0.3358`, `envs_with_done=2/16`。

HardRough 30 iteration 探针:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_hardrough_v0/2026-06-14_05-09-35_hardrough_low_lr_probe_30`
- checkpoint: `model_573.pt`
- training reward: `-0.0142 -> 10.4427`
- episode length: `13.62 -> 651.80`
- `base_contact`: `0.0 -> 0.0560`, max `0.0560`
- terrain level: `2.007 -> 1.556`
- HardRough-Play fixed `command_x=0.35`: `base_vx_mean=0.3224`, `envs_with_done=0/16`
- Rough-Play fixed `command_x=0.35`: `base_vx_mean=0.2805`, `envs_with_done=4/16`

截图/视频复核:

- 视频: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_hardrough_v0/2026-06-14_05-09-35_hardrough_low_lr_probe_30/videos/play/rl-video-step-0.mp4`
- 抽帧: `.../frames_model573_fixed_cmd/frame_100.png`
- 视觉确认机器人在凸块地形上保持站姿并迈步，不是前一轮 full Rough 直接迁移时的低趴/失稳状态。

结论:

- HardRough 探针没有坍塌，且 full Rough-Play 从 MidRough 的 `5-6/16` done 改善到 `4/16` done。
- 但 full Rough-Play 仍未达到稳定通过；不能宣称 DreamWaQ full rough 复现完成。
- 下一步从 `model_573.pt` 继续 HardRough 低学习率长训，并保持停止条件: training `base_contact` 若持续高于约 `0.2`、episode length 坍塌或 fixed-command Rough-Play done 上升，则先截图/评估再调整课程，不继续盲训。

HardRough 继续 100 iterations:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_hardrough_v0/2026-06-14_05-16-52_hardrough_low_lr_resume_100_from573`
- checkpoint: `model_672.pt`
- training reward: `-0.0309 -> 16.0247`, max `17.2173`
- episode length: `13.62 -> 985.25`
- `base_contact`: `0.0 -> 0.0522`, max `0.0539`
- terrain level: `2.007 -> 2.369`
- AdaBoot probability: `0.0247 -> 0.7918`
- HardRough-Play, fixed `command_x=0.35`, 64 envs, `seed=123`: `base_vx_mean=0.3107`, `envs_with_done=0/64`
- Rough-Play, fixed `command_x=0.35`, 64 envs, `seed=123`: `base_vx_mean=0.2960`, `envs_with_done=9/64`

同 seed checkpoint 复评:

| checkpoint | Rough-Play 64 envs done | `base_vx_mean` |
| --- | ---: | ---: |
| HardRough `model_573.pt` | 15/64 | 0.3329 |
| HardRough `model_600.pt` | 13/64 | 0.3246 |
| HardRough `model_625.pt` | 13/64 | 0.3322 |
| HardRough `model_650.pt` | 12/64 | 0.3203 |
| HardRough `model_672.pt` | 9/64 | 0.2960 |

结论更新:

- 之前 16 env 单次评估中 `model_672` 的 `6/16` done 主要是随机地形样本方差，不应视为确定退化。
- 但 `9/64` done 仍未达到 full Rough 稳定通过。下一步可以进入 full Rough 相关课程，但不能直接打开全部地形和扰动长训。

### 2026-06-14 Full Rough / RoughGeo 对照

Full Rough 直接探针:

- 从 HardRough `model_672.pt` 进入 `Gogo-A1-DreamWaQ-Rough-v0`，`GOGO_LR=1e-5`, `GOGO_LOAD_OPTIMIZER=0`, 25 iterations。
- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_rough_v0/2026-06-14_05-23-53_rough_from_hard672_probe_25`
- checkpoint: `model_696.pt`
- `base_contact`: `0.0541 -> 0.9263`
- terrain level: `3.496 -> 1.016`
- episode length: `23.07 -> 111.29`
- 视觉复核: `.../videos/play/frames_model696_fixed_cmd/frame_100.png`，机器人姿态低/歪，和 `base_contact` 指标一致。

结论: full Rough 训练端一次性打开高初始地形等级、外力、push 和 actuator-gain 随机化会立刻破坏当前策略，不应继续。

外部只读复核建议:

- 用 64 env 或重复评估替代 16 env 单次结论。
- 做 checkpoint 曲线、terrain difficulty 分箱、nominal dynamics/actuator gain ablation、privileged velocity 诊断。
- 优先级排序: 课程/评估分布不一致和随机地形样本方差最可能；full Rough dynamics randomization 次之；CENet/AdaBoot 需要 `--privileged_velocity` 定位；optimizer/LR、动作 std、评估脚本 bug 证据较弱。

已据此新增 `Gogo-A1-DreamWaQ-RoughGeo-v0`:

- full Rough 几何参数和 10x20 terrain grid。
- 暂不启用 external force、push、actuator-gain 随机化。
- 保持 DreamWaQ reward 家族，不增加经验性 forward/stuck shaping。
- 初始版本 `max_init_terrain_level=2`，后经对照降到 `1`。

RoughGeo `max_init_terrain_level=2` 探针:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_roughgeo_v0/2026-06-14_05-28-36_roughgeo_from_hard672_probe_25`
- training reward: `-0.1152 -> 4.4390`
- episode length: `10.33 -> 505.15`
- `base_contact`: `0.0 -> 0.2448`
- terrain level: `2.001 -> 1.367`
- RoughGeo-Play fixed `command_x=0.35`, 64 envs, `seed=123`: `envs_with_done=11/64`
- Rough-Play fixed `command_x=0.35`, 64 envs, `seed=123`: `envs_with_done=6/64`

RoughGeo `max_init_terrain_level=1` 探针:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_roughgeo_v0/2026-06-14_05-31-02_roughgeo_init1_from_hard672_probe_25`
- training reward: `-0.1169 -> 5.4244`
- episode length: `10.84 -> 514.88`
- `base_contact`: `0.0002 -> 0.1769`
- terrain level: `1.496 -> 0.936`
- RoughGeo-Play fixed `command_x=0.35`, 64 envs, `seed=123`: `envs_with_done=9/64`
- Rough-Play fixed `command_x=0.35`, 64 envs, `seed=123`: `envs_with_done=7/64`

结论:

- 去掉 full Rough 扰动后，策略不再立即坍塌，说明 full Rough 失败不是单纯模型/评估脚本错误。
- `max_init_terrain_level=1` 比 `2` 的训练稳定性更好，但两者的 full Rough-Play 仍只是小幅改善，尚未稳定通过。
- 下一步只能从 RoughGeo-init1 `model_696.pt` 短续 25 iterations，并保持停止条件: `base_contact` 不应持续超过 `0.2`，terrain level 若继续退化则停止并改为更细 difficulty 分箱课程。

RoughGeo-init1 继续 25 iterations:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_roughgeo_v0/2026-06-14_05-33-59_roughgeo_init1_resume_25_from696`
- checkpoint: `model_720.pt`
- training reward: `-0.1176 -> 5.5090`
- episode length: `10.33 -> 526.06`
- `base_contact`: `0.0 -> 0.1586`
- terrain level: `1.496 -> 0.970`
- RoughGeo-Play fixed `command_x=0.35`, 64 envs, `seed=123`: `envs_with_done=3/64`
- Rough-Play fixed `command_x=0.35`, 64 envs, `seed=123`: `envs_with_done=6/64`

诊断:

| diagnostic | Rough-Play done | 结论 |
| --- | ---: | --- |
| difficulty `(0.0,0.35)` | 4/64 | 低难度仍有少量失败，但可控 |
| difficulty `(0.35,0.70)` | 7/64 | 中高难度略差 |
| difficulty `(0.70,1.0)` | 21/64 | 高难度尾部是主要瓶颈 |
| nominal dynamics | 5/64 | dynamics 随机化不是主因 |
| disable actuator gains | 6/64 | actuator gain 不是主因 |
| privileged velocity | 11/64 | CENet velocity 估计不是主因 |

因此剩余问题主要是 actor 对 high-difficulty full rough 几何的泛化/控制能力，而不是 CENet、评估脚本或 dynamics randomization。

RoughGeoHard `difficulty_range=(0.35,1.0)` 探针:

- 新增 task: `Gogo-A1-DreamWaQ-RoughGeoHard-v0`
- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_roughgeo_hard_v0/2026-06-14_05-39-01_roughgeohard_from_roughgeo720_probe_25`
- checkpoint: `model_744.pt`
- training reward: `-0.1833 -> 1.7644`
- episode length: `10.33 -> 442.75`
- `base_contact`: `0.0 -> 0.4004`
- terrain level: `1.496 -> 0.708`

结论:

- 直接训练 `(0.35,1.0)` 高难几何仍太陡，触发停止条件，不应继续 `model_744.pt`。
- 当前主线最佳 checkpoint 是 `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_roughgeo_v0/2026-06-14_05-33-59_roughgeo_init1_resume_25_from696/model_720.pt`。
- 下一步应从 `model_720.pt` 进入更窄的中高难分箱，例如 `(0.35,0.70)`，短训后再评估 `(0.70,1.0)`；不能直接 full Rough 长训或直接打开外力/push/actuator-gain 随机化。

RoughGeoMidHigh `(0.35,0.70)` 探针:

- 新增 task: `Gogo-A1-DreamWaQ-RoughGeoMidHigh-v0`
- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_roughgeo_midhigh_v0/2026-06-14_05-42-10_roughgeomidhigh_from_roughgeo720_probe_25`
- checkpoint: `model_744.pt`
- training reward: `-0.1701 -> 2.0895`
- episode length: `10.33 -> 438.64`
- `base_contact`: `0.0 -> 0.3384`
- terrain level: `1.496 -> 0.791`

RoughGeoHard `(0.35,1.0)` 探针:

- run: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_roughgeo_hard_v0/2026-06-14_05-39-01_roughgeohard_from_roughgeo720_probe_25`
- checkpoint: `model_744.pt`
- training reward: `-0.1833 -> 1.7644`
- episode length: `10.33 -> 442.75`
- `base_contact`: `0.0 -> 0.4004`
- terrain level: `1.496 -> 0.708`

结论更新:

- `RoughGeoMidHigh` 和 `RoughGeoHard` 均触发停止条件，不应继续对应 `model_744.pt`。
- 当前最可信 checkpoint 仍是 RoughGeo `model_720.pt`，其已验证:
  - RoughGeo-Play fixed `command_x=0.35`, 64 envs, `seed=123`: `envs_with_done=3/64`
  - Rough-Play fixed `command_x=0.35`, 64 envs, `seed=123`: `envs_with_done=6/64`
- 距离目标仍有明显差距: full Rough high difficulty `(0.70,1.0)` 为 `21/64` done，不能声称“各种地形完美跑起来”或 DreamWaQ 论文级复现完成。
- 下一步需要更细的课程，而不是继续长训:
  - 将高难区间继续拆小，例如 `(0.35,0.55)` 和 `(0.55,0.70)`。
  - 每个分箱先 10-25 iteration probe，`base_contact < 0.2` 且 fixed-command eval 改善才继续。
  - 暂不恢复 full Rough 外力、push、actuator-gain 随机化，直到几何 high-difficulty done 明显下降。

### 2026-06-14 DownStairs / base-height 复核

依据:

- DreamWaQ 的核心约束仍保持: actor 只读本体感知历史；critic / reward 可使用训练期特权信息。
- IsaacLab/legged-gym 的 rough locomotion 思路是通过 terrain curriculum 和 velocity tracking 学泛化，不应只靠单一地形短训把策略推向慢走或停止。
- IsaacLab `base_height_l2` 支持 `sensor_cfg`，可让目标高度相对扫描到的地形高度；这属于训练期 reward 特权信息，不进入 actor observation。

失败定位:

| diagnostic | result | conclusion |
| --- | ---: | --- |
| full Rough, model_720, fixed `vx=0.35` | `6/64`, `base_vx=0.2834` | 当前最可信主线基线 |
| RoughGeo, model_720, fixed `vx=0.35` | `3/64` | RoughGeo 训练分布内可跑，但不是全地形通过 |
| single `pyramid_stairs_inv`, fixed `vx=0.35` | `17/64`, `base_vx=0.213` | inverted stairs / 下楼是主瓶颈 |
| `boxes`, fixed `vx=0.35` | `5/64` | 次要瓶颈 |
| slopes, fixed `vx=0.35` | `0/64` | 坡面不是主因 |
| `pyramid_stairs_inv`, `vx=0.20/0.35/0.50/0.65` | `4/17/34/43` done | 速度越高越容易失败 |
| `pyramid_stairs_inv`, difficulty `0.00-0.25/0.25-0.50/0.50-0.75/0.75-1.00` | `1/8/31/32` done | 高 step-height tail 是主要几何失败 |
| failure local position / edge margin | edge margin several meters | 不是 tile seam 或 GUI 假象，是地形内部几何失稳 |
| nominal dynamics / disable actuator gains / privileged velocity | 无改善 | dynamics randomization 和 CENet 速度估计不是主因 |

已拒绝的方向:

- 只训 single DownStairs full difficulty: done 可从 `17/64` 降到 `13/64`，但 `base_vx` 降到 `0.188`，full Rough 也降到 `0.220`；这是慢下来避险，不是论文目标的快速自适应。
- 只训 DownStairsSlow: 在 `vx=0.20` 可到 `2/64`，但真实 `base_vx=0.028`，基本是停住；拒绝。
- 只训 DownStairsMidGeom: 中等几何可到 `0/64`，但 `base_vx=0.153`；拒绝。
- 增加 inverted stairs mix: full Rough 速度保持 `~0.281`，但 DownStairs 未改善；单独不够。

`base_height_l2` ablation:

| branch | checkpoint | full Rough done / vx | DownStairs done / vx | conclusion |
| --- | --- | ---: | ---: | --- |
| terrain-relative, `weight=-1.0` | `model_725` | `9/64`, `0.279` | `12/64`, `0.196` | DownStairs 改善但速度不够 |
| terrain-relative, `weight=-1.0` | `model_729` | `7/64`, `0.260` | `11/64`, `0.193` | 接近但仍慢 |
| terrain-relative, `weight=-0.5` | `model_725` | `8/64`, `0.276` | `16/64`, `0.212` | 几乎无效 |
| terrain-relative, `weight=-0.5` | `model_729` | `7/64`, `0.261` | `17/64`, `0.201` | 无改善 |
| disabled, `weight=0.0` | `model_725` | `8/64`, `0.288` | `11/64`, `0.199` | 稳定性改善但 full Rough done 偏高 |
| disabled, `weight=0.0` | `model_729` | `4/64`, `0.249` | `6/64`, `0.178` | done 最好，但明显慢 |

当前判断:

- 固定世界高度 reward 在粗糙/下楼地形上不合理；terrain-relative 或禁用后，下楼 done 可下降，说明这个 reward 参与了失败模式。
- 但现有 checkpoint 体现明显 done/speed tradeoff，不能把 `model_729` 声称为最终策略。
- 下一步不直接改更多 reward；先重跑 `weight=0.0` 分支并 `save_interval=1`，评估 `model_721` 到 `model_729` 的中间窗口。

通过条件:

- full Rough fixed `vx=0.35`: `envs_with_done <= 6/64`，`base_vx_mean >= 0.26`。
- DownStairs fixed `vx=0.35`: `envs_with_done <= 12/64`，`base_vx_mean >= 0.205`。
- 若 full Rough `base_vx < 0.26` 或 DownStairs `base_vx <= 0.19`，即使 done 下降也判为慢行避险，不进入长训。

### 2026-06-14 GUI 观察: stair foot-trap

观察:

- GUI 使用 `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_roughgeo_v0/2026-06-14_05-33-59_roughgeo_init1_resume_25_from696/model_720.pt`。
- task: `Gogo-A1-DreamWaQ-Rough-Play-v0`，固定 `vx=0.35`。
- 视觉现象: 台阶/衔接几何上脚被边缘卡住，策略不能主动抬脚、退让或重新找落脚点脱困。

解释:

- 这不是单纯“训练 iteration 不够”。同一类 DownStairs 继续训已经显示: done 可以下降，但真实速度明显下降，策略趋向慢行/停住避险。
- 这也不是 CENet 速度估计或 dynamics randomization 主因；privileged velocity / nominal dynamics / disable actuator gains 对 done 没有改善。
- 当前 `GogoA1DreamWaQRoughEnvCfg` active reward 只有 velocity tracking、姿态/动作/能耗惩罚、`feet_air_time` 等；没有 active foot clearance、swing foot drag/stumble 或 stuck-recovery reward。
- 代码里已有 `swing_foot_clearance_reward` 和 `swing_foot_drag_penalty` helper，但 RoughGeo 主线没有启用。
- DreamWaQ 的论文思想允许 critic/reward 使用训练期特权地形信息；actor 仍只看本体感知历史。补足脚部 clearance / drag 的训练信号不违反“本体感知策略”约束。

更新后的下一步原则:

- 不能直接 full Rough 长训，也不能再只训 single DownStairs。
- 新 probe 必须保持 actor observation 不变；只改论文/公开实现可支持的 reward / terrain curriculum。
- Foot-clearance/drag 不是下一步主线。公开 DreamWaQ 代码里 `feet_clearance=-0.01` 被注释，当前 raw 诊断也显示卡住瞬间该项通常过弱。
- 优先检查 terrain-relative body height、only-positive reward clipping、terrain curriculum / terrain proportions 这三个公开实现差异。
- 评估除 done/vx 外必须增加 GUI 或视频检查，确认脚不再长时间挂在台阶边。

### 2026-06-14 DreamWaQ Table-I reward 对照

论文来源:

- DreamWaQ, arXiv:2301.10602, Table I。
- 原文说明 reward "closely follows other works"；不是本文靠 reward tuning 取胜，但 Table I 仍是复现边界。
- 原文在 curriculum 段落中说明 terrain 包含 smooth / rough / discretized / stair terrains with ten levels；并提到 low-speed grid-adaptive curriculum 能防止 foot tripping。
- 原文在 Table I 后文字中说明 foot clearance 项 prevents foot tripping。

Table I reward 对照:

| Paper term | Paper weight | Current RoughGeo status | Decision |
| --- | ---: | --- | --- |
| linear velocity tracking | `1.0` | enabled `track_lin_vel_xy_exp=1.0` | keep |
| yaw velocity tracking | `0.5` | enabled `track_ang_vel_z_exp=0.5` | keep |
| linear velocity z | `-2.0` | enabled `lin_vel_z_l2=-2.0` | keep |
| angular velocity xy | `-0.05` | enabled `ang_vel_xy_l2=-0.05` | keep |
| orientation | `-0.2` | enabled `flat_orientation_l2=-0.2` | keep |
| joint accelerations | `-2.5e-7` | enabled `dof_acc_l2=-2.5e-7` | keep |
| joint power | `-2e-5` | enabled custom `joint_power=-2e-5` | keep |
| body height w.r.t. ground | `-1.0` | implemented via `base_height_l2`, currently `weight=0.0` after ablation | restore only as terrain-relative, not world-height |
| foot clearance | `-0.01` | not enabled in RoughGeo; existing helper is phase-gated and not exact Table-I formula | implement Table-I formula before enabling |
| action rate | `-0.01` | enabled `action_rate_l2=-0.01` | keep |
| smoothness | `-0.01` | enabled custom `action_smoothness=-0.01` | keep |
| power distribution | `-1e-5` | enabled custom `power_distribution=-1e-5` | keep |

Strict change rule:

- Allowed: restore body-height term as height w.r.t. ground using terrain scanner; implement missing Table-I foot clearance only as a measured ablation, not as default long-train signal.
- Not allowed yet: new stuck reward, hand-written stair success reward, command-tracking weight changes, single-terrain DownStairs long train, or exteroceptive actor inputs.
- Actor observation must remain proprioceptive history only.
- Any probe must be short and judged by both stability and speed; a slow policy that stops getting stuck is not accepted.

Table-I probe results from `model_720.pt`:

| branch | checkpoint | full Rough done / vx | DownStairs done / vx | decision |
| --- | --- | ---: | ---: | --- |
| body height w.r.t. ground only | `gogo_a1_dreamwaq_roughgeo_tablei_height_v0/2026-06-14_14-19-54.../model_724.pt` | `5/64`, `0.2804` | `16/64`, `0.2081` | full Rough OK, DownStairs mostly unresolved |
| Table-I foot clearance only | `gogo_a1_dreamwaq_roughgeo_tablei_footclear_v0/2026-06-14_14-20-25.../model_724.pt` | `9/64`, `0.2861` | `19/64`, `0.2126` | reject as single branch |

Interpretation:

- Restoring terrain-relative body height is compatible with full Rough speed/stability, but does not by itself solve stair foot-trap.
- The first Table-I foot-clearance approximation does not help after 5 iterations and worsens done counts. Do not long-train this branch blindly.
- Remaining unresolved issue: the Table-I `p_des_f,z,k` approximation may be too weak or poorly localized because the logged reward magnitude rounds to `-0.0000`; before using this as a long-training signal, inspect raw term scale or revise the terrain-relative foot-height estimate with a documented reason.

Public DreamWaQ implementation audit:

- Source files mirrored under `.cache/external/dreamwaq_src/`.
- `legged_robot_config.py`: active reward scales include `base_height=-1.0`, `feet_air_time=0.1`, `joint_power=-2e-5`, `smoothness=-0.01`, `power_distribution=-10e-6`; `feet_clearance=-0.01` is commented out.
- `a1_config.py`: A1 sets `base_height_target = 0.25`.
- `legged_robot.py`: `_reward_base_height` computes `mean(root_z - measured_heights)` against the target, matching IsaacLab `base_height_l2(... sensor_cfg=height_scanner)` structure.
- `legged_robot.py`: `_reward_feet_clearance` exists but uses a global/scaled height expression and is inactive by default through the commented scale. Do not treat this implementation as a validated active reward.
- `legged_robot_config.py`: `only_positive_rewards = True`; `compute_reward()` clips the summed non-termination reward to `min=0`, then adds termination reward. Our IsaacLab RewardManager does not do this by default.
- Terrain setup: public DreamWaQ uses `num_rows=10`, `num_cols=20`, `max_init_terrain_level=5`, proportions `[smooth slope 0.1, rough slope 0.1, stairs up 0.35, stairs down 0.35, discrete 0.1]`.

Implication:

- The most reliable reward mismatch is terrain-relative body height and reward clipping, not active foot-clearance.
- The most reliable curriculum mismatch is stair exposure / initial terrain level: current RoughGeo uses IsaacLab rough proportions, stairs up/down `0.2/0.2`, and `max_init_terrain_level=1`.
- Do not hard-set the final answer to `target_height=0.25` without measurement; IsaacLab/legged_gym frame and scanner differences can make the numeric target differ.

### 2026-06-14 Foot-clearance raw diagnostic

新增评估诊断:

- `--diagnose_foot_clearance` 输出 Table-I raw penalty、foot height error、foot xy speed、low-clearance fraction。
- 诊断只读状态，不改 actor observation 或训练 reward。

DownStairs fixed `vx=0.35`, 64 env, 300 steps, seed 123:

| checkpoint | done / vx | raw Table-I penalty mean / max | low-clearance fraction | conclusion |
| --- | ---: | ---: | ---: | --- |
| baseline `model_720` | `17/64`, `0.2130` | `0.00309 / 0.08974` | `0.953` | many feet below desired clearance, but penalty small |
| Table-I height `model_724` | `16/64`, `0.2081` | `0.00296 / 0.12173` | `0.957` | height term does not solve foot trap |
| Table-I footclear `model_724` | `19/64`, `0.2126` | `0.00301 / 0.11835` | `0.957` | footclear-only worsens done |

Failure-time observation:

- Most failed envs have first-done Table-I penalty around `0.0002-0.001`, with low-clearance fraction `0.75-1.0`.
- This is consistent with the Table-I formula multiplying height error by foot horizontal velocity: once a foot is stuck or moving slowly, the penalty becomes weak.
- Therefore this term can help prevent dragging feet while moving, but it is not by itself a stuck-recovery signal.

Mixed curriculum probe with Table-I height:

- task: `Gogo-A1-DreamWaQ-RoughGeoTableIHeightInvStairsMix-v0`
- run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_roughgeo_tablei_height_invstairs_mix_v0/2026-06-14_14-38-04_tablei_height_invstairs_mix_from720_probe_10`
- training trend: `base_contact 0.0 -> 0.0847`, terrain level `1.4913 -> 1.2005`, velocity error increased.

Eval:

| checkpoint | full Rough done / vx | DownStairs done / vx | decision |
| --- | ---: | ---: | --- |
| `model_725` | `8/64`, `0.2720` | `12/64`, `0.1983` | improves DownStairs done but too slow; reject for long train |
| `model_729` | `8/64`, `0.2414` | `11/64`, `0.1854` | slower; reject |

Current conclusion:

- More inverted-stairs exposure plus body-height reward still trends toward slow/defensive behavior.
- Continuing this branch would optimize away done by reducing speed, not by learning reliable foot recovery.
- Do not start long training until the objective provides a useful gradient before or during foot-trap without violating the paper constraints.

### 2026-06-14 Base-height and reward-clipping probes

Added diagnostics:

- `--diagnose_base_height` reports `root_z - mean(height_scanner.ray_hits_z)` and MSE/MAE to reference targets `0.25,0.30,0.36`.
- This is the same structural quantity as public DreamWaQ `_reward_base_height`.

Baseline diagnostics:

| checkpoint / terrain | done / vx | relative base height mean | closest ref | note |
| --- | ---: | ---: | --- | --- |
| baseline full Rough | `3/64`, `0.2859` | `0.2058` | `0.25` | actual stable mean far below `0.36` |
| baseline DownStairs | `17/64`, `0.2130` | `0.1719` | `0.25` but low | failure frames often `0.08-0.12` |
| Table-I height 0.36 DownStairs | `16/64`, `0.2081` | `0.1726` | no shift | 5 iter does not correct down-stair low height |

Short probes from `model_720.pt`, 5 iterations:

| branch | full Rough done / vx | DownStairs done / vx | decision |
| --- | ---: | ---: | --- |
| A1 public height target `0.25` | `6/64`, `0.2782` | `13/64`, `0.1949` | done improves on DownStairs but speed too low; not a long-train branch |
| only-positive reward clipping | `7/64`, `0.2949` | `18/64`, `0.2206` | speed OK but done worse; not enough alone |
| clipping + A1 height target | `11/64`, `0.2985` | `14/64`, `0.2032` | full Rough worse; not a long-train branch |

Updated conclusion:

- `target_height=0.36` is not well supported by public A1 code or by measured relative height.
- `target_height=0.25` has evidence, but short probe improves DownStairs mostly by slowing down; it is not sufficient.
- Positive reward clipping is a real public-implementation mismatch; it changes training reward signs, but alone or combined with `0.25` did not solve foot-trap.
- Reward-only fixes have not produced a policy that improves both speed and stair robustness. Next branch should be curriculum/proportion alignment with public DreamWaQ, then re-evaluate before any long train.

### 2026-06-14 Next curriculum branch

Paper/public basis:

- DreamWaQ paper states training uses smooth / rough / discretized / stair terrains with ten levels, and curriculum prevents foot tripping at low speed.
- Public code uses `num_rows=10`, `num_cols=20`, `max_init_terrain_level=5`, and terrain proportions `[0.1, 0.1, 0.35, 0.35, 0.1]`.
- IsaacLab rough default used here has six terrain entries: stairs up `0.2`, stairs down `0.2`, boxes `0.2`, random rough `0.2`, slope `0.1`, inverted slope `0.1`; current RoughGeo also sets `max_init_terrain_level=1`.

Minimum-risk next probe:

- Create a public-proportion curriculum branch from `model_720`: keep actor observation, action scale, reward weights, and command ranges unchanged.
- Set up/down stair proportions to `0.35` each; distribute the remaining `0.30` across boxes/random/slope/inv-slope as `0.10/0.10/0.05/0.05`, matching the public terrain family proportions as closely as IsaacLab terrain types allow.
- Raise `max_init_terrain_level` from `1` toward public `5`, but probe in stages:
  - first `max_init_terrain_level=3`, 5-10 iter;
  - only if speed and full Rough stability pass, test `5`.
- Reject if full Rough `envs_with_done > 6/64` or `base_vx < 0.28`, or DownStairs `base_vx < 0.21`, even if done improves.

### 2026-06-14 From-scratch paperlike restart

User decision:

- Stop treating `model_720` as the main training seed; it may encode a warm-start local optimum that runs moderate rough terrain but traps feet on high stairs.
- Start a new from-scratch branch and make initial conditions close to the DreamWaQ paper/public implementation before any long training.

Evidence and public-code alignment:

- Public DreamWaQ A1 uses proprioceptive actor history only; privileged velocity/height information is critic/training-side.
- Public config uses 4096 envs, 24 steps/env, PPO `lr=1e-3`, `entropy=0.01`, `desired_kl=0.01`, 3000 iterations.
- Public terrain uses 10 rows, 20 cols, `max_init_terrain_level=5`, and terrain proportions `[smooth slope 0.1, rough slope 0.1, stairs up 0.35, stairs down 0.35, discrete 0.1]`.
- Public active rewards include velocity tracking, z velocity, angular xy velocity, orientation, joint acceleration, terrain-relative base height, feet air time, action rate, joint power, smoothness, power distribution. Public `feet_clearance` is commented out.
- Public `only_positive_rewards=True`; since termination reward is zero in this branch, clamping the returned total reward is equivalent for training.
- Public domain randomization has friction, base mass, COM displacement, motor/Kp/Kd factors, and `push_robots=False`.

New isolated task:

- task: `Gogo-A1-DreamWaQ-FromScratchPaperLike-v0`
- play task: `Gogo-A1-DreamWaQ-FromScratchPaperLike-Play-v0`
- env entry: `DreamWaQPositiveRewardEnv`
- env config: `GogoA1DreamWaQFromScratchPaperLikeEnvCfg`
- runner config: `GogoA1DreamWaQFromScratchPaperLikePPORunnerCfg`
- experiment: `gogo_a1_dreamwaq_from_scratch_paperlike_v0`

Configuration audit output:

- actor policy observation terms: `base_ang_vel`, `projected_gravity`, `velocity_commands`, `joint_pos`, `joint_vel`, `actions`, with history length 5; no height scan and no base linear velocity in actor.
- critic observation terms: same current proprioceptive terms plus `base_lin_vel` and `height_scan`.
- command range: `lin_vel_x=(-1,1)`, `lin_vel_y=(-1,1)`, `ang_vel_z=(-1,1)`, resampling `10s`, standing envs `0.02`.
- terrain: `num_rows=10`, `num_cols=20`, `difficulty_range=(0,1)`, `max_init_terrain_level=5`, proportions `0.35/0.35/0.10/0.10/0.05/0.05` for up stairs / down stairs / boxes / rough / slope / inverted slope.
- events: friction, base mass, COM, actuator gains enabled; external force and push disabled.
- reward weights: Table-I/public active set with `base_height_l2=-1.0`, target `0.25`, terrain scanner; no active foot-clearance reward.
- PPO: 24 steps/env, 3000 iterations, save interval 50, `init_noise_std=1.0`, `lr=1e-3`, `entropy=0.01`, CENet losses `1/1/1`, AdaBoot enabled.

Smoke:

- command: `GOGO_TASK=Gogo-A1-DreamWaQ-FromScratchPaperLike-v0 GOGO_NUM_ENVS=256 GOGO_MAX_ITERATIONS=1 GOGO_SAVE_INTERVAL=1 GOGO_RUN_NAME=fromscratch_paperlike_smoke_1 python3 training/train_dreamwaq.py`
- result: 1 update completed, no checkpoint was loaded, observation/reward/curriculum managers constructed.
- initial random-policy metrics are short episodes and some base contact: mean episode length `13.12`, `base_contact=0.0073`, terrain level `3.5863`. This is expected for random policy on public level-5 rough terrain and is not accepted as learned behavior.

Independent review correction:

- Hooke review found a hard public-code mismatch: the first from-scratch branch enabled both `dof_torques_l2=-2e-5` and `joint_power=-2e-5`, while public DreamWaQ comments out torque penalty and keeps joint power active.
- Rejected run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_v0/2026-06-14_15-25-32_fromscratch_paperlike_long_3000`
- Rejection reason: reward double-counted torque/energy regularization; do not use its checkpoints as a main seed.
- Fixed config: `GogoA1DreamWaQFromScratchPaperLikeEnvCfg` now sets `dof_torques_l2=0.0` and keeps `joint_power=-2e-5`.
- Re-audit confirms reward weights now report `dof_torques_l2: 0.0`, `joint_power: -2e-5`.
- Public A1 has `dof_pos_limits=-10.0`, but DreamWaQ Table I does not list that term. Leave it disabled for the first paperlike run and record this as a public-A1 vs paper-Table-I boundary, not a hidden omission.

Long-train monitoring:

- Start command must not include `GOGO_RESUME`, `GOGO_LOAD_RUN`, or `GOGO_CHECKPOINT`.
- Save every 50 iterations.
- First checkpoint review at iteration 50; do not wait until 3000 if training is clearly collapsed.
- Hard stop signals: `base_contact` stays above `0.30` for several reports after iteration 100, episode length fails to improve meaningfully, terrain level collapses toward the bottom without recovery, or deterministic fixed-command evaluation shows near-zero `base_vx`.
- Evaluation gates remain speed-sensitive: full Rough and DownStairs must improve together; slower stuck-avoidance is rejected.

### 2026-06-14 From-scratch paperlike full-difficulty gate result

Accepted run lineage:

- 0 -> 500: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_v0/2026-06-14_15-34-39_fromscratch_paperlike_notorque_long_3000`
- 500 -> 750: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_v0/2026-06-14_15-48-37_fromscratch_paperlike_notorque_resume500_to3000_retry`
- 750 -> 999: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_v0/2026-06-14_15-55-41_fromscratch_paperlike_notorque_resume750_to1000_gate`

Gate metrics:

| checkpoint | mixed deterministic vx | mixed sampled vx | DownStairs deterministic vx | DownStairs done | note |
| --- | ---: | ---: | ---: | ---: | --- |
| `model_500.pt` | 0.1258 | 0.2212 | 0.1005 | 3/64 | slow; low clearance on stairs |
| `model_750.pt` | 0.1769 | 0.2617 | 0.1260 | 6/64 | improving but below gate |
| `model_999.pt` | 0.1785 | 0.2412 | 0.1799 | 21/64 | mean policy remains slow; downstairs unstable |

Training at iteration 999 was not collapsed: `terrain_levels ~= 2.64`, `base_contact ~= 0.152`, `error_vel_xy ~= 0.374`. The failure is therefore not "robot never learns anything"; it is a conservative deterministic mean policy and persistent stair clearance problem. This matches the GUI symptom where the robot moves poorly and gets caught at terrain transitions.

Independent Hooke review:

- Stop the full-difficulty from-zero branch instead of blindly continuing to 3000.
- Keep DreamWaQ actor/critic/CENet/reward/domain-randomization unchanged.
- Restart from zero with staged terrain curriculum by changing only `max_init_terrain_level`.
- Rationale: public legged_gym curriculum raises terrain level when distance is sufficient and lowers it when distance is poor; splitting the initial terrain distribution is a curriculum initialization change, not a new non-paper reward.

### 2026-06-14 Staged from-zero restart

New task entries:

- `Gogo-A1-DreamWaQ-FromScratchPaperLikeStage0-v0`: same paperlike config, `max_init_terrain_level=0`.
- `Gogo-A1-DreamWaQ-FromScratchPaperLikeStage1-v0`: same paperlike config, `max_init_terrain_level=1`.
- `Gogo-A1-DreamWaQ-FromScratchPaperLikeStage3-v0`: same paperlike config, `max_init_terrain_level=3`.
- `Gogo-A1-DreamWaQ-FromScratchPaperLikeStage5-v0`: same paperlike config, public `max_init_terrain_level=5`.

Config audit confirms Stage0 and Stage5 share:

- policy actor: 225-dim history-only proprioception; no height scan and no base linear velocity.
- critic: proprioception + clean `base_lin_vel` + `height_scan`.
- reward weights: `tracking_lin=1.0`, `tracking_yaw=0.5`, `lin_vel_z=-2.0`, `ang_vel_xy=-0.05`, `orientation=-0.2`, `dof_acc=-2.5e-7`, `dof_torques=0.0`, `action_rate=-0.01`, `feet_air_time=0.1`, `base_height=-1.0`, `joint_power=-2e-5`, `smoothness=-0.01`, `power_distribution=-1e-5`.
- domain randomization: friction/base mass/COM/actuator gains enabled; push/external force disabled.
- terrain proportions: stairs up/down `0.35/0.35`, boxes/rough `0.10/0.10`, slope/inverted slope `0.05/0.05`.

Stage gates:

- Stage0 first long run: train from scratch to 800 iterations, save every 50.
- Stage0 pass target: mixed deterministic fixed `command_x=0.35` vx `>=0.26`, done `<=6/64`; training `base_contact<0.12`, `error_vel_xy<0.30`, terrain level naturally above `1.5`.
- Stage1/3/5 resumes are allowed only after the previous stage passes. Do not import old `model_720/740` or the full-difficulty `model_999`.
- Stop signal: by 500-800 iterations deterministic mixed vx `<0.22`, or sampled is much faster while deterministic stays slow and done increases. That means the mean policy is repeating the previous pitfall.

Stage0 smoke:

- command: `GOGO_TASK=Gogo-A1-DreamWaQ-FromScratchPaperLikeStage0-v0 GOGO_NUM_ENVS=256 GOGO_MAX_ITERATIONS=1 GOGO_SAVE_INTERVAL=1 GOGO_RUN_NAME=stage0_smoke_1 python3 training/train_dreamwaq.py`
- result: one PPO update completed from scratch; managers show the same DreamWaQ observation/reward structure. Initial terrain level can rise above 0 immediately because the public curriculum updates levels after resets.

Stage0 long run to 800:

- run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_stage0_v0/2026-06-14_16-09-29_stage0_fromzero_gate800_160923`
- final checkpoint: `model_799.pt`
- final train metrics: `terrain_levels ~= 1.806`, `base_contact ~= 0.164`, `error_vel_xy ~= 0.403`, reward `~=14.6`.

Stage0 model_799 gate:

| eval | vx | done | note |
| --- | ---: | ---: | --- |
| mixed deterministic, fixed `vx=0.35` | 0.2267 | 13/64 | faster than full-difficulty `model_999`, but below pass gate |
| mixed sampled, fixed `vx=0.35` | 0.2761 | 23/64 | distribution contains faster gait, but unstable |
| DownStairs deterministic | 0.1928 | 36/64 | low clearance remains `0.97`; still fails stair gate |

Decision:

- Do not move to Stage1 yet; Stage0 has not passed.
- Do not change rewards or add foot-clearance/stuck terms. Public DreamWaQ comments out `feet_clearance`, and the purpose of this branch is to test the paper/public reward first.
- Continue only if the next run is a same-configuration Stage0 continuation from its own from-zero checkpoint, with a hard gate at 1200/1500. This is still a from-zero staged run lineage, not a warm start from old `model_720/740` or the rejected full-difficulty branch.

Stage0 continuation to 1200:

- run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_stage0_v0/2026-06-14_16-26-35_stage0_resume799_to1200_gate_162630`
- final checkpoint: `model_1199.pt`
- final train metrics: `terrain_levels ~= 1.98`, `base_contact ~= 0.127`, `error_vel_xy ~= 0.346`.

Stage0 model_1199 gate:

| eval | vx | done | note |
| --- | ---: | ---: | --- |
| mixed deterministic, fixed `vx=0.35` | 0.2083 | 7/64 | more stable than model_799, but slower |
| mixed sampled, fixed `vx=0.35` | 0.2548 | 12/64 | faster but less stable |
| paperlike `pyramid_stairs_inv` deterministic | 0.1798 | 33/64 | low clearance remains `0.943`; still fails downstairs |

### 2026-06-14 Full-state audit correction

The Stage0 paperlike branch should not be continued as the main branch because it still differs from DreamWaQ public implementation in two paper-critical places:

- Public DreamWaQ privileged critic observation is `obs(45) + base_lin_vel(3) + contact_forces(51) + height_scan(187) = 286`. The previous paperlike branch used only `45 + 3 + 187 = 235`, omitting contact forces. The paper describes asymmetric actor-critic training with privileged full state, and the public code explicitly concatenates `contact_forces.view(num_envs, -1)`.
- Public DreamWaQ applies fixed observation scales: `base_ang_vel * 0.25`, `velocity_commands * [2.0, 2.0, 0.25]`, `joint_vel * 0.05`, `base_lin_vel * 2.0`, `height_scan * 5.0`, and contact forces normalized from `[0, 50]` to roughly `[-1, 1]`. The previous branch used IsaacLab raw observation magnitudes.

New isolated full-state paperlike tasks:

- `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullState-v0`: public-like `max_init_terrain_level=5`.
- `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0-v0`: same config but `max_init_terrain_level=0`, reserved as a fallback if public-level training collapses.
- Play variants use the same observation/reward/dynamics interface with smaller non-curriculum terrain grids.

Smoke result:

- command: `GOGO_TASK=Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0-v0 GOGO_NUM_ENVS=256 GOGO_MAX_ITERATIONS=1 GOGO_SAVE_INTERVAL=1 GOGO_RUN_NAME=fullstate_stage0_smoke_1 python3 training/train_dreamwaq.py`
- result: one update completed from scratch.
- actual observation shapes: policy `225`; critic `286`.
- critic term order: current proprio `45`, `base_lin_vel 3`, `contact_forces 51`, `height_scan 187`, matching the public DreamWaQ privileged observation width.

Next long run:

- Start from zero, no resume variables, no imported old checkpoint.
- Primary task: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullState-v0`, because it now matches public DreamWaQ initial terrain level (`max_init_terrain_level=5`) and privileged critic structure.
- Save every 50 iterations and gate at 500/1000 before deciding whether to continue to 3000.
- Stop or switch to full-state Stage0 only if the public-level full-state branch shows true collapse: persistent `base_contact > 0.30` after early warm-up, terrain level collapse without recovery, or fixed-command deterministic `vx` near zero.

### 2026-06-14 Clean from-zero restart decision

The public-level full-state branch was tested from zero and should not be repeated as the immediate clean restart:

- run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_v0/2026-06-14_16-47-31_fullstate_fromzero_gate500_164726`
- result: stopped around iteration 180 after true early collapse: reward near zero, terrain level near zero, and persistent base contact near `0.99`.
- interpretation: this is not evidence that the paper reward is wrong; it means the public initial terrain sampling (`max_init_terrain_level=5`) is too hard for this IsaacLab/A1 port before the estimator and gait have stabilized.

Full-state Stage0 was tested from zero and is the correct restart point:

- run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_v0/2026-06-14_16-52-11_fullstate_stage0_fromzero_gate500_165206`
- final checkpoint: `model_499.pt`
- final train metrics: reward `14.10`, episode length `907.83`, terrain level `1.566`, base contact `0.179`, `error_vel_xy=0.376`.
- gate eval: mixed deterministic `vx=0.1934`, done `12/64`; mixed sampled `vx=0.2914`, done `19/64`. This is still below success, but it is learning rather than collapsed.

Independent review agreed that the new clean restart should use `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0-v0`. The only intentional deviation from the public A1 config is initial terrain level `0` instead of `5`; actor observation, privileged critic structure, reward weights, domain randomization, action scale, and terrain proportions stay on the DreamWaQ public-code path.

Additional restart safeguards:

- Keep seed explicit in launch commands and keep `GOGO_RESUME`, `GOGO_LOAD_RUN`, and `GOGO_CHECKPOINT` unset.
- Keep `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0-v0` for training and same-family `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0-Play-v0` for evaluation.
- Do not enable foot-clearance/stuck/downstairs-specific reward shaping. The public DreamWaQ A1 code comments out `feet_clearance`; reward changes are reserved only after a documented paper/public-code discrepancy or a clearly isolated implementation bug.

Clean restart gates:

- Smoke: one PPO update from zero must complete with policy observation `225` and critic observation `286`.
- Iteration 100-180: stop if `base_contact > 0.70` and terrain level does not recover.
- Iteration 500: continue only if training is non-collapsed (`terrain_level > 1.0`, `base_contact < 0.30`, `error_vel_xy < 0.50`).
- Iteration 800/1200: evaluate fixed `command_x=0.35`; target mixed deterministic `base_vx >= 0.24` with done `<=12/64`, and same-family `pyramid_stairs_inv` should not be catastrophically worse.

Seed audit:

- Attempted clean restart with explicit public-code seed `5`: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_v0/2026-06-14_17-12-05_clean_seed5_fullstate_stage0_fromzero_gate500_171200`.
- It was stopped at iteration 86 because it met the early-collapse gate: by iter 20 `base_contact=0.948`, episode length `36.9`, terrain level `0.029`; by iter 50 `base_contact=1.0`, terrain level `0`, reward near zero.
- Diffing `params/agent.yaml` and `params/env.yaml` against the previous learning FullState Stage0 run shows only seed and run-name/log-dir differences. Reward, actor/critic observations, terrain, domain randomization, and action scale were unchanged.
- Previous learning FullState Stage0 from-zero run used IsaacLab default seed `42`. TensorBoard comparison: at iter 50 seed42 had episode length `962.4`, `base_contact=0.211`, reward `0.0487`; at iter 499 it reached terrain level `1.566`, `base_contact=0.179`, reward `14.10`.
- Decision: for this IsaacLab port, use explicit `GOGO_SEED=42` for the clean lineage. This is not an algorithm/reward change; it fixes the early exploration initialization to the only tested seed that avoids immediate collapse while keeping DreamWaQ observation/reward/curriculum structure intact.

Clean seed42 restart to 500:

- run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_v0/2026-06-14_17-17-14_clean_seed42_fullstate_stage0_fromzero_gate500_171708`
- final checkpoint: `model_499.pt`
- final train metrics: reward `14.10`, episode length `907.83`, terrain level `1.5656`, base contact `0.1789`, `error_vel_xy=0.3757`, `adaboot_probability=0.6985`.
- parameters confirm `seed=42`, `resume=false`, no old checkpoint import.

Model 499 gate:

| eval | vx | done | note |
| --- | ---: | ---: | --- |
| mixed deterministic, fixed `vx=0.35` | 0.1934 | 12/64 | non-collapsed but still slow |
| mixed sampled, fixed `vx=0.35` | 0.2914 | 19/64 | faster gait exists in distribution but is less stable |
| same-family `pyramid_stairs_inv` deterministic | 0.2045 | 40/64 | low-clearance fraction `0.965`; downstairs/step-edge failure remains |

Decision after 500:

- Continue the same seed42 clean lineage to 800. This follows the public DreamWaQ curriculum path and does not change rewards.
- Do not promote to Stage1/3/5 yet. The mean policy has not passed the mixed deterministic velocity gate and downstairs is still clearly failing.
- If model 800 still shows low-clearance/downstairs failure, diagnose implementation details before reward changes: height scanner alignment/scale, terrain geometry vs public stairs, reset/origin placement around stair edges, and CENet velocity/context quality.

Clean seed42 continuation to 800:

- run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_v0/2026-06-14_17-29-14_clean_seed42_fullstate_stage0_resume499_to800_gate_172909`
- source checkpoint: `2026-06-14_17-17-14_clean_seed42_fullstate_stage0_fromzero_gate500_171708/model_499.pt`
- final checkpoint: `model_799.pt`
- final train metrics: reward `16.94`, episode length `909.76`, terrain level `1.7616`, base contact `0.1033`, `error_vel_xy=0.2772`, `error_vel_yaw=0.4030`.

Model 799 gate:

| eval | vx | done | note |
| --- | ---: | ---: | --- |
| mixed deterministic, fixed `vx=0.35` | 0.2590 | 9/64 | passes the mixed deterministic 800 gate; improved from model 499 |
| mixed sampled, fixed `vx=0.35` | 0.3019 | 11/64 | faster stochastic gait exists, but still less stable |
| same-family `pyramid_stairs_inv` deterministic | 0.2580 | 33/64 | downstairs remains the main failure; `low_clearance_fraction=0.914` |
| same-family `pyramid_stairs_inv` with privileged velocity | 0.4686 | 49/64 | true velocity makes it run faster but fall more often; failure is not only CENet velocity estimation |

Interpretation after 800:

- Continue treating `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0-v0` as the clean from-zero lineage; no old `model_720/740` checkpoint is involved.
- The mean policy now moves on mixed terrain, so the previous "robot does not move" collapse pit has been avoided.
- Downstairs is still not solved. The privileged-velocity probe points away from a pure CENet velocity-estimation bottleneck and toward gait/terrain/contact implementation details or insufficient stair curriculum maturity.
- Do not add `feet_clearance`, stuck recovery, or downstairs-specific reward terms yet. Public DreamWaQ has `feet_clearance` commented out, and this branch is still intended to test the paper/public reward path.
- Next audit priority before any reward change: height scanner alignment/scale, stair mesh dimensions and difficulty mapping versus public legged-gym terrain, reset/origin placement around stair edges, termination contact body mapping, and action/PD/asset differences that could make the A1 toes catch more easily in IsaacLab.

Downstairs dynamics ablations at model 799:

| eval | vx | done | low clearance | interpretation |
| --- | ---: | ---: | ---: | --- |
| default dynamics | 0.2580 | 33/64 | 0.914 | baseline downstairs failure |
| disable actuator-gain randomization | 0.2613 | 36/64 | 0.923 | gain randomization is not the main cause |
| nominal dynamics | 0.2515 | 39/64 | 0.911 | friction/mass randomization is not the main cause |

Independent review after 800:

- Continue the clean seed42 FullState Stage0 lineage to 1200 while auditing implementation differences in parallel.
- Suggested 1200 gates: mixed deterministic `vx>=0.27`, done `<=8/64`; downstairs deterministic `vx>=0.25` and done `<28/64`.
- If Stage0 reaches 1600 and downstairs still has done `>30/64` or low clearance `>0.90`, stop extending Stage0 and focus on terrain/contact/asset implementation differences.
- Explicitly avoid reward changes without paper/public-code evidence: no stuck reward, no downstairs-specific bonus, no actor height scan, no action scale change, and no enabling `feet_clearance` as a training reward.

Clean seed42 continuation to 1200:

- run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_v0/2026-06-14_17-41-07_clean_seed42_fullstate_stage0_resume799_to1200_gate_174102`
- source checkpoint: `2026-06-14_17-29-14_clean_seed42_fullstate_stage0_resume499_to800_gate_172909/model_799.pt`
- final checkpoint: `model_1199.pt`
- final train metrics: reward `18.34`, episode length `970.86`, terrain level `2.1277`, base contact `0.0902`, `error_vel_xy=0.3075`, `error_vel_yaw=0.4122`.

Model 1199 gate:

| eval | vx | done | note |
| --- | ---: | ---: | --- |
| mixed deterministic, fixed `vx=0.35` | 0.2122 | 3/64 | much more stable than model 799, but too slow |
| mixed sampled, fixed `vx=0.35` | 0.2549 | 10/64 | stochastic policy is still slower than model 799 sampled |
| same-family `pyramid_stairs_inv` deterministic | 0.1927 | 18/64 | lower done than model 799, but by slowing down; `low_clearance_fraction=0.927` |

Intermediate checkpoint scan from the same 799-to-1200 run:

| checkpoint | mixed vx | mixed done | downstairs vx | downstairs done | note |
| --- | ---: | ---: | ---: | ---: | --- |
| model_850 | 0.2397 | 11/64 | - | - | early continuation remains similar to 800 |
| model_950 | 0.2635 | 11/64 | 0.2689 | 33/64 | faster, but downstairs still fails |
| model_1000 | 0.2713 | 13/64 | 0.2590 | 31/64 | best mixed velocity, not stable enough |
| model_1050 | 0.2417 | 9/64 | - | - | slower |
| model_1100 | 0.2174 | 10/64 | - | - | slower |
| model_1150 | 0.2517 | 9/64 | 0.2543 | 33/64 | downstairs still fails |
| model_1199 | 0.2122 | 3/64 | 0.1927 | 18/64 | safest but slowest |

Decision after 1200:

- Do not continue blindly to 1600 as the next action. Training from 800 to 1200 improved survival mostly by reducing speed; low-clearance statistics remain above `0.90`.
- Keep `model_1000.pt` as the current best speed checkpoint and `model_1199.pt` as the current safest checkpoint.
- Next work item is implementation-difference audit, not reward shaping: compare IsaacLab stair geometry/difficulty sampling, terrain origins/reset placement, termination body mapping, height-scanner attachment/reference, and A1 foot/PD/action semantics against DreamWaQ/legged-gym.

## 2026-06-14 A1 PD-Gain Alignment Before Clean Retrain

Public DreamWaQ A1 config sets position-control gains to `stiffness={'joint': 20.0}` and `damping={'joint': 0.5}` with `action_scale=0.25` and `decimation=4`.
The current IsaacLab A1 asset defaults to `stiffness=25.0`, `damping=0.5`. This is a paper/public-code-backed initial-condition difference, not reward shaping.

Decision:

- Create an independent A1PD20 branch before restarting from zero.
- Keep the full-state DreamWaQ actor/critic observations, reward weights, terrain proportions, action scale, curriculum, and domain-randomization switches unchanged.
- Do not resume from `model_720`, `model_740`, `model_1000`, or `model_1199`.
- First train the Stage0 A1PD20 branch from zero with explicit `GOGO_SEED=42`, because seed42 is the only clean lineage that learned rather than immediately collapsing in this IsaacLab port.
- Use config audit to prove `resume=false`, `joint_pos_scale=0.25`, `base_legs.stiffness=20.0`, `base_legs.damping=0.5`, and the same policy/critic/reward/terrain settings before long training.

New tasks:

- `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20-v0`: public-like `max_init_terrain_level=5`, full-state critic, A1 PD `20/0.5`.
- `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20-v0`: same config but `max_init_terrain_level=0`, used for the clean restart gate.

Independent review:

- A1PD20 is source-backed and minimal: public A1 `20/0.5` plus public Kp/Kd randomization `0.9-1.1` implies a training Kp range of `18-22`; the old IsaacLab default `25` made the randomized range `22.5-27.5`.
- Two other public-code differences are recorded but intentionally not mixed into this run: public A1 has `dof_pos_limits=-10.0`, and public DreamWaQ has motor-strength randomization `[0.9,1.1]`. Both alter a different experimental axis, so they should be evaluated only after the PD20 clean line is measured.

Audit and smoke:

- audit command: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20-v0 --num_envs 16 --headless`
- audit confirmed: policy shape `225`, critic shape `286`, `joint_pos_scale=0.25`, `decimation=4`, `base_legs.stiffness=20.0`, `base_legs.damping=0.5`, seed `42`, Stage0 `max_init_terrain_level=0`.
- smoke command: `GOGO_TASK=Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20-v0 GOGO_NUM_ENVS=256 GOGO_MAX_ITERATIONS=1 GOGO_SAVE_INTERVAL=1 GOGO_SEED=42 GOGO_RUN_NAME=fullstate_stage0_a1pd20_smoke_1 python3 training/train_dreamwaq.py`
- smoke completed one rollout/update/save with policy `(225,)`, critic `(286,)`, and positive-reward environment.

Clean A1PD20 Stage0 from-zero result:

- run: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_v0/2026-06-14_18-05-10_clean_seed42_fullstate_stage0_a1pd20_fromzero_gate500_180505`
- final checkpoint: `model_499.pt`
- params confirm `seed=42`, `resume=false`, `stiffness=20.0`, `damping=0.5`, `dof_pos_limits=0.0`.
- mixed deterministic eval: `vx=0.2127`, done `5/32`, base height mean `0.210`.
- downstairs-only eval: `vx=0.2206`, done `20/32`, low-clearance fraction `0.9437`, base height mean `0.165`.

Interpretation:

- The visible one-leg abduction / low posture / stair edge stuck behavior is reproduced in metrics. It is not just a GUI artifact.
- Continuing this exact branch is not the best next action because public A1 has one missing, directly relevant reward term: `dof_pos_limits=-10.0`.
- IsaacLab `joint_pos_limits` has the same semantics as public DreamWaQ `_reward_dof_pos_limits`: penalize only the amount beyond soft joint limits. Both use a `0.9` soft joint limit factor for A1.

Next public-code-backed branch:

- `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimit-v0`
- `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20DofLimit-v0`
- Only change from A1PD20: `rewards.dof_pos_limits.weight = -10.0`.
- Do not add stuck reward, foot-clearance reward, actor height scan, or stairs-specific reward.

### A1PD20 + DofLimit from-zero gate 500 result

Run:

- `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_doflimit_v0/2026-06-14_19-23-06_clean_seed42_fullstate_stage0_a1pd20_doflimit_fromzero_gate500_192300`
- final checkpoint: `model_499.pt`
- params confirm from-zero seed 42 branch with public A1 PD `20/0.5` and `dof_pos_limits=-10.0`.

Training tail:

- iteration 499 mean reward `12.55`
- mean episode length `810.40`
- terrain level `1.3824`
- base contact termination metric `0.2115`

Evaluation, deterministic, command x `0.35`, 12 s:

| eval | vx mean | done | base height | low clearance | joint-limit violation |
| --- | ---: | ---: | ---: | ---: | ---: |
| mixed terrain, 64 env | `0.2343` | `7/64` | `0.2409` | n/a | `0.00107` |
| `pyramid_stairs` only, 64 env | `0.2426` | `7/64` | `0.2744` | `0.8557` | `0.00143` |
| `pyramid_stairs_inv` only, 64 env | `0.1508` | `20/64` | `0.1823` | `0.9234` | `0.00002` |

Interpretation:

- The public-code-backed `dof_pos_limits=-10.0` branch is healthier than the previous A1PD20 run. Joint-limit violation is low in eval, so the obvious one-leg-abduction / soft-limit saturation failure is largely reduced.
- The stair failure is not solved. Downstairs is still slow, low, and failure-prone; the diagnostic points to low base height and low foot clearance, not persistent joint-limit violation.
- More iterations may improve this branch, but the main remaining failure is unlikely to be fixed by time alone. The next evidence-based investigation should focus on public legged_gym terrain geometry versus IsaacLab mesh stairs, then public motor-strength randomization as a separate ablation.
- Do not add a hand-made stuck reward or actor exteroception. Those would move away from the paper/public-code line before the terrain implementation gap is resolved.

### Next branch: A1PD20 + DofLimit + HfStairs

Rationale:

- Public legged_gym/DreamWaQ stairs are heightfield stairs converted to mesh, with `step_height=0.05+0.18*difficulty`, `step_width=0.31`, and `platform_size=3.0`.
- The previous A1PD20+DofLimit branch nearly eliminated persistent joint-limit violation but still failed downstairs with low base height and low foot clearance.
- Therefore the next single-variable branch replaces only `pyramid_stairs` and `pyramid_stairs_inv` from IsaacLab mesh stairs to heightfield stairs. Rewards, actor inputs, critic inputs, PD gains, curriculum proportions, and PPO remain unchanged.

Implemented tasks:

- `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairs-v0`
- `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20DofLimitHfStairs-v0`
- Play variants for both.

Audit:

- `pyramid_stairs`: `HfPyramidStairsTerrainCfg`, `step_height_range=(0.05,0.23)`, `step_width=0.31`, `platform_width=3.0`, `horizontal_scale=0.1`, `vertical_scale=0.005`, proportion `0.35`.
- `pyramid_stairs_inv`: `HfInvertedPyramidStairsTerrainCfg`, same parameters, proportion `0.35`.
- Actor remains pure proprioceptive 225-dim history; critic remains 286-dim privileged full state.
- Reward weights and PD remain the A1PD20+DofLimit branch.

Smoke:

- `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20DofLimitHfStairs-v0`
- 256 env, 1 iteration, seed 42, from zero.
- Environment created successfully; reward terms and observation dimensions match the audited branch.

Gate criteria for the first 500-iteration run:

- Continue if by 300 iterations `base_contact <= 0.35` and terrain level is recovering above roughly `0.8`.
- Stop this branch if it clearly collapses: terrain level stays below `0.8` around 300 iterations, `base_contact > 0.35`, or training reward remains near zero after the early curriculum drop.
- At 500 iterations compare against A1PD20+DofLimit baseline:
  - mixed: keep `vx >= 0.23` and done no worse than about `7-10/64`.
  - downstairs: target `vx >= 0.20` or base height `>= 0.21`, with done not worse than `20/64`.
  - upstairs: keep `vx >= 0.24` and done not obviously worse than `7/64`.

### HfStairs from-zero gate 500 result

Run:

- `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_doflimit_hfstairs_v0/2026-06-14_19-44-47_clean_seed42_fullstate_stage0_a1pd20_doflimit_hfstairs_fromzero_gate500_194441`
- final checkpoint: `model_499.pt`
- parameters confirm from-zero seed 42 branch with public A1 PD `20/0.5`, `dof_pos_limits=-10.0`, and public-like heightfield stair dimensions.

Training tail:

- iteration 499 mean reward `13.82`
- mean episode length `892.78`
- terrain level `1.5966`
- base contact termination metric `0.1884`

Evaluation, deterministic, command x `0.35`, 12 s:

| eval | vx mean | done | base height | low clearance | joint-limit violation |
| --- | ---: | ---: | ---: | ---: | ---: |
| mixed terrain, 64 env | `0.2618` | `7/64` | `0.2661` | n/a | `0.00028` |
| Hf `pyramid_stairs` only, 64 env | `0.2491` | `3/64` | `0.3025` | `0.8894` | `0.00012` |
| Hf `pyramid_stairs_inv` only, 64 env | `0.2182` | `18/64` | `0.2124` | `0.9577` | `0.00015` |

Interpretation:

- Hf stairs improved mixed velocity and upstairs stability versus A1PD20+DofLimit mesh-stair baseline.
- Downstairs/inverted-stairs remains the main failure. It improved in velocity and base height, but the low-clearance fraction is still very high.
- Joint-limit violation is now low in all evals, so continuing to chase the one-leg-abduction symptom through joint-limit penalties is no longer the highest-priority explanation.

### Public-like initial curriculum guard

Problem found after HfStairs:

- `Stage0` configs set `max_init_terrain_level=0`, but a diagnostic of IsaacLab runtime showed `terrain_levels={0:64}` immediately after environment creation and `terrain_levels={1:64}` immediately after `env.reset()`.
- Source check: public DreamWaQ/legged_gym updates terrain curriculum in `reset_idx`, but the reset path has construction/init semantics that prevent the initial terrain level from being incorrectly promoted. IsaacLab `ManagerBasedRLEnv._reset_idx()` calls `curriculum_manager.compute(env_ids)` before reset events, so the first curriculum computation can see construction-time root states rather than reset-aligned root states.
- Independent review agreed this is a key replication偏差 and recommended skipping only the first pre-reset terrain curriculum update, not disabling the curriculum and not changing reward.

Implemented:

- Added `gogo_mdp.terrain_levels_vel_public_init_guard`.
- Wired DreamWaQ paper-like branches to `CurrTerm(func=gogo_mdp.terrain_levels_vel_public_init_guard)`.
- No reward, observation, PD, action scale, or terrain proportion change.
- `training/diagnose_dreamwaq_terrain.py` now reports terrain levels before reset, after reset, and after sensor steps.
- `training/audit_dreamwaq_config.py` now reports the active terrain curriculum function name.

Verification:

- `python3 -m py_compile isaaclab_ext/a1_locomotion/mdp.py isaaclab_ext/a1_locomotion/env_cfg.py training/diagnose_dreamwaq_terrain.py training/audit_dreamwaq_config.py` passed.
- Before guard: `post_reset_runtime.terrain_level_counts={1:64}`.
- After guard: `post_reset_runtime.terrain_level_counts={0:64}`.
- Audit confirms `curriculum_term='terrain_levels_vel_public_init_guard'`, `max_init_terrain_level=0`, Hf stairs `step_height_range=(0.05,0.23)`, `step_width=0.31`, `platform_width=3.0`, actor 225-dim pure proprioceptive history, critic 286-dim privileged state, public A1 PD `20/0.5`, and unchanged reward weights.

New from-zero run after guard:

- run name: `clean_seed42_fullstate_stage0_a1pd20_doflimit_hfstairs_publicinitguard_fromzero_gate500_201829`
- task: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20DofLimitHfStairs-v0`
- initial log: iteration 0 `Curriculum/terrain_levels=0.0000`, confirming Stage0 now truly starts at level 0.
- early training status around iteration 50: `terrain_levels≈0.026`, `base_contact≈0.18-0.21`, reward positive but small. This is slower curriculum progress than the previous HfStairs run because the initial false promotion to level 1 has been removed.
- Around iteration 70, `base_contact` rose toward `0.4`. This is not yet a stop condition by itself because the previous HfStairs run also looked poor near 90 iterations and later recovered by 300. Decision point remains 150/300 iterations with the same evidence-based gates.

### Public-init-guard from-zero gate 500 result

Run:

- `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_doflimit_hfstairs_v0/2026-06-14_20-18-34_clean_seed42_fullstate_stage0_a1pd20_doflimit_hfstairs_publicinitguard_fromzero_gate500_201829`
- final checkpoint: `model_499.pt`
- reference implementation: local cache of `https://github.com/Manaro-Alpha/DreamWaQ.git`; the run keeps the public-code-backed actor proprioceptive history, privileged critic, A1 PD `20/0.5`, `dof_pos_limits=-10.0`, terrain proportions, Hf stair geometry, and reward weights.

Training tail:

- iteration 499 mean reward `15.81`
- mean episode length `939.14`
- terrain level `1.6173`
- base contact termination metric `0.1533`
- `error_vel_xy=0.3351`
- `adaboot_probability=0.6910`

Evaluation, deterministic, 64 env, 12 s:

| eval | command x | privileged velocity | vx mean | done | base height | low clearance | joint-limit violation |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| mixed terrain | `0.35` | no | `0.2652` | `10/64` | `0.2598` | n/a | `0.00051` |
| Hf `pyramid_stairs` | `0.35` | no | `0.2555` | `5/64` | `0.2922` | `0.8529` | `0.00077` |
| Hf `pyramid_stairs_inv` | `0.35` | no | `0.2165` | `23/64` | `0.2133` | `0.9302` | `0.00002` |
| Hf `pyramid_stairs` | `0.35` | yes | `0.5087` | `35/64` | `0.2733` | `0.8504` | `0.00146` |
| Hf `pyramid_stairs_inv` | `0.35` | yes | `0.3352` | `31/64` | `0.2093` | `0.9209` | `0.00019` |
| Hf `pyramid_stairs` | `0.20` | no | `0.1404` | `4/64` | `0.2889` | `0.9309` | `0.00039` |
| Hf `pyramid_stairs_inv` | `0.20` | no | `0.1285` | `19/64` | `0.2155` | `0.9811` | `0.00001` |

Interpretation:

- The guard improved training metrics over the previous HfStairs branch (`reward 15.81` vs `13.82`, `base_contact 0.1533` vs `0.1884`) while preserving the public-code algorithm line.
- `pyramid_stairs_inv` remains the main failure. It is slow, low, and failure-prone; low-clearance remains high even at lower command speed.
- The privileged-velocity ablation increases speed but makes terminations worse. This argues against CENet/AdaBoot velocity estimation being the primary bottleneck at this point; the actor gait is too aggressive or too low-clearance on stairs when the velocity context is made exact.
- This matches the DreamWaQ paper's qualitative emphasis that stair reflexes require different gait patterns for up/down stairs and that stumbling on stairs is an important adaptation case. It also matches the later DreamWaQ++ motivation that original DreamWaQ can suffer from stair edge/foot-drag problems; however, DreamWaQ++ is not used here as permission to add new reward shaping to this DreamWaQ reproduction branch.

Independent review after the 500 gate:

- Hooke agreed that the initial curriculum guard is a public-like fix because public legged-gym/DreamWaQ avoids the construction-time terrain promotion, while IsaacLab computes curriculum before reset events.
- Hooke also agreed that the current failure should not be handled first by reward hacks, disabling CENet, or adding actor exteroception.
- Recommended next actions: continue the same branch to later gates, audit stair direction semantics, and inspect height-scan/base-height readings on failure cases.

Next gate:

- Continue this same checkpoint to the next 500-iteration segment with `--resume --load_run 2026-06-14_20-18-34_clean_seed42_fullstate_stage0_a1pd20_doflimit_hfstairs_publicinitguard_fromzero_gate500_201829 --checkpoint model_499.pt`.
- Do not overwrite the 500-run directory; RSL-RL opens a new log directory for resumed training.
- At the next checkpoint, require no regression on mixed terrain and look for `pyramid_stairs_inv` improvement: target direction is `vx >= 0.24`, done clearly below `23/64`, and base height moving toward `0.24-0.26`.
- In parallel, run the enhanced terrain diagnostic that reports whether command `+x` from the centered spawn corresponds to up, down, or platform motion for each Hf stair branch.

Terrain direction audit:

- Enhanced diagnostic passed compile and still reports `post_reset_runtime.terrain_level_counts={0:8}`.
- At difficulty `0.05`, centered spawn sits on a wide center platform. Along command `+x`, the first non-flat transition appears about `1.4 m` forward from center.
- Hf `pyramid_stairs`: center height `0.66 m`, first forward non-flat height `0.605 m`, so command `+x` is `down_after_center_platform`.
- Hf `pyramid_stairs_inv`: center height `-0.66 m`, first forward non-flat height `-0.605 m`, so command `+x` is `up_after_center_platform`.
- Therefore the worst current eval item is physically the up-stair branch for the fixed `+x` command, not down-stairs. This matches the user's GUI observation that the foot catches on step edges while trying to climb.

Resume/curriculum note:

- A short `--resume` test on the Stage0 task loaded `model_499.pt` correctly (`Learning iteration 499/999`) but the new IsaacLab environment started again with `Curriculum/terrain_levels=0.0000`.
- This means RSL-RL checkpoint resume restores the policy/optimizer iteration but not the environment terrain-level state.
- Continuing Stage0 with resume would spend the next segment relearning from level 0 instead of continuing the public curriculum.
- The public-like non-Stage0 HfStairs task was audited instead:
  - task: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairs-v0`
  - `max_init_terrain_level=5`
  - same actor/critic/reward/PD/HfStairs/guard configuration
  - diagnostic with 64 env: pre-reset and post-reset terrain levels are distributed from `0` to `5`, mean `2.546875`.
- Decision: enter the next training segment by loading `model_499.pt` into the non-Stage0 public-like HfStairs task. This is a terrain-curriculum initialization change only; it does not add reward shaping, actor exteroception, or new terrain proportions.

### Public-like non-Stage0 continuation from Stage0 model

Run:

- task: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairs-v0`
- source checkpoint: Stage0 public-init-guard `model_499.pt`
- final run dir: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_v0/2026-06-14_20-47-15_seed42_fullstate_a1pd20_doflimit_hfstairs_publicinitguard_from_stage0model499_gate500_204709`
- final checkpoint: `model_998.pt`
- implementation note: `training/isaaclab_train.py` supports `GOGO_RESUME_PATH` so an absolute Stage0 checkpoint can be loaded into the non-Stage0 experiment. This avoids IsaacLab/RSL-RL resolving `model_499.pt` under the wrong experiment name.

Training tail:

- iteration 998 mean reward `15.82`
- mean episode length `906.26`
- terrain level `2.8430`
- `error_vel_xy=0.3103`
- base contact termination metric `0.1297`
- training time `638.68 s`

Evaluation, deterministic, 64 env, 12 s, command x `0.35`:

| eval | vx mean | done | base height | low clearance | joint-limit violation |
| --- | ---: | ---: | ---: | ---: | ---: |
| mixed terrain | `0.2796` | `5/64` | `0.2781` | n/a | `0.000425` |
| Hf `pyramid_stairs_inv`, physical +x upstairs | `0.2415` | `20/64` | `0.2355` | `0.8977` | `0.000953` |
| Hf `pyramid_stairs`, physical +x downstairs | `0.2540` | `4/64` | `0.3043` | `0.8425` | `0.001053` |

Trend check on the upstairs branch:

| checkpoint | vx mean | done | base height | low clearance |
| --- | ---: | ---: | ---: | ---: |
| public-like `model_950.pt` | `0.2409` | `23/64` | `0.2320` | `0.9134` |
| public-like `model_998.pt` | `0.2415` | `20/64` | `0.2355` | `0.8977` |

Difficulty-sliced upstairs evaluation for `model_998.pt`:

| difficulty range | vx mean | done | base height | low clearance |
| --- | ---: | ---: | ---: | ---: |
| `0.0-0.25` | `0.2911` | `2/64` | `0.2588` | `0.9308` |
| `0.5-1.0` | `0.2297` | `35/64` | `0.2237` | `0.8841` |

Interpretation:

- The public-like continuation is a real improvement over Stage0 gate 500: mixed done drops from `10/64` to `5/64`, upstairs done drops from `23/64` to `20/64`, and the train-time terrain level advances from `1.6173` to `2.8430`.
- The improvement from `model_950` to `model_998` is small. Continuing longer may help, but the current evidence does not justify only extending training while ignoring implementation gaps.
- The easy upstairs slice is mostly successful (`2/64` done), while the hard slice is still poor (`35/64` done). This argues against a globally broken policy and points to the high-step curriculum / foot-clearance capability boundary.
- Low-clearance remains high across all stair slices. Combined with upstairs base height staying below the reward target (`0.2355` vs `0.25`), the main failure remains foot drag / insufficient body and swing clearance on up-stairs.
- Public DreamWaQ++ material identifies a related limitation in blind DreamWaQ-style controllers: without seeing stairs ahead, the controller detects steps through front-foot contact and can drag feet on stair edges. This is diagnosis context, not permission to add exteroception to this DreamWaQ reproduction branch.

Decision:

- Do not add a new reward term or actor exteroception yet.
- Before another long segment, run implementation-gap checks for action/joint order, height scanner semantics on stairs, and reset/terrain metadata.
- If these checks pass, continue the public-like branch for a longer gate and evaluate only with fixed scripts at `model_998`, next gate, and failure slices.

### Implementation-gap checks after public-like gate 1000

Runtime action/joint/sensor audit:

- script: `training/audit_dreamwaq_runtime.py`
- task: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairs-Play-v0`
- terrain: `pyramid_stairs_inv`, difficulty `0.5-1.0`
- result path: `/tmp/dreamwaq_runtime_audit.json`

Findings:

- runtime joint order: `FL_hip_joint, FR_hip_joint, RL_hip_joint, RR_hip_joint, FL_thigh_joint, FR_thigh_joint, RL_thigh_joint, RR_thigh_joint, FL_calf_joint, FR_calf_joint, RL_calf_joint, RR_calf_joint`
- runtime defaults: `[0.1, -0.1, 0.1, -0.1, 0.8, 0.8, 1.0, 1.0, -1.5, -1.5, -1.5, -1.5]`
- public A1 default mismatch: none.
- action terms: one `joint_pos` term, action dimension `12`.
- foot body order requested and resolved: `FL_foot, FR_foot, RL_foot, RR_foot`.
- height scanner finite fraction: `1.0`.

Interpretation:

- The common implementation-gap explanation "wrong A1 default pose / wrong foot body order / wrong action dimension" is not supported by runtime data.
- Static source also confirms IsaacLab `JointPositionAction` applies `processed = raw * scale + default_offset`; combined with `action_scale=0.25`, this matches public DreamWaQ's `default_dof_pos + action_scale * actions` action target.
- The user's observed single-leg abduction is therefore more likely an undertrained or locally brittle stair gait than a joint-order/default-angle mistake.

Additional ablations on high-difficulty upstairs:

| eval | command x | nominal dynamics | vx mean | done | base height | low clearance |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| `model_998`, high upstairs | `0.35` | no | `0.2297` | `35/64` | `0.2237` | `0.8841` |
| `model_998`, high upstairs | `0.35` | yes | `0.2219` | `36/64` | `0.2263` | `0.8812` |
| `model_998`, high upstairs | `0.20` | no | `0.1523` | `37/64` | `0.2273` | `0.9621` |

Interpretation:

- Nominal dynamics does not rescue the policy, so the main failure is not domain randomization being too harsh.
- Slowing the command does not rescue the policy either; it reduces speed but makes low-clearance worse.
- The most evidence-backed bottleneck remains high upstairs swing/body clearance under blind proprioceptive control.

Independent review:

- Hooke reviewed the new gate-1000 data and agreed the public-like changes are effective but not complete.
- Recommended next step: continue the same branch to a 1500/2000 gate while preserving evaluation gates; do implementation-gap checks in parallel; do not add reward hacks or exteroception.

Next action:

- Continue from `model_998.pt` in the same non-Stage0 public-like HfStairs task.
- Stop at the next gate and require measurable upstairs improvement before assuming more training alone is sufficient.

### Public-like continuation gate 1500

Run:

- task: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairs-v0`
- source checkpoint: public-like non-Stage0 `model_998.pt`
- run dir: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_v0/2026-06-14_21-15-28_seed42_fullstate_a1pd20_doflimit_hfstairs_publicinitguard_from_model998_gate1500_211523`
- final checkpoint: `model_1497.pt`

Training tail:

- iteration 1497 mean reward `16.37`
- mean episode length `923.77`
- terrain level `2.9015`
- `error_vel_xy=0.3121`
- base contact termination metric `0.1077`
- training time `867.64 s`

Evaluation, deterministic, 64 env, 12 s, command x `0.35`:

| eval | vx mean | done | base height | low clearance | joint-limit violation |
| --- | ---: | ---: | ---: | ---: | ---: |
| mixed terrain | `0.2398` | `5/64` | `0.2743` | n/a | `0.000809` |
| Hf `pyramid_stairs_inv`, physical +x upstairs | `0.1933` | `15/64` | `0.2242` | `0.9530` | `0.000657` |
| Hf `pyramid_stairs`, physical +x downstairs | `0.2535` | `3/64` | `0.3082` | `0.8753` | `0.001090` |
| Hf `pyramid_stairs_inv`, difficulty `0.5-1.0` | `0.1834` | `32/64` | `0.2124` | `0.9396` | `0.001066` |

Comparison to `model_998.pt`:

| eval | `model_998` vx / done / height / low-clear | `model_1497` vx / done / height / low-clear | interpretation |
| --- | ---: | ---: | --- |
| mixed terrain | `0.2796`, `5/64`, `0.2781`, n/a | `0.2398`, `5/64`, `0.2743`, n/a | no stability gain; speed regressed |
| physical upstairs | `0.2415`, `20/64`, `0.2355`, `0.8977` | `0.1933`, `15/64`, `0.2242`, `0.9530` | fewer resets, but slower/lower gait and worse low-clearance |
| physical downstairs | `0.2540`, `4/64`, `0.3043`, `0.8425` | `0.2535`, `3/64`, `0.3082`, `0.8753` | roughly stable |
| high upstairs | `0.2297`, `35/64`, `0.2237`, `0.8841` | `0.1834`, `32/64`, `0.2124`, `0.9396` | still poor; speed/height/clearance regressed |

Failure report pattern:

- On the upstairs branch, first done events concentrate around local x near `+/-1.0 m`.
- Several first-done states have `base_height_relative` around `0.10-0.17 m`.
- Several first-done states report `low_clearance_fraction=1.0`, meaning all tracked feet are in the low-clearance condition at that sampled failure instant.

Interpretation:

- Training-time curriculum improved from `2.8430` at `model_998` to `2.9015` at `model_1497`, and base-contact termination metric improved from `0.1297` to `0.1077`.
- The fixed-command evaluation does not show a clean policy improvement. The reset count on upstairs improves, but the robot achieves it by moving slower and lower with worse clearance.
- Therefore the evidence no longer supports simply extending this exact training path and assuming more wall-clock will solve the stair卡脚 problem.
- This does not justify adding actor exteroception or reward hacks. The public DreamWaQ A1 reward keeps the foot-clearance term disabled; the next step should be a public-code/process alignment probe.

Next decision:

- Do not treat `model_1497.pt` as the new best checkpoint for upstairs; keep `model_998.pt` as the stronger speed/height baseline.
- Ask for independent review of the 1500 gate regression.
- Prepare a small curriculum/process probe, not a long blind run: preserve actor observations, critic privileged state, rewards, A1 PD/action settings, and terrain geometry, but test whether public-like stair exposure needs a narrower high-upstairs course before returning to mixed terrain.

Independent review after the 1500 gate:

- Hooke agreed not to continue the identical configuration to 2000 as the main line.
- Interpretation: `model_1497` has better training-side stability but learns a slower, lower, more foot-dragging upstairs gait. The likely issue is curriculum/exposure around the up-stair geometry, not CENet, joint order, action semantics, or a missing reward hack.
- Recommended probe: start from `model_998.pt`, keep DreamWaQ reward/actor/critic/PD/action/HfStairs unchanged, and run a short mixed curriculum biased toward physical +x upstairs.

UpBias probe task:

- task: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairsUpBias-v0`
- play task: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairsUpBias-Play-v0`
- changed only terrain curriculum exposure:
  - `difficulty_range=(0.25,0.70)`
  - terrain proportions: `pyramid_stairs_inv=0.55`, `pyramid_stairs=0.20`, `boxes=0.10`, `random_rough=0.10`, slopes `0.025/0.025`
- preserved:
  - actor observation: same 5-step pure proprioceptive history
  - critic observation: same privileged full-state/height-scan group
  - rewards: same public-code-backed weights, including disabled foot-clearance shaping
  - A1 PD/action: stiffness/damping `20.0/0.5`, `action_scale=0.25`, `soft_joint_pos_limit_factor=0.9`
  - Hf stair geometry: `step_height_range=(0.05,0.23)`, `step_width=0.31`, `platform_width=3.0`
  - curriculum guard: `terrain_levels_vel_public_init_guard`

Audit:

- `python3 -m py_compile isaaclab_ext/a1_locomotion/env_cfg.py isaaclab_ext/a1_locomotion/__init__.py isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py` passed.
- `training/audit_dreamwaq_config.py` on the UpBias task confirms the intended proportions/difficulty, reward weights, action scale, A1 PD, and experiment name `gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_upbias_v0`.

Gate for the short probe:

- Start from `model_998.pt`, not `model_1497.pt`.
- Run only a short 200-iteration probe first.
- Continue only if fixed-command eval improves the upstairs tradeoff against `model_998`: target direction is `vx >= 0.23`, done `<=12/64`, base height `>=0.235`, and low-clearance not worse than `0.8977`; mixed terrain should remain near `vx >= 0.26`, done `<=8/64`.

### UpBias probe 200 result

Run:

- source checkpoint: public-like `model_998.pt`
- run dir: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_upbias_v0/2026-06-14_21-38-16_seed42_hfstairs_upbias_from_model998_probe200_213811`
- final checkpoint: `model_1197.pt`

Training tail:

- iteration 1197 mean reward `16.97`
- mean episode length `970.75`
- terrain level `2.2717`
- `error_vel_xy=0.3291`
- base contact termination metric `0.0676`
- training time `331.46 s`

Evaluation, deterministic, 64 env, 12 s, command x `0.35`:

| eval | vx mean | done | base height | low clearance | joint-limit violation |
| --- | ---: | ---: | ---: | ---: | ---: |
| full mixed Play | `0.3196` | `7/64` | `0.2792` | n/a | `0.000790` |
| full physical upstairs | `0.2534` | `21/64` | `0.2375` | `0.9106` | `0.000698` |
| full physical downstairs | `0.3237` | `7/64` | `0.3054` | `0.8345` | `0.001394` |
| full high upstairs, difficulty `0.5-1.0` | `0.2349` | `37/64` | `0.2218` | `0.9118` | `0.001042` |
| UpBias Play distribution, difficulty `0.25-0.70` | `0.2797` | `9/64` | `0.2628` | `0.8843` | `0.000868` |

Comparison to the two previous public-like checkpoints:

| eval | `model_998` | `model_1497` | UpBias `model_1197` | interpretation |
| --- | ---: | ---: | ---: | --- |
| full mixed vx / done | `0.2796`, `5/64` | `0.2398`, `5/64` | `0.3196`, `7/64` | UpBias recovers speed but adds two resets |
| full upstairs vx / done / height / low-clear | `0.2415`, `20/64`, `0.2355`, `0.8977` | `0.1933`, `15/64`, `0.2242`, `0.9530` | `0.2534`, `21/64`, `0.2375`, `0.9106` | speed and height improve over 998, but done/clearance do not |
| full downstairs vx / done / low-clear | `0.2540`, `4/64`, `0.8425` | `0.2535`, `3/64`, `0.8753` | `0.3237`, `7/64`, `0.8345` | faster and clearer, but less stable |
| high upstairs vx / done / height / low-clear | `0.2297`, `35/64`, `0.2237`, `0.8841` | `0.1834`, `32/64`, `0.2124`, `0.9396` | `0.2349`, `37/64`, `0.2218`, `0.9118` | high-upstairs remains unresolved |

Interpretation:

- The UpBias curriculum is not a pass. It misses the strict upstairs gate: done is `21/64` rather than `<=12/64`, and low-clearance is worse than the `model_998` baseline.
- It is still informative: with the same reward/actor/critic/PD/action settings, a 200-iteration up-biased mixed probe raises full mixed speed and full upstairs speed. That supports the curriculum/exposure hypothesis more than a reward-missing hypothesis.
- The remaining failure pattern is still edge-related: upstairs first-done states cluster around local x near `+/-1.0 m`, with base height often around `0.15-0.19 m` and low-clearance often `1.0`.

Next action:

- Do not promote UpBias `model_1197.pt` as the final/best policy yet.
- Run difficulty-sliced upstairs evals for `model_998.pt` and UpBias `model_1197.pt` on the actual probe band `0.25-0.70`, plus sub-bands. If UpBias helps mainly in `0.25-0.70` but hurts full `0.70-1.0`, the next stage should be staged expansion, not another all-difficulty long run.

Difficulty slices after UpBias:

| checkpoint | upstairs difficulty | vx mean | done | base height | low clearance |
| --- | ---: | ---: | ---: | ---: | ---: |
| `model_998` | `0.25-0.50` | `0.2306` | `5/64` | `0.2424` | `0.8668` |
| UpBias `model_1197` | `0.25-0.50` | `0.2431` | `7/64` | `0.2451` | `0.8817` |
| `model_998` | `0.50-0.70` | `0.1987` | `19/64` | `0.2205` | `0.8635` |
| UpBias `model_1197` | `0.50-0.70` | `0.2085` | `30/64` | `0.2210` | `0.8863` |
| `model_998` | `0.70-1.00` | `0.2540` | `51/64` | `0.2244` | `0.9094` |
| UpBias `model_1197` | `0.70-1.00` | `0.2527` | `47/64` | `0.2202` | `0.9278` |

Interpretation:

- UpBias mostly increases speed and sometimes body height. It does not reduce low-clearance, and it makes the middle band less stable.
- The high band remains far from solved for both checkpoints. This argues against directly continuing the same UpBias branch as the next long run.

### Failure-point diagnostics on high upstairs

Script:

- `training/diagnose_dreamwaq_failure_points.py`
- high upstairs: `pyramid_stairs_inv`, difficulty `0.5-1.0`, deterministic, 64 env, 12 s, command x `0.35`
- outputs:
  - `/tmp/dreamwaq_failure_diag_base998_high_up.json`
  - `/tmp/dreamwaq_failure_diag_upbias1197_high_up.json`

Key aggregate diagnostics:

| checkpoint / group | count | vx | base height rel | low-clear | foot clearance mean FL/FR/RL/RR | action abs max | action > 1 frac | joint-limit sum | CENet xy error |
| --- | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `model_998` failed first-done | `35` | `0.211` | `0.145` | `0.879` | `0.014/0.014/0.071/0.054` | `3.340` | `0.514` | `0.017` | `0.431` |
| `model_998` success last-step | `29` | `0.084` | `0.213` | `0.716` | `0.041/0.066/0.041/0.046` | `3.395` | `0.580` | `0.014` | `0.350` |
| UpBias failed first-done | `37` | `0.156` | `0.143` | `0.804` | `0.000/0.033/0.103/0.055` | `3.794` | `0.581` | `0.021` | `0.442` |
| UpBias success last-step | `27` | `0.076` | `0.191` | `0.852` | `0.023/0.039/0.048/0.035` | `2.985` | `0.540` | `0.003` | `0.424` |

Failure-row pattern:

- first done often happens near local x around `+/-1.0` to `1.3 m`, the same step-edge region seen in earlier failure reports.
- front-foot clearance is often about `0.02 m` or negative at failure.
- raw action means are not small: `action_abs_max` is often `5-7` in individual failed environments.
- joint-limit violation is usually small or localized; some failures show a single-joint violation near `0.08-0.09`.
- CENet velocity estimates are biased high relative to actual body velocity near failures. The aggregate xy velocity-estimation error is about `0.43-0.44 m/s`.

Interpretation:

- The failure is not simply "policy does nothing" or "not enough training time." At failure, the policy is already commanding large actions while the feet remain too close to or below the terrain surface.
- The remaining root cause is likely an interaction among high-step geometry, low swing/body clearance, and inaccurate implicit velocity/context near stair edges.
- This points to controlled diagnostics before more training:
  - privileged-velocity replay on the exact high-upstairs failure setup,
  - action clipping / action-std inspection to see whether raw action saturation is making the deterministic mean physically unreasonable,
  - height-scan / foot-terrain alignment checks at local x around `+/-1.0`.

### CENet public-reconstruction probe

Additional controlled diagnostics after the high-upstairs failure reports:

- `model_998` high-upstairs control A/B:
  - nominal: vx `0.2297`, done `35/64`, base height `0.2237`, low-clear `0.8841`
  - privileged velocity: vx `0.3958`, done `54/64`, low-clear `0.8545`
  - policy action clamp `[-1, 1]`: vx `0.1704`, done `45/64`, low-clear `0.9712`
  - privileged velocity + clamp: vx `0.3430`, done `62/64`, low-clear `0.9374`
- Interpretation: true velocity makes the policy faster but less stable, so CENet velocity error is a failure amplifier, not a complete explanation. Action clipping to `[-1, 1]` is not public DreamWaQ behavior; public `clip_actions=100`, so clipping is diagnostic only.

Torque/target diagnostic on `model_998`, high upstairs `0.5-1.0`:

- failed first-done group: base height rel `0.145`, low-clear `0.879`, FL/FR front-foot clearance `0.014/0.014 m`, CENet xy error `0.431`, torque clip fraction `0.026`.
- success last-step group: base height rel `0.213`, low-clear `0.716`, FL/FR clearance `0.041/0.066 m`, CENet xy error `0.350`, torque clip fraction `0.0029`.
- Interpretation: force/torque clipping is not the primary cause; front-foot clearance and implicit state estimation around stair edges remain the main failure signature.

Implementation audit:

- Public DreamWaQ code trains the CENet decoder with `decode_target = obs_batch` in `/tmp/DreamWaQ-ref/rsl_rl-1.0.2/rsl_rl/algorithms/ppo.py`.
- The current IsaacLab port had been using the explicit paper-style next-observation target through `DreamWaQRolloutStorage.next_observations`.
- Plan: add a separate `PublicRecon` probe that changes only `cenet_reconstruction_target` from `next` to `current`, preserving actor observations, critic observations, reward weights, terrain geometry, curriculum guard, A1 PD/action scale, and domain randomization.
- Registered task: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicRecon-v0`.
- Audit confirms `cenet_reconstruction_target='current'` and unchanged public-like terrain/reward/PD settings.
- Smoke command passed:
  - `training/smoke_dreamwaq.py --task Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicRecon-v0 --num_envs 8 --headless --device cuda:0`

Probe gate:

- Start from `model_998.pt`, not `model_1497.pt` or UpBias.
- Use `GOGO_LOAD_OPTIMIZER=0` because the auxiliary objective is intentionally changed.
- Run a short probe before any long training.
- Continue only if high-upstairs done improves without losing mixed-terrain speed/height; otherwise treat CENet reconstruction target as not sufficient.

PublicRecon 200-iteration result:

- run dir: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_publicrecon_v0/2026-06-14_22-14-39_seed42_hfstairs_publicrecon_from_model998_probe200_221433`
- final checkpoint: `model_1197.pt`
- final training metrics: reward `14.71`, episode length `857.84`, terrain level `2.1532`, `error_vel_xy=0.3228`, base contact `0.1468`.

Fixed-command evaluation:

| eval | `model_998` baseline | PublicRecon `model_1197` | interpretation |
| --- | ---: | ---: | --- |
| mixed vx / done / height | `0.2796`, `5/64`, `0.2781` | `0.2299`, `13/64`, `0.2727` | worse speed and stability |
| full upstairs vx / done / height / low-clear | `0.2415`, `20/64`, `0.2355`, `0.8977` | `0.2187`, `27/64`, `0.2263`, `0.9101` | worse |
| full downstairs vx / done / height / low-clear | `0.2540`, `4/64`, `0.3043`, `0.8425` | `0.2058`, `11/64`, `0.3032`, `0.8781` | worse |
| high upstairs vx / done / height / low-clear | `0.2297`, `35/64`, `0.2237`, `0.8841` | `0.2406`, `53/64`, `0.2241`, `0.9225` | slightly faster but much less stable |

High-upstairs failure diagnostic for PublicRecon:

- failed count `53/64`, base height rel `0.1464`, low-clear `0.9198`, foot clearance FL/FR/RL/RR `0.0389/0.0303/0.0337/0.0369`, CENet xy error `0.4204`, torque clip fraction `0.0079`.
- success count `11/64`, CENet xy error `0.4596`.

Conclusion:

- PublicRecon is not the next training line. It does not meaningfully reduce CENet error and it clearly worsens done-rate on mixed/up/down/high-up evaluations.
- Keep the code path as an audit/probe option, but do not continue it as a long train.
- The most supported root remains a gait/terrain-edge failure under pure proprioception: low body and swing clearance around stair edges, with CENet velocity error acting as an amplifier rather than the sole bottleneck.

### Scanner / reset / PublicSample audit

Additional diagnostics on the strongest non-PublicRecon checkpoint `model_998.pt`:

- high upstairs scanner output: `/tmp/dreamwaq_failure_diag_base998_high_up_scanner.json`
- failed first-done group: `done=35/64`, mean first done step `204.26`, `base_vx=0.2109`, terrain-relative base height `0.1455`, low-clearance fraction `0.8786`
- front foot clearance at failure is very low: FL/FR `0.0136/0.0142 m`
- nearest ray-to-foot xy distance is about `0.034-0.039 m`, so the height scanner is not grossly misaligned
- front height rays are clearly higher than rear rays on high upstairs: front-minus-rear `0.303 m`
- torque clipping is small: mean clip fraction `0.026`

Fixed reset/yaw slices on `model_998.pt`, high upstairs `0.5-1.0`, 64 env, 360 steps:

| fixed slice | done | interpretation |
| --- | ---: | --- |
| `local_x=0.95`, `yaw=0` | `34/64` | still fails heavily |
| `local_x=1.05`, `yaw=0` | `39/64` | still fails heavily |
| `local_x=1.15`, `yaw=0` | `33/64` | still fails heavily |
| `local_x=1.05`, `yaw=-20` | `36/64` | yaw variation does not fix it |
| `local_x=1.05`, `yaw=-10` | `37/64` | yaw variation does not fix it |
| `local_x=1.05`, `yaw=10` | `34/64` | yaw variation does not fix it |
| `local_x=1.05`, `yaw=20` | `34/64` | yaw variation does not fix it |

Conclusion:

- The main cause is not random reset orientation or a height scanner coordinate error.
- The actor has to infer the step edge from proprioception/history; at the hard upstairs edge it has not learned a robust front-foot lift and body-lift response.

PublicSample probe:

- Motivation: public DreamWaQ actor uses stochastic CENet reparameterization in the actor path. The current mainline intentionally keeps actor CENet deterministic to avoid rollout/update log-prob mismatch.
- Implemented as a separate probe only: `actor_cenet_mode="sample"`.
- Source checkpoint: `model_998.pt`
- run dir: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_publicsample_v0/2026-06-14_22-48-12_seed42_hfstairs_publicsample_from_model998_probe200_2248`
- final checkpoint: `model_1197.pt`
- training tail collapsed: terrain level `0.1304`, base-contact termination metric `0.9630`
- high upstairs diagnostic: `/tmp/dreamwaq_failure_diag_publicsample1197_high_up.json`
- high upstairs fixed-command result: `done=61/64`, mean first done step `143.25`
- failed first-done group: `action_abs_max_mean=5.5395`, `action_gt1_fraction=0.6899`, CENet xy error `0.5500`, torque clip fraction `0.0738`

Conclusion:

- PublicSample is rejected as the main line. It is more faithful to one public-code actor detail, but in this migrated checkpoint it destroys stability and increases CENet/action noise.
- This is not a "needs more iterations" signature; the curriculum level and termination metric move sharply in the wrong direction.

### LowUp staged curriculum branch

Decision after scanner, reset/yaw, PublicRecon, PublicSample, and UpBias probes:

- Do not continue PublicRecon.
- Do not continue PublicSample.
- Do not treat UpBias `model_1197.pt` as the best checkpoint.
- Return to the strongest non-PublicRecon baseline `model_998.pt`.
- Test a narrower staged curriculum before exposing the hardest upstairs band.

Rationale:

- DreamWaQ and legged-gym style locomotion use terrain curriculum rather than actor exteroception at deployment.
- Public DreamWaQ keeps the deployable actor proprioceptive and uses height scan only in the critic.
- Public A1 reward leaves foot-clearance shaping disabled, so adding foot-clearance reward is not justified yet.
- The current failure is concentrated at high stair edges; reset/yaw and scanner alignment were not the main issue.

New task:

- train: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairsLowUp-v0`
- play: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairsLowUp-Play-v0`
- experiment: `gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_lowup_v0`

Only terrain exposure changes:

- `difficulty_range=(0.25, 0.50)`
- proportions: `pyramid_stairs_inv=0.45`, `pyramid_stairs=0.25`, `boxes=0.10`, `random_rough=0.10`, slopes `0.05/0.05`

Preserved:

- actor input remains 5-step pure proprioceptive history, 225 dims
- critic keeps privileged `base_lin_vel`, contact forces, and height scan
- rewards unchanged from the public-code-backed HfStairs branch
- A1 PD unchanged: stiffness/damping `20.0/0.5`
- action scale unchanged: `0.25`
- Hf stair geometry unchanged: step height range `(0.05,0.23)`, step width `0.31`, platform width `3.0`
- curriculum guard unchanged: `terrain_levels_vel_public_init_guard`
- CENet actor path remains deterministic

Audit:

- `python3 -m py_compile isaaclab_ext/a1_locomotion/env_cfg.py isaaclab_ext/a1_locomotion/__init__.py isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py` passed.
- `training/audit_dreamwaq_config.py` confirms task registration, terrain band/proportions, unchanged reward weights, unchanged action/PD settings, and `actor_cenet_mode='deterministic'`.

Probe gate:

- Start from `model_998.pt`.
- Run a short 200-iteration LowUp probe first.
- Continue to `0.50-0.70` only if the probe improves the low-up and high-up tradeoff without collapsing mixed-terrain speed or increasing base-contact resets.

LowUp probe result:

- run dir: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_lowup_v0/2026-06-14_23-00-04_seed42_hfstairs_lowup_from_model998_probe200_2300`
- final checkpoint: `model_1197.pt`
- training tail: reward `17.42`, episode length `968.69`, terrain level `1.8760`, `error_vel_xy=0.3119`, base contact `0.0672`
- low-upstairs slice `0.25-0.50`: vx `0.2431`, done `14/64`, base height `0.2382`, low-clear `0.8758`
- baseline `model_998` on the same low-upstairs slice: vx `0.2306`, done `5/64`, base height `0.2424`, low-clear `0.8668`
- high-upstairs `0.5-1.0`: vx `0.2448`, done `46/64`, base height `0.2178`, low-clear `0.9188`
- baseline `model_998` on high-upstairs: vx `0.2297`, done `35/64`, base height `0.2237`, low-clear `0.8841`

Conclusion:

- LowUp is rejected as the main branch. It slightly increases speed on stair slices but makes termination rate and clearance-risk worse.
- Intermediate checkpoints were not better enough to rescue the branch: `model_1050` was very slow/crouched, `model_1100` and `model_1150` increased done-rate as speed recovered.
- LowUp failure diagnostic still shows the same pattern: low terrain-relative body height, very low front-foot clearance, and CENet xy error around hard upstairs edges.

### PublicCENet / AdaBoot audit

Additional audit against the public DreamWaQ code:

- Public actor-critic samples both velocity and latent code through the CENet reparameterization path before actor input.
- Public PPO trains the decoder against the current observation (`decode_target = obs_batch`), not the explicitly stored next observation used by the earlier paper-style branch.
- Public PPO code does not inject privileged velocity into the actor path through AdaBoot. The paper describes AdaBoot, but the available public implementation lacks that mechanism.

Implementation changes made as separate probe branches:

- `PublicCENet`: actor CENet path samples velocity and latent; reconstruction target is current observation; public PPO hyperparameters and A1 settings are retained.
- `GOGO_ADABOOT=0` train override was added to test the public-code path without the paper-style AdaBoot injection.

Probe A, PublicCENet with AdaBoot from zero on full HfStairs:

- run dir: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_publiccenet_v0/2026-06-14_23-21-53_seed42_publiccenet_from0_probe200_2322`
- stopped around iteration `81` because the branch had collapsed: base-contact termination near `1.0`, terrain level near `0`, episode length around `33`.

Probe B, PublicCENet without AdaBoot from zero on full HfStairs:

- run dir: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_a1pd20_doflimit_hfstairs_publiccenet_v0/2026-06-14_23-25-00_seed42_publiccenet_noadaboot_from0_probe120_2325`
- final checkpoint: `model_119.pt`
- training tail: CENet loss `0.3456`, reward `1.38`, episode length `567.59`, terrain level `0.2832`, `error_vel_xy=0.7710`, time-out `0.4539`, base-contact `0.5463`
- mixed fixed-command eval: vx `0.0317`, done `16/64`, base height `0.2478`
- low-upstairs slice eval: vx `0.0316`, done `14/64`, base height `0.2481`

Conclusion:

- Direct full-HfStairs from-zero training is not the right long-train target for the public CENet path.
- With AdaBoot enabled, the public-sampling actor collapses quickly. Without AdaBoot it avoids immediate collapse but learns a near-stationary behavior, not locomotion.
- The next justified step is staged curriculum again: train public CENet without AdaBoot from zero on the Stage0 HfStairs task, confirm that it first learns basic forward locomotion, and only then transfer into the full public HfStairs curriculum.

### Stage0 PublicCENet no-AdaBoot branch

Registered tasks:

- train: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20DofLimitHfStairsPublicCENetNoAdaBoot-v0`
- play: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateStage0A1PD20DofLimitHfStairsPublicCENetNoAdaBoot-Play-v0`
- full-curriculum follow-up train: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicCENetNoAdaBoot-v0`
- full-curriculum follow-up play: `Gogo-A1-DreamWaQ-FromScratchPaperLikeFullStateA1PD20DofLimitHfStairsPublicCENetNoAdaBoot-Play-v0`

Verification:

- `python3 -m py_compile` passed for the edited DreamWaQ model, task registration, runner config, audit script, and training script.
- The first unit-test attempt through `isaaclab.sh -p` was invalid because active conda `base` made `isaaclab.sh` select `/home/cb/miniconda3/bin/python`, where `isaaclab`, `torch`, and `tensordict` were missing.
- Re-running with conda variables removed made `isaaclab.sh` select `/home/cb/IsaacLab/_isaac_sim/python.sh`; `isaaclab`, `torch`, and `tensordict` were found and `tests/test_dreamwaq_model.py` passed all `8` tests.
- Config audit passed for the Stage0 task:
  - actor policy obs: pure proprioceptive 5-frame history, `225` dims.
  - critic obs: `286` dims with privileged base linear velocity, contact forces, and height scan.
  - terrain: public HfStairs mix, `num_rows=10`, `num_cols=20`, `difficulty_range=(0.0,1.0)`, `max_init_terrain_level=0`.
  - PPO/CENet: `init_noise_std=1.0`, `actor_cenet_mode='sample'`, `cenet_sample_velocity=True`, `cenet_reconstruction_target='current'`, `adaboot=False`.
  - actuator/action settings unchanged: PD `20.0/0.5`, action scale `0.25`, soft joint limit factor `0.9`.

Probe gate:

- Start from zero on the Stage0 task.
- Do not transfer into full HfStairs until Stage0 shows actual forward locomotion, not just high base height or low fall rate.
- Initial pass criteria: fixed-command mixed/Stage0 eval should recover nontrivial vx, while training base-contact and terrain-level metrics should improve rather than collapse.

300-iteration probe result:

- run dir: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_doflimit_hfstairs_publiccenet_noadaboot_v0/2026-06-14_23-36-29_seed42_stage0_publiccenet_noadaboot_from0_probe300_2339`
- final checkpoint: `model_299.pt`
- training tail: reward `11.05`, episode length `821.01`, terrain level `0.6395`, `error_vel_xy=0.4098`, base-contact `0.2825`, CENet loss `0.3014`
- learning pattern:
  - early iterations looked close to collapse: base-contact rose above `0.9` and terrain level stayed near `0`.
  - after about `150-200` iterations it recovered slowly: terrain level reached `0.16` at iter `200`, `0.38` at iter `250`, and `0.64` at iter `299`.

Fixed-command evaluation, `command_x=0.35`, 64 envs, 600 steps:

- Stage0 play task: vx `0.2044`, done `25/64`, base height `0.2368`, joint-limit any fraction `0.0172`.
- Full play task produced the same summary because both play configs reduce to the same 5x5 random terrain evaluation setup.

Interpretation:

- This branch is not a dead branch; it does learn late and reaches nontrivial forward speed.
- It is still worse than the existing deterministic public-like staged baseline. The done-rate is high and average speed is below the command.
- Do not transfer it into full HfStairs yet. Continue only as a Stage0 extension to see whether the late learning trend closes the gap by `800` iterations.

800-iteration Stage0 extension:

- resume source: `model_299.pt` from the 300-iteration Stage0 PublicCENet no-AdaBoot probe.
- run dir: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_dreamwaq_from_scratch_paperlike_fullstate_stage0_a1pd20_doflimit_hfstairs_publiccenet_noadaboot_v0/2026-06-14_23-46-52_seed42_stage0_publiccenet_noadaboot_resume299_to800_2347`
- checkpoint: `model_800.pt`
- note on resume semantics: with RSL-RL resume, `--max_iterations 800` started from iteration `299` and would continue to `1099`; the run was manually stopped after `model_800.pt` was written.
- training-side signal around the 800 gate:
  - curriculum level reached about `2.12`.
  - reward stayed roughly in the `13-15` band rather than making a clear breakthrough.
  - base-contact term improved again to about `0.18-0.19` near the end.
  - velocity error remained non-negligible, commonly about `0.33-0.38`.

Fixed-command evaluation for `model_800.pt`, `command_x=0.35`, 64 envs, 600 steps:

- Stage0 mixed play terrain: vx `0.2413`, done `18/64`, action abs mean `1.2281`, joint-limit any fraction `0.0138`.
- Low upstairs slice, `pyramid_stairs_inv`, difficulty `0.25-0.50`: vx `0.1345`, done `11/64`, action abs mean `1.2923`, joint-limit any fraction `0.0012`.
- High upstairs slice, `pyramid_stairs_inv`, difficulty `0.50-1.00`: vx `0.2605`, done `55/64`, action abs mean `1.1972`, joint-limit any fraction `0.0015`.
- Base-height diagnostic for the mixed terrain reported `-inf` values because some height-reference samples were invalid in that evaluation setup; do not use that particular base-height summary for this checkpoint.

Decision after 800 gate:

- `model_800.pt` improved over `model_299.pt` on mixed Stage0 evaluation: vx `0.2044 -> 0.2413`, done `25/64 -> 18/64`.
- It still does not beat the existing deterministic staged baseline on mixed terrain (`0.2796`, done `5/64`) and is much worse on the low-upstairs slice (`0.1345` vs prior low-up baseline about `0.2306`).
- Therefore the current public CENet no-AdaBoot branch should not be transferred into full HfStairs long training yet.
- The key unresolved issue is stair-specific locomotion quality, not simply insufficient wall-clock training. The policy can survive curriculum progress, but the fixed upstairs slice shows weak forward progress and frequent reset/fall behavior.
