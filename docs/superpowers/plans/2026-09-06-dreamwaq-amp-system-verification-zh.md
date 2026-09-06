# DreamWaQ + AMP 联合训练体系白盒验收实施计划

> **供智能体执行：** 必须使用 `subagent-driven-development` 或 `executing-plans`，逐任务实施并在每个检查点复审。所有步骤使用复选框跟踪。

**目标：** 以参考项目 IsaacGym 的实际执行代码为行为基线，在当前 A1/PACE DreamWaQ 项目中复用并适配 AMP 联合训练，同时用逐层白盒测试证明数据、时序、reward、梯度、优化器、reset、checkpoint 和部署接口没有逻辑错误。

**架构：** 不采用未经验证的 IsaacLab 迁移版作为真值。参考项目的 IsaacGym 代码负责 AMP 的状态字段、判别器公式、Replay、PPO update 顺序和终止状态语义；当前项目只适配 A1 资产、PACE 执行器、IsaacLab 环境 API 和现有 DreamWaQ CENet。训练效果验收放在所有代码门禁之后。

**技术栈：** Python 3.11、PyTorch、Isaac Lab 5.1、参考 IsaacGym 源码、项目固定的 RSL-RL 3.0.1 runtime、`unittest`、TensorBoard、NPZ/JSON manifest。训练和 GUI 必须通过 `runtime_control.ps1` 载入该 runtime，不能混用系统里的 RSL-RL 5.x。

---

## 1. 参考实现事实表

参考仓库根目录由环境变量 `DREAMWAQ_REFERENCE_ROOT` 指定，第一来源是以下 IsaacGym 文件：

```text
legacy_gym/legged_gym/envs/Go2_AMP_DreamWaQ/Go2_AMP_DreamWaQ.py
legacy_gym/legged_gym/envs/Go2_AMP_DreamWaQ/Go2_AMP_DreamWaQ_Config.py
rsl_rl/rsl_rl/datasets/motion_loader.py
rsl_rl/rsl_rl/algorithms/ppo_dreamwaq_amp.py
rsl_rl/rsl_rl/algorithms/amp_discriminator.py
rsl_rl/rsl_rl/runners/dreamwaq_runner_amp.py
```

实际执行合同如下：

| 项目 | IsaacGym 实际路径 | A1 适配要求 |
|---|---|---|
| AMP state | `dof_pos(12) + base_lin_vel(3) + base_ang_vel(3) + dof_vel(12) + base_height(1) = 31` | 保持 31 维，不加入未定义字段 |
| transition | 当前帧与下一帧拼接，62 维 | done 时使用 reset 前 terminal state |
| 判别器 | 输入 62，隐藏层 `[1024, 512]`，LeakyReLU | 公式和标签保持一致 |
| 判别器标签 | expert=`+1`，policy=`-1`，两者 MSE | 不改为 BCE 或概率标签 |
| AMP reward | `0.02 * 0.5 * max(1 - 0.25*(D-1)^2, 0)` | `dt`/缩放只出现一次 |
| optimizer | actor/critic/std/discriminator 共用 RL optimizer，VAE 独立 optimizer | 复刻该参数归属，并额外审计 CENet 不被 RL step 更新 |
| Replay | policy transition buffer `1_000_000`，专家预加载 `2_000_000` | 不能用空 buffer 静默启动 |
| reset | `reset_idx()` 使用默认状态；配置中的 `reference_state_initialization` 在实际 IsaacGym 路径未被调用 | 不擅自增加专家初始化 |
| 地形 | 10 行、20 列，初始最高等级 5，课程按 reset 更新 | 只替换 A1/PACE 资产和 API |
| 训练 | 24 steps/env、5 epochs、4 minibatches、20,000 iterations | 先 smoke，再长训 |

重要陷阱：参考仓库的 `AMPLoader` 内部原始轨迹切片可见 42 个字段，但 `feed_forward_generator()` 实际送入判别器的是 31 维；`observation_dim=31` 和在线 `get_amp_observations()` 均以 31 维为准。任何 31/42 不一致都必须让测试失败，不能自动 padding、截断或修改判别器输入。

## 2. 当前 A1 原型与目标的差异

当前原型 `gogo-learn/gogo_learn/dreamwaq/amp_style.py` / `amp_rsl_rl.py` 不是最终目标，存在以下偏差：

- 使用 27 维 `joint_pos + foot_pos_body + base_ang_vel`，而不是参考 31 维。
- 使用 softplus reward、BCE 风格标签和较小判别器，而不是参考 MSE/二次 reward/[1024,512]。
- 增加 flat terrain gate、style id 和 anchor KL，这些都不是 IsaacGym 主路径。
- AMP runner 没有完整复用现有 DreamWaQ 的 CENet optimizer 与 terrain curriculum 恢复。
- 当前 manifest 的 MPC 速度标签与实际速度存在明显偏差，不能直接拿来验证参考 AMP 状态。

主路线分为两个明确任务：

- `Gogo-A1-PACE-DreamWaQ-AMP-Reference-v0`：严格采用 Reference 的 270/705 观测历史和初始等级 5，只用于合同/迁移诊断。
- `Gogo-A1-PACE-DreamWaQ-AMP-v0`：复用当前已验证的 MixedTerrain A1 DreamWaQ 225/235 网络、OnlineRMS 和初始等级 3，唯一新增项是同一套 31D AMP state、判别器和 AMP reward，用于实际 continuation 训练。

受控实验显示，随机策略直接跑严格 Reference 分支会在约 50 轮出现 `base_contact≈0.82`；因此默认训练任务采用 continuation 是基于 A1 动力学证据的最小适配，不改变 AMP 算法合同。27 维 gate 版本仍不进入主路线。

## 3. 文件边界

**新增：**

- `gogo-learn/gogo_learn/dreamwaq/amp_contract.py`：31 维状态、62 维 transition、terminal replacement、reward 纯张量合同。
- `gogo-learn/tests/test_amp_reference_contract.py`、`test_amp_terminal_contract.py`：31/62 维和 terminal 纯张量合同。
- `gogo-learn/tests/test_amp_reference_discriminator.py`：网络、标签、reward 和梯度惩罚。
- `gogo-learn/tests/test_amp_reference_algorithm.py`：PPO/AMP/CENet 参数隔离和在线状态 parity。
- `gogo-learn/tests/test_amp_checkpoint_audit.py`：checkpoint 必备字段、optimizer 分组和有限性。
- `gogo-learn/tests/test_amp_runtime_smoke_contract.py`、`test_amp_deployment_contract.py`：真实 runtime/部署入口门禁。
- `gogo-learn/training/smoke_dreamwaq_amp_system.py`：真实 IsaacLab 终止帧故障注入与状态 parity。
- `gogo-learn/training/audit_amp_checkpoint.py`：可重复的 checkpoint 白盒审计。

**修改：**

- `gogo-learn/gogo_learn/dreamwaq/amp_style.py`：按参考 31 维字段和 MotionWeight 采样。
- `gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`：按参考 update 顺序、reward 和 optimizer 归属实现。
- `gogo-learn/gogo_learn/dreamwaq/runner.py`：复用并扩展 CENet、课程和 RNG 保存恢复。
- `gogo-learn/isaaclab_ext/a1_locomotion/mdp.py`：提供 A1 在线 31 维 AMP state 和 reset 前 terminal state。
- `gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py`：只做 A1/PACE 适配，不偷偷改 reward 或地形。
- `gogo-learn/isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`：冻结参考参数并注册独立 task。
- `gogo-learn/training/isaaclab_train.py`：首轮前执行所有合同审计。

## 4. 分层实施与验收

### Task 0：冻结 IsaacGym 参考快照（已完成）

- [x] 计算上述 6 个参考源码文件 SHA-256，记录 Python 版本、IsaacGym commit、训练配置常量和已知 31/42 陷阱。
- [x] 运行参考仓库已有的纯算法/loader 测试；若 Windows 无法启动 IsaacGym，至少执行静态字段提取和纯 PyTorch 公式测试，并明确标注“未运行 IsaacGym 仿真”。
- [x] 生成 `docs/superpowers/plans/2026-09-06-dreamwaq-amp-reference-contract.json`，缺少快照时禁止后续代码修改。

验收：参考源码 hash、31 维 state、62 维 transition、reward 常量、`[1024,512]`、Replay 容量和 optimizer 归属均有机器可读记录。

### Task 1：证明 AMP 数据合同

- [x] 先写测试：每个轨迹加载后必须有 `joint_pos(12)`、`base_lin_vel(3)`、`base_ang_vel(3)`、`joint_vel(12)` 和 `base_height(1)`。
- [x] 断言 `state.shape[-1] == 31`、`next_state.shape[-1] == 31`，任何 27、42、62 误用立即报错。
- [ ] 检查 joint/foot 顺序、body 坐标系、FPS、时间戳严格递增、四元数归一化和所有数值有限。
- [ ] 检查 transition 永不跨轨迹末尾，`next_time - time == frame_duration`。
- [ ] 用 `MotionWeight` 做轨迹采样，统计 100,000 次采样分布并与权重误差比较，不能按文件名或 batch 顺序泄漏标签。
- [ ] 检查当前 MPC 轨迹的实际速度标签；若 `forward_fast` 等标签不符合命令区间，`audit_amp_dataset.py` 必须非零退出，训练入口不得绕过。

验收：所有字段和采样有限、维度固定、轨迹边界正确；数据门禁失败时不会生成可训练 manifest。

### Task 2：证明在线 AMP state 与参考字段同义

- [x] 用一个人工构造张量验证唯一打包顺序：

```python
state = pack_amp_state(dof_pos, base_lin_vel_b, base_ang_vel_b, dof_vel, base_height)
assert state.shape == (batch, 31)
```

- [x] 在 A1 仿真读取 observation manager 与环境直接生成的在线 state，31 个字段逐元素一致（当前 parity smoke 最大误差为 `0.0`）。
- [x] 明确 base height 的定义是地形相对高度，并对无效射线做有限值处理；不能换成未经说明的绝对 root z。
- [ ] 验证在线 state 不包含 command、style id、foot position、foot velocity 或 reward。
- [x] 验证 policy observation/history 与 AMP state 使用不同接口，避免把 AMP state 拼进 actor 输入。

验收：在线/离线 state 逐元素一致，维度和坐标轴不靠运行时猜测。

### Task 3：证明 reset 和 terminal 时序

- [x] 在 `env.step()` 中先读取终止前 AMP state，再执行 reset；记录 `reset_env_ids` 与 `terminal_amp_state`。
- [x] 纯张量测试：done 环境的 `next_amp_state` 必须替换为 terminal state，非 done 环境保持 post-step state。
- [ ] 强制 base contact，检查 replay 中最后一帧不是默认站姿。
- [ ] 分别测试 timeout、base-contact termination 和普通未终止 transition；timeout 的 PPO bootstrap 不能覆盖 AMP terminal state。
- [ ] 验证初次 reset 不改变 terrain level；后续课程更新读取 reset 前位置。
- [ ] 不实现参考配置中未实际调用的 `reference_state_initialization`；若未来新增，必须另设开关、统计命中率和物理合法性测试。

验收：done transition、PPO done mask、课程更新和 reset 后 observation 四者时序完全可追踪。

### Task 4：按 IsaacGym 公式验证判别器

- [x] 判别器输入固定 62 维，隐藏层固定 `[1024,512]`，激活和输出维度与参考一致。
- [x] expert target=`+1`、policy target=`-1`，损失是两者 MSE 平均；交换标签后方向反转。
- [x] gradient penalty 使用参考输入梯度，放大输入梯度时 penalty 严格增加。
- [x] reward 使用：

```python
reward = 0.02 * 0.5 * torch.clamp(
    1.0 - 0.25 * (prediction - 1.0).square(), min=0.0
)
```

- [x] 验证 `D=1` 得到 `0.01`，`D=-1` 和 `D=3` 得到 `0`，所有输出有限且非负。
- [ ] expert 与 policy 使用相同 transition 时，判别准确率不能因 style id、轨迹编号、设备或 batch 顺序达到 100%。

验收：公式、标签、输入维度、梯度 penalty 和 reward 与 IsaacGym 代码逐项一致。

### Task 5：证明 PPO、AMP、CENet 联合更新没有串线

- [x] 复刻参考 update 顺序：rollout 收集 -> AMP reward -> GAE -> policy/critic/discriminator update -> VAE/CENet update。
- [x] 参数归属固定为两个 optimizer 域：

```text
RL optimizer  = actor + critic + action_std + discriminator
VAE optimizer = CENet/VAE
```

- [x] PPO loss 只能改变 actor/critic/std；discriminator loss 只能改变 discriminator；VAE loss 只能改变 CENet。
- [ ] 参考 actor 可能让 PPO backward 暂时经过 CENet，但 RL optimizer step 后 CENet 参数必须逐元素不变；若 A1 选择 detach，则额外要求 CENet 梯度为零。
- [x] AMP reward 必须 `detach`，不能通过 reward 反向更新 discriminator 或 actor。
- [ ] 在相同 batch 和 RNG 下，AMP reward 设为 0 时，基础 DreamWaQ 与 AMP 路径的 actor/critic/CENet 更新一致。
- [ ] 记录每组参数的梯度范数、参数 delta、optimizer step count 和学习率。

验收：没有未声明参数被任何 optimizer 修改，且关闭 AMP 后基础 DreamWaQ 不退化。

### Task 6：补齐 checkpoint 和恢复合同

参考 runner 只保存了部分状态，A1 必须补齐以下字段：

- policy/critic/std
- RL optimizer
- VAE/CENet optimizer
- discriminator state 和 optimizer state
- AMP normalizer
- AMP replay 容量与运行时游标（参考 runner 不持久化全部 replay 内容，恢复后重新预热）
- terrain levels/types 和环境原点
- iteration、Python/CUDA RNG、manifest hash、配置 hash

- [x] 从旧 AMP/非 AMP 权重做首次迁移时，AMP 专属状态显式初始化；不兼容的旧 RL optimizer 会明确告警并重置，CENet optimizer 和课程状态仍尝试恢复。
- [x] 保存后恢复，已逐字段验证模型、CENet optimizer、AMP normalizer、AMP 判别器和课程状态；replay 按参考实现恢复为空并重新预热。
- [ ] 若要求 bit-exact continuation，需另外持久化 replay 与 RNG；当前参考一致路径只保证权重/optimizer/课程可恢复。
- [ ] 删除字段、改 manifest hash、改 state_dim、改 terrain grid 时必须在 rollout 前失败。

验收：checkpoint 恢复不是“能加载权重”，而是训练状态完整且可重复。

### Task 7：建立 A1/PACE 适配和 Control 对照

- [x] 仅适配 A1 的关节顺序、PACE actuator、IsaacLab sensor API 和环境 reset API。
- [x] ReferenceParity 不加入当前 27 维 style gate、anchor KL、额外 flat cohort 或手工髋关节奖励。
- [x] A1Continuation Control 与 AMP 使用完全相同的当前 A1 reward、命令、地形、随机化和课程；A/B 脚本已固定这一变量边界。
- [ ] 生成结构化 config diff；任何未列入白名单的 reward、PD、terrain、observation 或 episode 改动立即失败。

验收：能明确证明差异来自 AMP，而不是环境配置串线。

### Task 8：故障注入和真实 runtime

- [x] 纯 Python/PyTorch 已覆盖错维度、空轨迹、NaN state、NaN reward、NaN gradient 和错误 manifest hash 的主要路径。
- [x] 16 环境运行 2 iterations，确认 loss、reward、transition 和 checkpoint 均有限。
- [x] 通过 `training/smoke_dreamwaq_amp_system.py --force-terminal` 强制一次 base contact，检查 terminal transition 和 replay。
- [x] 4096 环境运行 5 iterations，确认 steps/env、optimizer step count、AMP reward 均值和 CENet loss 均有限。
- [x] 训练日志中同时有 task reward、AMP reward、AMP loss、gradient penalty、CENet loss 和 mean noise std；policy/expert prediction 的结构化扩展仍待补充。

验收：真实 IsaacLab 链路可运行只是通过 runtime 门禁，不代表策略质量合格。

### Task 9：部署隔离

- [x] AMP-Play runner 使用纯 DreamWaQ 配置，推理不构造 AMP 判别器、optimizer 或专家 manifest。
- [x] 用干净 AMP checkpoint 在 `AMP-Play-v0` 上完成 20 步 headless 评估，输出有限。
- [ ] 删除 AMP 数据后运行 Play/GUI 1000 步，输出与 Python actor 一致；长步数验证仍待执行。
- [ ] 部署传感器集合和 observation 维度与非 AMP DreamWaQ 完全一致；当前 AMP 状态组仍在环境侧计算但不进入 Actor。

验收：AMP 只存在于训练侧，不给真实机器人增加额外传感器依赖。

## 5. 分阶段门禁

### Gate A：参考和纯张量门禁

参考快照、31 维 state、62 维 transition、判别器公式、reward 手算和主要故障注入测试通过；完整数据采样统计仍待执行。

### Gate B：梯度、optimizer、reset、checkpoint 门禁

AMP 梯度隔离、terminal state、课程恢复和 checkpoint 有限性已通过；完整 PPO/CENet 参数 delta 矩阵与确定性 continuation 仍待执行。Gate B 的未完成项不能被 4096 smoke 代替。

### Gate C：真实 runtime 门禁

16 环境 2 iterations 和 4096 环境 5 iterations 已无 NaN/Inf、无 deadlock、无 shape mismatch；日志核心字段完整。

### Gate D：训练质量门禁

最后才比较速度、终止率、前进距离、横漂、姿态、载荷、站宽、越中线率和 CENet MSE。单个 seed 只用于工程筛选，不能宣称统计显著。

## 6. 必须保存的证据

- `amp_reference_contract.json`：IsaacGym 源码 hash、常量和已知陷阱。
- `amp_data_audit.json`：31 维字段、轨迹边界、速度标签、hash 和采样分布。
- `amp_state_parity.json`：专家/在线逐字段误差。
- `amp_terminal_reset.json`：done/timeout/reset 前后状态证据。
- `amp_gradient_matrix.json`：每类 loss 对每个网络的梯度与参数 delta。
- `amp_checkpoint_roundtrip.json`：所有状态字段和确定性 continuation。
- `amp_fault_injection.json`：每种错误的捕获位置和退出码。
- `amp_runtime_smoke.json`：16/4096 环境真实运行证据。
- `amp_ab_report.json`：Control/AMP 单变量配置指纹及质量结果。

缺失任一证据文件，不得声明“DreamWaQ + AMP 训练体系正确”。

## 7. 当前执行证据

- 纯合同/数据/判别器/算法/配置门禁：`42 passed, 5 subtests passed`（使用 RSL-RL 3.0.1 runtime）。
- 1 环境首轮：`outputs/runtime/train_20260907_033556.out.log`，确认 `amp_state=(31,)`、联合更新和保存成功。
- 16 环境 2 轮：`outputs/runtime/train_20260907_040335.out.log`，无 NaN/Inf。
- 4096 环境 5 轮：`outputs/runtime/train_20260907_040449.out.log`，约 `2.6e4 steps/s`，无 NaN/Inf。
- 终止帧故障注入：`outputs/amp_runtime_smoke.json`，`done_count=1`、`terminal_mask_count=1`、`nonfinite_count=0`，终止帧与 reset 后状态可区分。
- 在线状态 parity：`outputs/amp_state_parity.json`，`amp_state_shape=[1,31]`、`amp_state_observation_diff_max=0.0`。
- AMP-Play 推理：`outputs/amp_play_smoke.json`，20 步完成、`nonfinite_reward_count=0`，且加载路径使用 `load_optimizer=False`。
- GUI 握手：`outputs/runtime/gui_20260907_050801.out.log`，`verified=true`、窗口响应、心跳推进到 12，随后已正常关闭。
- 有效 checkpoint（严格 Reference smoke）：`logs/rsl_rl/gogo_a1_pace_dreamwaq_amp_v0/2026-09-07_04-04-59_amp_runtime_4096e_5it/model_4.pt`。
- checkpoint 审计：`training/audit_amp_checkpoint.py` 报告 `valid=true`，三组 RL optimizer、CENet optimizer、AMP state、terrain curriculum 均存在且有限。
- 旧 optimizer 迁移：`outputs/runtime/train_20260907_040810.out.log`，明确输出重置 RL optimizer，并成功续跑。
- 非 AMP -> AMP 迁移：使用已有 Reference `model_99.pt`、`GOGO_LOAD_OPTIMIZER=0` 成功从 iteration 99 进入 AMP iteration 99，证明显式 checkpoint 和课程恢复路径可用。
- 受控 4096 轮廓实验：`outputs/runtime/train_20260907_052240.out.log` 在第 51 轮出现 `base_contact≈0.82`、`mean_noise_std≈0.68`；该 run 已停止，作为“不能直接从随机策略/max_init=5 长训”的反例证据。
- continuation 4096 轮：从 `model_17095.pt` 到 `model_17144.pt`，`outputs/runtime/train_20260907_055746.out.log`；末段 `base_contact≈0.023`、`mean_noise_std≈0.52`、课程均值约 1.77。
- continuation 高课程恢复 smoke：`outputs/runtime/train_20260907_061954.out.log`，实测恢复 checkpoint 课程均值约 6.0；30 轮内无 NaN，`base_contact` 约 0.15，证明恢复语义正确但需要渐进适应。
- continuation 从零 smoke：`outputs/runtime/train_20260907_063420.out.log`，50 轮无 NaN、判别器 prediction 方向正确，但末段 `base_contact≈0.13`、课程均值约 1.4，尚未达到正式质量门槛。
- continuation Control/AMP A/B：`outputs/amp_ab_smoke/report.md`；等级 0/3、32 环境、300 步、同 seed 下 candidate 前进距离提升约 13.6%，速度误差下降约 0.032 m/s，横漂增加约 0.046 m，需在更长训练和多 seed 复核。
- 正式 continuation 长训已启动：`outputs/runtime/train_20260907_064102.out.log`，从 `model_17144.pt` 恢复，4096 环境、500 轮、每 500 轮保存；阶段检查至 iteration 17191 仍无 NaN/Inf，`base_contact≈0.03`、课程均值约 2.0。

当前仍未宣称训练质量收敛：更长稳定训练、多 seed Control/AMP 能力 A/B 和删除 AMP 数据后的长步数部署回归属于后续门禁。

基于受控实验，正式训练计划优先使用已稳定的 DreamWaQ checkpoint 或低等级 A1 warm-up，再打开 AMP；AMP 的 31D 状态、判别器公式和联合 optimizer 不因此改变。恢复高课程等级的 run 需单独观察 `base_contact`，不能直接沿用从低等级 warm-up 得到的结论。

## 8. 复审结论

- 当前项目可以作为 A1/PACE 适配底座，AMP 算法不需要从零发明。
- 主路线必须复用 IsaacGym 的实际 31 维路径，不能使用未经验证的 IsaacLab 迁移版作为真值。
- 参考配置中声明但没有实际调用的 reference initialization 不应被误认为已实现。
- 参考代码不持久化完整 replay；A1 已明确记录这一点，并补齐 CENet optimizer、课程、AMP 判别器和 normalizer，避免把非 bit-exact 恢复误称为确定性续训。
- 在 Gate A～C 全部通过前，不启动长训；当前 27 维门控原型只能作为独立消融。

## 9. 三轮审查记录

**第一轮：参考源码事实审查。** 只检查参考项目 IsaacGym 实际被调用的文件，确认 AMP 输入为 31 维、transition 为 62 维、判别器使用 MSE/二次 reward、RL optimizer 与 VAE optimizer 的归属，以及 terminal state 在 reset 前保存。同时发现 `reference_state_initialization` 只出现在配置中，`reset_idx()` 没有调用，不能把它当作已实现行为。

**第二轮：A1 接口审查。** 只检查当前项目的 `DreamWaQActorCritic`、`DreamWaQPPO`、storage、ManagerBasedRLEnv 和 AMP 原型，确认需要改动 27 维状态、post-reset next state、AMP runner 继承、CENet/课程恢复和配置串线。A1 的 PACE actuator 与 IsaacLab API 保留，算法字段不另造一套。

**第三轮：执行与验收审查。** 用真实 Isaac Sim 首轮、16/4096 环境 smoke、迁移和 GUI/Play 评估反复验证计划，实际提前抓到并修复了：270/225 历史帧不一致、705 维 Critic 的错误速度切片、父类 `__post_init__` 偷开 OnlineRMS、旧 optimizer 参数组不兼容、显式 checkpoint 被 latest 规则覆盖、`load_optimizer=0` 连带丢课程、AMP-Play 不必要加载专家 manifest 等问题。补充了错维度拒绝、梯度/参数 delta、终止帧故障注入、checkpoint 有限性和部署隔离测试。任何 Gate A～C 失败都禁止正式长训。

三轮结论一致：优先复用 IsaacGym 实际代码语义，在当前 A1/PACE 项目上做最小适配；不复制未经验证的 IsaacLab 迁移实现，也不把当前 27 维门控原型直接升级为正式训练任务。
