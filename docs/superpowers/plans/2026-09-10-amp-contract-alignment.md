# AMP 契约对齐与平地验证实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**目标：** 在不破坏现有 DreamWaQ/PACE 地形基线的前提下，逐项修正 AMP 奖励尺度、状态维度、高度语义和专家 transition 匹配，并用平地实验确认 AMP 风格信号真实有效后再迁移到混合地形。

**架构：** 保留现有 31D/混合地形 checkpoint 作为只读基线，新增严格参考 AMP 平地分支。每个契约先通过纯单元测试和 IsaacLab smoke，再进行短训 A/B；只有通过速度、CENet、站宽、载荷和判别器信号门槛，才进入下一阶段。专家状态初始化只在平地训练分支启用，混合地形和 Play 配置暂不改变。

**技术栈：** Python、PyTorch、IsaacLab、RSL-RL 3.0.1、TensorBoard、unittest。

---

## 当前基线与不变量

- 基线模型：`logs/rsl_rl/gogo_a1_pace_dreamwaq_amp_continuation_v0/2026-09-09_21-09-51_amp_v3_robust_mixed_long3000_save300_20260909/model_22248.pt`。
- 基线评估：平地、100 环境、600 步、seed 42、命令 `(0.35, 0, 0)`、标称动力学。
- 当前专家数据：`data/amp/a1_pace_mpc_v3_actual_merged_mid_speed_20260909`，保留原文件，不覆盖 v3 manifest。
- 每个阶段必须保存独立 run；不得覆盖 `model_22248.pt` 或已有实验日志。
- AMP state 的状态/transition 维度、专家 manifest hash、checkpoint 加载方式必须在日志中明确打印。
- 31D/v3 与 43D/v4 必须使用不同 task id、runner experiment、manifest 和 checkpoint 目录；禁止依赖路径猜测自动切换维度。

## Task 1：冻结基线并建立契约测试

**文件：**
- 修改：`gogo-learn/tests/test_amp_deployment_contract.py`
- 修改：`gogo-learn/tests/test_dreamwaq_amp.py`
- 新建：`gogo-learn/tests/test_amp_contract_alignment.py`

- [ ] **步骤 1：增加失败测试。** 测试以下合同：
  - strict-reference 平地配置启用 `amp_reference_mode`；
  - 参考 AMP state 为 `43 = 12 + 12 + 3 + 3 + 12 + 1`；
  - flat reset 的 root `x/y` 为环境原点；
  - AMP reward 默认不隐式乘 `dt`；
  - transition 采样接受 style id 并使用 `sample_matching()`。
- [ ] **步骤 2：运行纯测试确认失败。**

  ```powershell
  & "D:\NVIDIA\env_isaaclab\Scripts\python.exe" -m unittest discover -s gogo-learn/tests -p "test_amp_contract_alignment.py"
  ```

  预期：新增合同测试失败，旧测试保持通过。
- [ ] **步骤 3：记录当前基线。** 使用 `evaluate_dreamwaq_locomotion.py` 生成 `outputs/runtime/amp_contract_baseline_22248.json`，记录速度、CENet MSE、站宽、载荷、姿态、终止率。
- [ ] **步骤 4：提交测试基线。**

  ```powershell
  git add gogo-learn/tests
  git commit -m "test: freeze AMP contract baseline"
  ```

## Task 2：修正 AMP reward 公式和任务奖励组合

**文件：**
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_style.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`
- 修改：`gogo-learn/training/isaaclab_train.py`
- 新建：`gogo-learn/training/measure_amp_reward_units.py`
- 测试：`gogo-learn/tests/test_amp_contract_alignment.py`

- [ ] **步骤 1：先定义显式 reward 语义。** 将隐藏的 `time_step` 缩放改为显式配置 `amp_reward_time_scale`；strict-reference 平地模式使用 `1.0`，旧 31D 分支继续使用旧值以保证旧 checkpoint 可复现。
- [ ] **步骤 1a：做 reward 单位预检。** 用固定的 100 环境、20 步 rollout 记录 task reward 与 raw AMP reward 的中位数和 P05/P95；禁止在没有这份报告时直接把 `amp_reward_coef` 改成 `2.0`。strict-reference 初始候选值为参考项目 `2.0`，只有当 `median(raw_amp_reward / abs(task_reward))` 落在 `[0.5, 2.0]` 才进入短训；否则先增加显式 `task_reward_scale`，并在配置中记录最终换算。
- [ ] **步骤 1b：固定 normalizer 更新语义。** 判别器输入使用归一化 state，但 running normalizer 必须用归一化前的有限 raw policy/expert state 更新；新增测试禁止把已经归一化的 tensor 再写回 running moments，不复刻参考代码中的变量覆盖问题。
- [ ] **步骤 1c：移除 `amp_style.py` 中的死代码 `discriminator_step()`。** 该函数实现了正确的 `sample_matching()`，但从未被 `_amp_training_loss()` 调用；保留它会让人误以为 style matching 已生效。`_amp_training_loss()` 改为调用该函数或统一删除其中一份。
- [ ] **步骤 1d：修复 `extra_policy_losses()` 在 replay 为空时的回退路径。** 当前直接使用 `obs_batch["amp_state"]` 作为 AMP 判别器输入，可能与 replay 中存储的 raw state 语义不一致；应改为跳过判别器更新直到 replay 有足够样本，或确保回退路径的 normalizer 更新与 replay 路径使用同一 raw state。
- [ ] **步骤 2：确认加法形式。** 最终奖励保持 `task_reward + amp_reward`；不引入 `amp_task_reward_lerp`，不将 task reward 与 AMP reward 做 `lerp` 混合。安全惩罚继续由 task reward 独立承载，AMP 只作为风格奖励叠加。注意：参考项目使用 `predict_amp_reward()` 直接替换或 blend task reward，当前加法形式是明确的设计差异。修正 `dt` 后 AMP reward 上限约 `0.25`，value function 需同时追踪任务和风格信号，训练动力学与参考不同，这是有意为之。 最终奖励保持 `task_reward + amp_reward`；不引入 `amp_task_reward_lerp`，不将 task reward 与 AMP reward 做 `lerp` 混合。安全惩罚继续由 task reward 独立承载，AMP 只作为风格奖励叠加。
- [ ] **步骤 3：取消严格参考平地分支的 terrain AMP 门控。** 地形门控只在旧混合地形分支保留；平地分支权重固定，日志同时输出 raw reward、最终 reward 和有效系数。
- [ ] **步骤 4：写测试。** 验证 `D=1`、`D=-1`、`D=0` 的奖励数值和 task blend 数值，验证旧模式仍可加载旧 checkpoint。
- [ ] **步骤 5：运行测试并提交。**

  ```powershell
  & "D:\NVIDIA\env_isaaclab\Scripts\python.exe" -m unittest discover -s gogo-learn/tests -p "test_amp*py"
  git add gogo-learn/gogo_learn/dreamwaq gogo-learn/isaaclab_ext/a1_locomotion/agents gogo-learn/training gogo-learn/tests
  git commit -m "fix: make AMP reward scale and task blend explicit"
  ```

## Task 3：将 strict-reference AMP state 迁移到 43D

**文件：**
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_contract.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_style.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_reset.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/mpc_amp_dataset.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/mpc_amp_replay.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/mpc_amp_merge.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/envs.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/__init__.py`
- 新建：`gogo-learn/training/convert_mpc_amp_dataset_v4.py`
- 测试：`gogo-learn/tests/test_amp_contract_alignment.py`、`gogo-learn/tests/test_amp_motion_dataset.py`

- [ ] **步骤 1：增加 43D 数据契约测试。** 保留旧 `AMP_STATE_DIM=31`，新增独立的 `AMP_REFERENCE_STATE_DIM=43` 和 `AMP_REFERENCE_TRANSITION_DIM=86`，不得用全局替换破坏 v3。每个 v4 文件包含：

  ```text
  joint_pos(12) + foot_pos_body(12) + base_lin_vel(3)
  + base_ang_vel(3) + joint_vel(12) + base_height(1)
  ```

  相邻帧 transition 为 `86D`。
- [ ] **步骤 2：转换数据而不是覆盖 v3。** `convert_mpc_amp_dataset_v4.py` 从 v3 的实际状态和 `foot_pos_body` 生成 v4 manifest，保留 sequence boundary、style、fps、原始字段和 hash。同步扩展 `mpc_amp_replay.py`、`mpc_amp_merge.py` 的维度检查，使 v3/31D 和 v4/43D 两种 schema 明确分流。
- [ ] **步骤 3：修改 IsaacLab amp_state。** strict-reference 平地配置加入 `amp_foot_pos_body`，并固定顺序 `FL, FR, RL, RR`；旧 31D 配置保持原样。
- [ ] **步骤 2b：replay 只存 raw state，训练时一次性 ablate。** 当前 `process_env_step()` 将 ablated state 存入 replay，`_amp_training_loss()` 再 ablate 一次。`full` 模式下是幂等的无影响操作，但其他 ablation 模式下 replay 中存的是非 raw state。修改为：replay 始终存 raw state，训练时做 ablation。
- [ ] **步骤 3a：修复 `AMP_FEATURE_ABLATIONS` 的 31D 硬编码索引。** `no_base_lin_vel: (12,15)`、`no_base_ang_vel: (15,18)`、`no_base_height: (30,31)` 仅在 31D 布局下正确；43D 布局下应变为 `(24,27)`、`(27,30)`、`(42,43)`。必须按 state_dim 动态计算，否则 43D ablation 将静默地 mask 错误字段。
- [ ] **步骤 3b：修复 `_motion_state()` 的 31D 硬编码检查。** `amp_style.py` 中 `if state.shape[1] != 31` 会拒绝合法的 43D 数据；必须根据 manifest 的 `amp_state_dim` 动态校验。
- [ ] **步骤 4：修改判别器和 loader。** 维度从 manifest 读取，不再硬编码 31；旧 v3 checkpoint 只能进入旧 runner，strict-reference 43D runner 拒绝错误维度。
- [ ] **步骤 4a：注册独立任务。** 在 `a1_locomotion/__init__.py` 注册 `Gogo-A1-PACE-DreamWaQ-AMP-Reference43D-Flat-v0` 及对应 Play task；在 `rsl_rl_ppo_cfg.py` 新建独立 43D runner，使用新的 experiment name 和 manifest。不得复用现有 `AMP-Flat-v0` 的 31D runner。
- [ ] **步骤 5：执行数据审计。**

  ```powershell
  & "D:\NVIDIA\env_isaaclab\Scripts\python.exe" training\audit_a1_mpc_amp_replay.py --dataset data\amp\a1_pace_mpc_v4_reference_flat --report outputs\amp_reviews\v4_flat_audit.json
  ```

  预期：`passed=true`、所有数值有限、state/transition 为 `43/86`、11 种 style 存在；同时用 loader 单测验证每个 transition 的两帧来自同一 sequence。
- [ ] **步骤 6：提交。**

  ```powershell
  git add gogo-learn/gogo_learn gogo-learn/isaaclab_ext gogo-learn/training gogo-learn/tests data/amp/a1_pace_mpc_v4_reference_flat
  git commit -m "feat: add strict reference 43D AMP state contract"
  ```

## Task 4：统一 base_height 语义

**文件：**
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/mdp.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_reset.py`
- 修改：`gogo-learn/training/convert_mpc_amp_dataset_v4.py`
- 测试：`gogo-learn/tests/test_amp_contract_alignment.py`

- [ ] **步骤 1：strict-reference 平地统一为 world root z。** 平地 AMP observation 的 `base_height` 直接取 `root_pos_w[:, 2]`；平面高度固定为 0，和专家 v4 的 `root_pos[:,2]` 同义。
- [ ] **步骤 1a：明确范围。** 这一步只解决平地语义一致性，不声称已经解决复杂地形高度；混合地形仍必须在后续使用 terrain-relative 专家数据或地形投影。
- [ ] **步骤 2：保留旧混合地形的 terrain-relative 31D 逻辑。** 不修改旧 checkpoint 的输入语义。
- [ ] **步骤 3：加入一致性测试。** 在平地 mock 环境中断言策略和专家高度差异小于 `1e-5`；人为改变 terrain scanner 值时，strict-reference 高度不随 scanner 改变。
- [ ] **步骤 4：提交。**

  ```powershell
  git add gogo-learn/isaaclab_ext gogo-learn/gogo_learn gogo-learn/training gogo-learn/tests
  git commit -m "fix: align flat AMP base height semantics"
  ```

## Task 5：按命令匹配专家 transition

**文件：**
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_style.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/storage.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/envs.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/mdp.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py`
- 测试：`gogo-learn/tests/test_amp_contract_alignment.py`

- [ ] **步骤 1：固定 style id 映射。** 使用现有 `amp_style_ids_from_commands()`，明确 `1..11` 与 manifest style 名称一一对应；非法/零命令返回 `stand`。
- [ ] **步骤 2：将 style id 存入 rollout。** `DreamWaQAMPEnv` 提供 `get_amp_style_ids()`；`DreamWaQPPO.act()` 在 transition 中记录；`DreamWaQRolloutStorage` 在 flatten/minibatch 时同步返回。
- [ ] **步骤 2a：锁定时间点。** style id 必须在 `act()` 采样动作前读取，并随该动作对应的当前状态保存；不能在 `process_env_step()` 中读取已经可能重采样后的 command。
- [ ] **步骤 3：使用匹配采样。** 将 `_amp_training_loss(policy_state, policy_next_state, style_ids)` 改为：

  ```python
  expert_state, expert_next_state = self.amp_dataset.sample_matching(style_ids)
  ```

  对缺少 style 的旧 checkpoint/旧模式保留 `sample_random()` 回退，并在日志中打印回退计数。
- [ ] **步骤 4：增加分布测试。** 构造 6 个命令，断言采样到的专家 style id 与目标一致；检查不跨序列边界。
- [ ] **步骤 4a：增加在线统计。** 每个 PPO update 输出 `style_match_fraction`、各 style policy/专家样本数和 `random_sampling_fallback_count`；strict-reference 平地训练中 `style_match_fraction` 必须为 `1.0`。
- [ ] **步骤 5：提交。**

  ```powershell
  & "D:\NVIDIA\env_isaaclab\Scripts\python.exe" -m unittest discover -s gogo-learn/tests -p "test_amp*py"
  git add gogo-learn/gogo_learn gogo-learn/isaaclab_ext gogo-learn/tests
  git commit -m "feat: match AMP experts to command styles"
  ```

## Task 6：验证平地 strict-reference AMP，不进入混合地形

**文件：**
- 修改：`gogo-learn/training/evaluate_dreamwaq_locomotion.py`
- 修改：`gogo-learn/training/smoke_dreamwaq_amp_system.py`
- 修改：`gogo-learn/training/isaaclab_dreamwaq_teleop_follow.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/__init__.py`
- 修改：`gogo-learn/isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`
- 新建：`gogo-learn/training/compare_amp_contract_variants.py`
- 输出：`outputs/amp_reviews/strict_reference_flat_*.json`

- [ ] **步骤 1：运行系统 smoke。**

  ```powershell
  python training/smoke_dreamwaq_amp_system.py --task Gogo-A1-PACE-DreamWaQ-AMP-Reference43D-Flat-v0 --num-envs 8 --steps 4 --headless
  ```

  smoke 脚本必须同时检查环境 `amp_state.shape[-1] == 43`、专家 loader 的 transition `shape[-1] == 86`、reset/step 和 finite；缺任何一项都失败。
- [ ] **步骤 1a：运行 reward 单位预检。** 使用 `measure_amp_reward_units.py` 输出 JSON，字段必须包含 `task_reward_median`、`raw_amp_reward_median`、`amp_task_ratio_median`、`amp_reward_p05`、`amp_reward_p95`；脚本对 task reward 采用 `max(abs(task_reward), 1e-6)`，避免零/负奖励造成无穷比值。
- [ ] **步骤 2：从 `model_22248.pt` 只加载 Actor/CENet。** strict-reference AMP 判别器、normalizer、optimizer 全部新建；不得把 31D AMP 状态或旧判别器权重硬加载到 43D 分支。
- [ ] **步骤 2a-replay：`amp_state_dict()` 保存 replay 内容或明确声明不保存。** 当前只存 `amp_replay_size`，恢复后 replay 为空，前几步 PPO update 走 fallback。strict-reference 新分支必须在 save 时序列化 replay states/next_states/styles（或接受此行为并在日志中记录 `replay_cold_start=true`），load 时如果 replay 为空则跳过 discriminator update 直到积累足够样本。
- [ ] **步骤 2a：固定加载合同。** evaluator、GUI 和训练 runner 都根据 task 配置选择维度；checkpoint 中的 `amp_state_dim`、manifest hash 和当前 runner 维度必须同时匹配，否则立即报错。43D 分支必须继承 continuation runner 的 Actor/CENet 配置（`history_includes_current=False`、OnlineRMS 和 CENet decoder 维度保持与 `model_22248` 一致），只能替换 AMP state/判别器契约；禁止直接套用 `GogoA1PaceDreamWaQAMPRunnerCfg`，因为它的 history、normalization 和 CENet 配置与 `model_22248` 不兼容。
- [ ] **步骤 3：平地短训 100 轮。** 4096 环境、固定命令 `(0.35,0,0)`、保存 100 轮，记录：
  - policy/expert/overall discriminator accuracy；
  - raw/final AMP reward mean/std；
  - CENet MSE；
  - `base_velocity/error_vel_xy`；
  - front/rear stance width；
  - front/rear load fraction；
  - roll/pitch、终止率。
- [ ] **步骤 4：验收门槛。**
  - 无 NaN/Inf；
  - AMP reward std 至少达到旧基线 `0.0008` 的 5 倍，即 `>=0.004`；
  - CENet MSE 不得比 `model_22248` 增加超过 20%；
  - 速度误差不增加超过 10%；
  - 站宽 P05 不减少超过 10%；
  - 100 个评估环境中 `envs_with_done <= 2`；
  - 第 50～100 轮的 overall discriminator accuracy 移动平均必须低于 `0.99`，不要求精确等于 `0.50`。
- [ ] **步骤 5：未通过则停止。** 不迁移到混合地形，生成失败报告，定位是 reward、state 还是采样分布。

## Task 7：恢复专家状态初始化并做平地能力对比

- [ ] **步骤 1：strict-reference 平地保留已实现的 9074 个合法专家 reset 帧。** 继续验证 root x/y 在环境原点、状态有限、支撑脚合法。
- [ ] **步骤 1a：初始化 DreamWaQ 历史。** reset 后用当前合法专家状态计算完整 policy observation，并将该 observation 重复填充到 CENet 所需的 `history_length` 帧；零历史只允许作为单独的负对照 A/B，不得成为正式配置。测试首个 reset observation 的 history 每帧 shape、有限性和帧间一致性。
- [ ] **步骤 1b-force：严格参考平地分支禁用 reset 外力事件。** `base_external_force_torque` 和 `push_robot` 在 strict-reference 平地 A/B 中必须设为 None 或 `EventTermCfg(func=None)`；否则专家 reset 后机器狗仍可能带有随机外力启动。旧混合地形分支保持不变。
- [ ] **步骤 1b：reset 也按命令匹配 style。** 当前命令为前进时只从 `forward_slow/medium/fast` 合法帧采样，侧移、后退、旋转和混合命令使用对应 style；不得在固定前进短训中随机初始化成纯旋转或侧移姿态。
- [ ] **步骤 2：分别进行初始化开/关 A/B。** 除初始化开关外保持随机种子、环境、命令、网络和 reward 完全一致。
- [ ] **步骤 3：验收。** 专家初始化必须降低早期 base contact、提高 AMP reward 的有效方差，且不损害最终速度误差和 CENet MSE。
- [ ] **步骤 4：提交平地结果和配置。** 只有 A/B 通过，才允许默认启用平地专家初始化。

## Task 8：迁移到混合地形前的门禁

- [ ] 不直接把平地专家 root z/foot state 复制到楼梯或粗糙地形。
- [ ] 先实现 terrain-relative 专家 v4 数据或地形投影 reset；否则混合地形 strict-reference 分支保持关闭。
- [ ] 在低难度混合地形运行 100 轮 pilot，AMP 系数固定、不使用 terrain gate，确认高度语义和 style matching 不退化。
- [ ] 通过固定等级 0、3、5 的 100 环境能力评估后，才允许开始长训。

## 风险门禁

- [ ] **动力学域差异门禁：** strict-reference 平地第一轮只使用标称摩擦、质量、增益和无外力环境；完成风格 A/B 后，再单独打开 PACE 随机化。否则不能把判别器准确率变化归因于风格。
- [ ] **专家 reset 风格门禁：** 记录 reset style histogram，固定前进命令时非前进 style 占比必须为 `0`；随机命令训练时记录每个 style 的有效帧数，低于 `100` 帧的 style 不得单独宣称已验证。
- [ ] **动作/历史一致性门禁：** reset 后第一步的 policy history、AMP state、命令和 root velocity 必须来自同一 style；若 history 中包含默认站立帧，实验直接判定无效。
- [ ] **数据坐标门禁：** v4 的 `joint_names`、`foot_names`、四元数顺序、body-frame/world-frame 速度转换必须与 IsaacLab runtime 审计逐项相等；不能只检查数组维度。
- [ ] **奖励符号门禁：** task reward blend 前记录 reward 的最小值、最大值和中位数；如果 task reward 大量为负，必须先定义裁剪/归一化规则，不能直接套用参考的 `task_reward_lerp=0.3`。
- [ ] **恢复门禁：** 43D checkpoint 必须以 `load_optimizer=False` 从 Actor/CENet 权重初始化，AMP discriminator、normalizer、replay 和 optimizer 单独新建；任何维度或 manifest hash 不匹配都必须硬失败。

## 回滚策略

- 旧 31D 任务、旧 checkpoint、旧 manifest 永不覆盖。
- 任何 43D checkpoint 只用于 strict-reference runner；旧 GUI/部署继续使用 31D loader。
- 若任一门禁失败，恢复到 `model_22248.pt` 及旧任务配置，不删除新实验日志。



