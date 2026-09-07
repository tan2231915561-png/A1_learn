# DreamWaQ+AMP 归一化与判别器诊断实施计划

> **给执行代理的必需子技能：** 建议按 `subagent-driven-development` 或 `executing-plans` 逐项执行；每一步都先验证再进入下一步。

**目标：** 按参考 IsaacGym 实现补齐 AMP running normalizer 和判别器准确率观测，并在固定条件下比较 AMP reward coefficient `0.5` 与 `1.0`，判断当前 AMP 信号是否足以推动策略学习。

**架构：** 保留现有 31D AMP state、62D transition、PPO/CENet 参数隔离和 checkpoint 合同。将 `AMPStateNormalizer` 扩展为可持久化的 running mean/variance；旧 checkpoint 没有计数器时采用兼容迁移路径。判别器训练仍使用参考的 `+1/-1` MSE 和 gradient penalty，只增加逐批准确率、logit 方差和 reward 方差日志。

**技术栈：** Python 3.11、PyTorch、Isaac Lab 5.1、RSL-RL 3.0.1、pytest、TensorBoard、PowerShell runtime wrapper。

---

### 任务 1：为 normalizer 和准确率写失败测试

**文件：**
- 修改：`gogo-learn/tests/test_amp_reference_discriminator.py`
- 修改：`gogo-learn/tests/test_amp_reference_algorithm.py`
- 修改：`gogo-learn/tests/test_amp_checkpoint_audit.py`

- [x] **步骤 1：写 running normalizer 的失败测试**

```python
def test_amp_normalizer_updates_mean_std_and_count() -> None:
    normalizer = AMPStateNormalizer(torch.zeros(31), torch.ones(31))
    before = normalizer.mean.clone()
    normalizer.update(torch.full((8, 31), 3.0))
    assert not torch.equal(normalizer.mean, before)
    assert torch.all(normalizer.mean > 0.0)
    assert float(normalizer.count) > 1.0e-4
```

- [x] **步骤 2：运行该测试并确认失败**

运行：

```powershell
$env:PYTHONPATH='D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\runtime\rsl_rl_3_0_1;C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn'
& 'D:\NVIDIA\env_isaaclab\Scripts\python.exe' -m pytest gogo-learn/tests/test_amp_reference_discriminator.py::test_amp_normalizer_updates_mean_std_and_count -q
```

预期：失败，原因是 `AMPStateNormalizer` 尚未提供 `update` 或 `count`。

- [x] **步骤 3：写准确率和方差进入 AMP update 返回值的失败测试**

测试构造固定 policy/expert logits，断言 `extra_policy_losses()` 或 `update()` 返回以下键：

```python
assert 0.0 <= losses["amp_discriminator_policy_accuracy"] <= 1.0
assert 0.0 <= losses["amp_discriminator_expert_accuracy"] <= 1.0
assert 0.0 <= losses["amp_discriminator_accuracy"] <= 1.0
assert losses["amp_discriminator_policy_logit_std"] >= 0.0
assert losses["amp_reward_std"] >= 0.0
```

- [x] **步骤 4：运行准确率测试并确认失败**

预期：失败，原因是当前算法只返回 loss 和 logit 均值。

- [x] **步骤 5：写旧 checkpoint 无 `count` 字段仍可加载的失败测试**

```python
state = {"mean": torch.zeros(31), "std": torch.ones(31)}
normalizer = AMPStateNormalizer(torch.zeros(31), torch.ones(31))
normalizer.load_state_dict(state)
assert torch.isfinite(normalizer.mean).all()
assert float(normalizer.count) > 0.0
```

预期：在兼容逻辑实现前失败或报告缺失键。

### 任务 2：实现参考语义的 running normalizer

**文件：**
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_style.py`
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`
- 修改：`gogo-learn/tests/test_amp_reference_discriminator.py`

- [x] **步骤 1：扩展 `AMPStateNormalizer`**

保留 `mean`、`std`、`clip_obs` 接口，新增持久化 `count` 和 `update(states)`。更新使用参考 `RunningMeanStd.update_from_moments` 的合并公式：

```python
batch_mean = states.mean(dim=0)
batch_var = states.var(dim=0, unbiased=False)
batch_count = states.shape[0]
delta = batch_mean - self.mean
total = self.count + batch_count
new_mean = self.mean + delta * batch_count / total
old_var = self.std.square()
second = old_var * self.count + batch_var * batch_count
second = second + delta.square() * self.count * batch_count / total
new_var = second / total
self.mean.copy_(new_mean)
self.std.copy_(torch.sqrt(new_var + self.epsilon).clamp_min(1.0e-4))
self.count.copy_(total)
```

输入必须先转到 normalizer 所在 device、使用浮点类型并检查有限值；空 batch 和非有限 batch 必须抛出 `ValueError`。

- [x] **步骤 2：实现旧 state dict 兼容**

当旧 checkpoint 没有 `count` 时，自动补入 `1e-4`，不因缺少新字段拒绝加载；新 checkpoint 必须保存 `count`。

- [x] **步骤 3：在 discriminator update 后更新统计量**

在 `_amp_training_loss()` 使用归一化前的 policy/expert state 计算完成后，按参考顺序更新：

```python
    self.amp_normalizer.update(policy_state.detach())
    self.amp_normalizer.update(expert_state.detach())
```

更新应在本轮判别器 loss 计算之后进行，避免同一 batch 的前向归一化前后不一致。推理 reward 使用更新后的统计量。

- [x] **步骤 4：运行任务 1 的三个测试，确认通过**

预期：所有新增测试通过，旧 AMP 测试不回归。

- [x] **步骤 5：提交代码变更（合并为 commit `5d8620e`）**

```powershell
git add gogo-learn/gogo_learn/dreamwaq/amp_style.py gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py gogo-learn/tests/test_amp_reference_discriminator.py
git commit -m "fix: align AMP running normalizer with reference"
```

### 任务 3：记录真实判别器准确率和 AMP reward 方差

**文件：**
- 修改：`gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`
- 修改：`gogo-learn/tests/test_amp_reference_algorithm.py`
- 修改：`gogo-learn/tests/test_dreamwaq_amp_cfg.py`

- [x] **步骤 1：在 `_amp_training_loss()` 计算逐类指标**

使用当前参考标签和阈值：

```python
policy_accuracy = (policy_logits < 0.0).float().mean()
expert_accuracy = (expert_logits >= 0.0).float().mean()
overall_accuracy = 0.5 * (policy_accuracy + expert_accuracy)
policy_logit_std = policy_logits.std(unbiased=False)
expert_logit_std = expert_logits.std(unbiased=False)
```

同时在 `process_env_step()` 保存 `raw_reward.std(unbiased=False)`，并在 `update()` 对所有 minibatch 做均值汇总。所有值必须为有限浮点数。

- [x] **步骤 2：把指标写入 loss dict/TensorBoard**

新增键名：

```text
amp_discriminator_policy_accuracy
amp_discriminator_expert_accuracy
amp_discriminator_accuracy
amp_discriminator_policy_logit_std
amp_discriminator_expert_logit_std
amp_reward_std
```

沿用现有 runner 的 `Loss/<key>` 自动写入机制，不改变 actor、critic 或 CENet 的梯度路径。

- [x] **步骤 3：运行单元测试并确认指标范围**

预期：固定 logits 的测试返回准确率在 `[0,1]`，标准差非负且有限；CENet 梯度隔离测试仍通过。

- [x] **步骤 4：提交代码变更（与任务 2 合并为 commit `5d8620e`）**

```powershell
git add gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py gogo-learn/tests/test_amp_reference_algorithm.py gogo-learn/tests/test_dreamwaq_amp_cfg.py
git commit -m "feat: log AMP discriminator accuracy and reward variance"
```

### 任务 4：增加可控的 AMP 系数和固定地形诊断入口

**文件：**
- 修改：`gogo-learn/training/isaaclab_train.py`
- 修改：`gogo-learn/runtime_control.ps1`
- 修改：`gogo-learn/tests/test_runtime_control_contract.py`

- [x] **步骤 1：写环境变量覆盖测试**

断言训练配置支持以下只影响实验分支的覆盖：

```text
GOGO_AMP_REWARD_COEF
GOGO_AMP_NORMALIZER_RESET
GOGO_TERRAIN_DIFFICULTY_MIN
GOGO_TERRAIN_DIFFICULTY_MAX
```

缺少其中一个地形边界时必须拒绝启动，系数必须为有限非负数。

- [x] **步骤 2：实现覆盖**

在训练配置更新阶段读取 `GOGO_AMP_REWARD_COEF`；在创建环境后、reset 前设置 terrain generator 的 difficulty range；`GOGO_AMP_NORMALIZER_RESET=1` 时将 normalizer 恢复为参考初始 `mean=0、std=1、count=1e-4`。默认不改变现有任务行为。

- [x] **步骤 3：运行 runtime contract 测试**

预期：默认启动参数不变，实验覆盖可被静态检查识别，非法值被拒绝。

- [x] **步骤 4：提交代码变更（与任务 2 合并为 commit `5d8620e`）**

```powershell
git add gogo-learn/training/isaaclab_train.py gogo-learn/runtime_control.ps1 gogo-learn/tests/test_runtime_control_contract.py
git commit -m "feat: expose controlled AMP diagnostic overrides"
```

### 任务 5：核心回归和真实 runtime 短跑

**文件：**
- 使用：`gogo-learn/training/smoke_dreamwaq_amp_system.py`
- 使用：`gogo-learn/training/audit_amp_checkpoint.py`
- 输出：`outputs/runtime/amp_normalizer_accuracy_smoke.json`

- [x] **步骤 1：运行 AMP 核心回归**

```powershell
$env:PYTHONPATH='D:\NVIDIA\dependencies\a1_pace_dreamwaq_remote_20260813\runtime\rsl_rl_3_0_1;C:\Users\22319\.config\superpowers\worktrees\A1_Base\dreamwaq-pace-baseline-port\gogo-learn'
& 'D:\NVIDIA\env_isaaclab\Scripts\python.exe' -m pytest gogo-learn/tests/test_amp_reference_contract.py gogo-learn/tests/test_amp_reference_discriminator.py gogo-learn/tests/test_amp_reference_algorithm.py gogo-learn/tests/test_amp_terminal_contract.py gogo-learn/tests/test_amp_env_lifecycle.py gogo-learn/tests/test_amp_checkpoint_audit.py gogo-learn/tests/test_dreamwaq_amp.py gogo-learn/tests/test_dreamwaq_amp_cfg.py -q
```

预期：全部通过，且无非有限张量。

- [x] **步骤 2：运行 16 环境、2 轮实际 AMP smoke**

保存新 checkpoint，检查日志包含六个新增指标；任何 NaN/Inf、环境死锁或指标缺失都停止后续实验。

- [x] **步骤 3：审计 smoke checkpoint**

确认模型、PPO optimizer、CENet optimizer、AMP discriminator、normalizer（含 count）和 terrain state 均存在且有限；旧 checkpoint 兼容加载单测必须通过。

### 任务 6：固定条件 AMP coefficient A/B

**实验边界：**
- 起点：同一有效 checkpoint `model_17643.pt`；两组使用相同 seed=42。
- 环境：4096；训练 100 轮，必要时扩展到 200 轮；保存间隔 100。
- 命令：固定 `vx=0.35、vy=0、yaw=0`。
- 地形：先固定 difficulty `0.0～0.0`，再单独重复 difficulty `0.5～0.5`；不让课程升级干扰第一轮判断。
- A 组：`GOGO_AMP_REWARD_COEF=0.5`。
- B 组：`GOGO_AMP_REWARD_COEF=1.0`。
- 两组均使用 running normalizer，且从同一 normalizer 初始状态开始；改变系数时不加载旧 AMP optimizer 状态。

- [x] **步骤 1：启动 A 组并确认首轮**

确认日志同时出现 policy/expert/overall accuracy、logit 均值/标准差、AMP reward 均值/标准差、速度误差、base contact 和 noise std。

- [x] **步骤 2：启动 B 组并确认首轮**

不得与 A 组并行使用同一 GPU；确认两组配置指纹除系数外完全一致。

- [x] **步骤 3：汇总并比较 100～200 轮趋势**

优先比较：

```text
policy accuracy 是否从高位下降
policy logit 是否向 expert logit 靠近
AMP reward 均值/标准差是否上升
速度误差和 base_contact 是否恶化
动作 noise std 是否塌缩
```

不把“准确率恰好 50%”作为单独成功条件；若策略行为不改善而只是准确率下降，判定为无效。

- [x] **步骤 4：形成中文实验报告**

报告必须记录两个 run 的 checkpoint、日志、TensorBoard event、配置覆盖、git commit、指标均值和结论。只有 A/B 通过后才决定是否恢复长训。

### 任务 7：计划自审清单

- [x] 确认所有生产代码修改都有先失败后通过的测试。
- [x] 确认旧 checkpoint（无 normalizer count）和新 checkpoint 都能加载。
- [x] 确认准确率日志没有改变 actor/CENet 梯度隔离。
- [x] 确认默认配置仍保持参考 AMP 系数 `0.5`，`1.0` 只存在于 A/B 覆盖。
- [x] 确认固定地形 A/B 不会误用 Play runner 或额外传感器。
- [x] 确认没有把 50% accuracy 作为不符合 LSGAN 目标的硬约束。
