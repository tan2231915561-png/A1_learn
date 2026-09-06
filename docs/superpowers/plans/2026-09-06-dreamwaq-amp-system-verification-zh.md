# DreamWaQ + AMP 联合训练体系白盒验收实施计划

> **供智能体执行：** 必须使用 `subagent-driven-development`（推荐）或 `executing-plans`，逐任务实施并在每个检查点复审。所有步骤使用复选框跟踪。

**目标：** 在不依赖最终运动效果的前提下，逐层证明 A1 的 DreamWaQ、PPO 与 AMP 数据、奖励、梯度、优化器、reset 和 checkpoint 链路实现正确，并建立失败即停止的训练的自动门禁。

**架构：** 以参考仓库的可执行 Isaac Lab 迁移版为 AMP/DreamWaQ 行为源，优先复用其 42 维 AMP state、专家初始化、terminal state、Replay、判别器 reward 和 update 顺序；A1/PACE 只负责资产、关节顺序、地形和运行时适配。旧 legacy 代码只用于发现兼容陷阱，不作为维度或时序的权威。验证顺序严格从参考行为等价的纯张量测试到 16 环境 runtime，再到同起点 A/B；下层未通过时不得启动上层训练。

**技术栈：** Python 3.11、PyTorch、Isaac Lab 5.1、RSL-RL 3.0.1、`unittest`、TensorBoard、NPZ/JSON manifest。

---

## 1. 验收边界

本计划证明的是“代码体系按定义 graded update”，不是“最终策略一定好看”。两类验收必须分开：

1. **体系正确性验收：** 张量含义、时序、reward、梯度、optimizer、reset、checkpoint 和部署依赖均符合合同。
2. **策略质量验收：** 速度、终止率、姿态、足端、载荷和地形能力是否改善。

只有第一类全部通过，第二类结果才具有解释价值。

当前结果对应基线提交：`60a8e8e chore: checkpoint existing AMP prototype`。本计划修订以环境变量 `DREAMWAQ_REFERENCE_ROOT` 指向的参考仓库为源代码证据，避免把某台机器的绝对路径写进合同。

## 2. 目标数据流与参数所有权

```text
policy/history obs -> DreamWaQ CENet -> velocity + latent -> actor -> action
critic obs -----------------------------------------------> critic -> value

expert AMP state(t,t+1) ------+
                               +-> discriminator -> detached AMP reward
policy AMP state(t,t+1) ------+                         |
                                                        + task reward -> GAE/PPO

PPO loss                -> 独立 policy/critic optimizer
discriminator loss      -> 独立 discriminator optimizer
CENet/VAE loss          -> 独立 VAE/CENet optimizer
Reference initialization -> 85% expert state；其余 reset 使用默认状态
```

必须同时通过“梯度来源”和“参数更新归属”两张表。参考迁移版 actor 可能让 PPO 梯度暂时经过 VAE，但 policy optimizer 不包含 VAE 参数；因此不能把“CENet 有梯度”误报为“CENet 被 PPO 更新”。

| backward 来源 | Actor/Critic | CENet | Discriminator | Anchor |
|---|---:|---:|---:|---:|
| PPO loss | 有 | 允许有瞬时梯度，但参数不得更新 | 无 | 不适用 |
| CENet loss | 无 | 有 | 无 | 无 |
| Discriminator loss | 无 | 无 | 有 | 无 |
| A1GatedAblation anchor KL | 有 | 按显式 detach 合同 | 无 | 永远不变 |

## 3. 文件边界

**新增：**

- `gogo-learn/gogo_learn/dreamwaq/amp_contract.py`：唯一的 42 维 AMP 状态打包、transition、terminal replacement 和 reward blend 纯张量合同。
- `gogo-learn/gogo_learn/dreamwaq/amp_audit.py`：参数梯度、optimizer 参数集合和 checkpoint 完整性审计。
- `gogo-learn/tests/test_amp_system_contract.py`：状态、时序、reward 和配置差异测试。
- `gogo-learn/tests/test_amp_gradient_ownership.py`：四类 backward 梯度矩阵。
- `gogo-learn/tests/test_amp_checkpoint_continuation.py`：非 AMP 迁移与确定性断点续训。
- `gogo-learn/training/smoke_dreamwaq_amp_system.py`：16 环境故障注入 runtime。
- `gogo-learn/training/audit_amp_dataset.py`：42 维专家数据、速度标签和来源 hash 门禁。
- `docs/superpowers/plans/2026-09-06-dreamwaq-amp-reference-contract.json`：参考文件 hash、常量和允许差异账本。

**修改：**

- `gogo-learn/gogo_learn/dreamwaq/amp_style.py`：专家数据统一调用 `amp_contract.py`，不再自行拼接字段。
- `gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`：修复 runner 继承、reward 注入、optimizer 与 checkpoint。
- `gogo-learn/gogo_learn/dreamwaq/runner.py`：抽出可复用的 DreamWaQ/CENet/课程状态保存和恢复方法。
- `gogo-learn/isaaclab_ext/a1_locomotion/mdp.py`：在线 AMP state 与 terminal state 使用统一打包函数。
- `gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py`：建立同环境 Control/AMP 两个任务。
- `gogo-learn/isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`：增加 Control runner、低权重 AMP runner 和审计开关。
- `gogo-learn/training/isaaclab_train.py`：在首轮前执行参数所有权与恢复合同检查。
- `gogo-learn/training/evaluate_dreamwaq_locomotion.py`：增加 AMP gate、style、判别器与部署独立性诊断。

**参考源文件映射：**

- `https-github-com-yusongmin1-my-unitree/work/repo-full/isaaclab_exts/go2_isaaclab/go2_isaaclab/envs/go2_amp_dreamwaq_env.py`：在线 42 维状态、terminal state 保存、85% reference initialization 和 reset 顺序。
- `https-github-com-yusongmin1-my-unitree/work/repo-full/isaaclab_exts/go2_isaaclab/go2_isaaclab/amp/motion_loader.py`：49 维原始帧到 42 维 AMP state 的重排与连续时间采样。
- `https-github-com-yusongmin1-my-unitree/work/repo-full/isaaclab_exts/go2_isaaclab/go2_isaaclab/rl/ppo_dreamwaq_amp.py`：PPO、VAE、AMP 的 update 顺序和 reward 公式。
- `https-github-com-yusongmin1-my-unitree/work/repo-full/isaaclab_exts/go2_isaaclab/go2_isaaclab/rl/amp_discriminator.py`：84 维 transition 判别器、MSE label 和 gradient penalty。
- `https-github-com-yusongmin1-my-unitree/work/repo-full/tests/migration/`：现有 42 维 shape、storage、reference-init 和算法合同测试。

参考仓库中的 `legacy_gym/.../Go2_AMP_DreamWaQ.py` 与 `rsl_rl/datasets/motion_loader.py` 存在 31/42 维声明不一致。该矛盾必须由测试显式捕获；不能以“参考代码存在”为理由跳过维度验证。

## 4.1 参考优先级与两种模式

实现时按以下优先级取舍：

1. `isaaclab_exts/go2_isaaclab` 的可运行迁移代码和 `tests/migration` 是结构、维度、reset、optimizer 和 checkpoint 的第一来源。
2. `rsl_rl` 与 `legacy_gym` 是 reward 公式、AMP 判别器标签、reference initialization 和 update 顺序的交叉来源；只有与迁移版测试一致的部分才可采用。
3. 当前 A1 原型只提供已有数据和 PACE 适配，不得覆盖参考合同。

主路线是 **ReferenceParity**：42 维状态、84 维 transition、MSE 判别器、`dt × 0.5` reward、85% 专家初始化、100 万 replay、policy/discriminator/VAE 三个独立 optimizer。当前 27 维、style gate、anchor KL 原型标记为 **A1GatedAblation**，只能做对照实验，不能与 ReferenceParity 共用 task id、checkpoint 或验收报告。旧 legacy 的共享 RL optimizer 不作为 A1 默认实现。

## 5. 分层实施与白盒证明

### Task 0：建立参考快照和差异账本

所有命令通过项目启动器提供的 `$env:ISAACLAB_PYTHON` 执行；该变量必须指向已安装 Isaac Lab 依赖的 Python，不把某台机器的盘符写入测试脚本。

- [ ] **Step 1：记录参考文件 hash 和版本**

对以下文件计算 SHA-256，并写入 `docs/superpowers/plans/2026-09-06-dreamwaq-amp-reference-contract.json`。命令中的 `$env:DREAMWAQ_REFERENCE_ROOT` 指向参考仓库根目录：

```text
isaaclab_exts/go2_isaaclab/go2_isaaclab/envs/go2_amp_dreamwaq_env.py
isaaclab_exts/go2_isaaclab/go2_isaaclab/amp/motion_loader.py
isaaclab_exts/go2_isaaclab/go2_isaaclab/amp/reference_init.py
isaaclab_exts/go2_isaaclab/go2_isaaclab/rl/ppo_dreamwaq_amp.py
isaaclab_exts/go2_isaaclab/go2_isaaclab/rl/amp_discriminator.py
tests/migration/test_amp_motion_loader.py
tests/migration/test_complete_algorithm_contract.py
```

- [ ] **Step 2：冻结可验证常量**

账本必须明确记录：`amp_state_dim=42`、`transition_dim=84`、`hidden_dims=[1024,512]`、`amp_reward_coef=0.5`、AMP reward 外部系数 `0.02`、`replay_capacity=1_000_000`、`reference_init_probability=0.85`、`dt=0.02`。

- [ ] **Step 3：加入 legacy 维度陷阱测试**

旧 loader 若返回 31 维或在线 state 与 expert state 不同维度，测试必须失败并指出来源文件；不能通过自动 padding、截断或改变 discriminator 输入维度来“修复”。

- [ ] **Step 4：运行参考测试并提交快照**

```powershell
& $env:ISAACLAB_PYTHON -m pytest "$env:DREAMWAQ_REFERENCE_ROOT\tests\migration\test_amp_motion_loader.py" "$env:DREAMWAQ_REFERENCE_ROOT\tests\migration\test_complete_algorithm_contract.py" -q
git add docs/superpowers/plans/2026-09-06-dreamwaq-amp-reference-contract.json
git commit -m "test: freeze reference AMP contract"
```

预期：参考迁移测试全部通过；旧 legacy 的 31/42 不一致被单独记录为已知陷阱。

### Task 1：冻结参考项目的 42 维 AMP 状态合同

主路线严格采用迁移版参考合同：`joint_pos(12) + foot_pos_body(12) + base_lin_vel_b(3) + base_ang_vel_b(3) + joint_vel(12) = 42`。不加入 root height、foot velocity 或 command；这些字段属于不同实现，混入会改变判别分布。当前 A1 的 27 维 speed-agnostic 原型只保留作 Control 对照，不得冒充参考实现。

- [ ] **Step 1：先写失败测试**

在 `tests/test_amp_system_contract.py` 写入：

```python
import torch
from gogo_learn.dreamwaq.amp_contract import pack_amp_state


def test_pack_amp_state_has_one_canonical_order():
    joint = torch.arange(12, dtype=torch.float32).reshape(1, 12)
    feet = torch.arange(12, 24, dtype=torch.float32).reshape(1, 4, 3)
    linear = torch.tensor([[24.0, 25.0, 26.0]])
    angular = torch.tensor([[27.0, 28.0, 29.0]])
    joint_vel = torch.arange(30, 42, dtype=torch.float32).reshape(1, 12)
    state = pack_amp_state(joint, feet, linear, angular, joint_vel)
    assert state.shape == (1, 42)
    assert torch.equal(state, torch.arange(42, dtype=torch.float32).reshape(1, 42))
```

- [ ] **Step 2：运行并确认因模块不存在而失败**

```powershell
& $env:ISAACLAB_PYTHON -m unittest tests.test_amp_system_contract -v
```

预期：`ModuleNotFoundError: gogo_learn.dreamwaq.amp_contract`。

- [ ] **Step 3：实现唯一打包函数**

```python
AMP_STATE_DIM = 42


def pack_amp_state(joint_pos, foot_pos_body, base_lin_vel_b, base_ang_vel_b, joint_vel):
    if joint_pos.shape[-1] != 12 or foot_pos_body.shape[-2:] != (4, 3):
        raise ValueError("AMP joint/foot shape mismatch")
    if base_lin_vel_b.shape[-1] != 3 or base_ang_vel_b.shape[-1] != 3 or joint_vel.shape[-1] != 12:
        raise ValueError("AMP velocity shape mismatch")
    state = torch.cat(
        (joint_pos, foot_pos_body.flatten(-2), base_lin_vel_b, base_ang_vel_b, joint_vel),
        dim=-1,
    )
    if state.shape[-1] != AMP_STATE_DIM or not torch.isfinite(state).all():
        raise ValueError("AMP state must be finite 42D")
    return state
```

- [ ] **Step 4：让专家 loader 和在线 observation 都调用该函数**

不得保留第二套 `np.concatenate` 或隐式 ObservationGroup 拼接逻辑。

- [ ] **Step 5：运行测试并提交**

```powershell
cmd /c run_windows_pace_dreamwaq_tests.cmd
git add gogo-learn/gogo_learn/dreamwaq/amp_contract.py gogo-learn/gogo_learn/dreamwaq/amp_style.py gogo-learn/isaaclab_ext/a1_locomotion/mdp.py gogo-learn/tests/test_amp_system_contract.py
git commit -m "test: freeze canonical AMP state contract"
```

预期：完整测试通过，在线与离线 AMP state 不再存在独立字段顺序。

### Task 2：证明专家数据与仿真在线观测同义

- [ ] **Step 1：为每种 style 采样首帧、中间帧和末帧**

断言 joint/foot 顺序、单位、坐标系、FPS、四元数范数和所有字段有限。

- [ ] **Step 2：增加 golden-state 注入测试**

将专家帧的关节位置、根姿态和根速度写入 8 个 Isaac Lab 环境，`sim.forward()` 后读取在线 `amp_state`：

```python
torch.testing.assert_close(
    online_amp_state,
    expert_amp_state,
    rtol=1.0e-4,
    atol=2.0e-3,
)
```

足端位置误差超过 `2 mm`、关节误差超过 `1e-4 rad` 或坐标轴符号不一致均失败。

- [ ] **Step 3：验证 transition 不跨轨迹边界**

```python
assert transition.trajectory_id == next_transition.trajectory_id
assert abs((next_transition.time_s - transition.time_s) - 0.02) < 1.0e-7
```

- [ ] **Step 4：验证 normalizer**

专家全集归一化后，每个非恒定维度满足 `abs(mean) < 1e-4`、`abs(std - 1) < 1e-3`；恒定维度使用最小标准差且输出有限。

- [ ] **Step 5：验证参考 42 维数据门禁**

每个运动的实际线/角速度必须落入其 style 区间，且 `joint_vel` 必须与位置差分一致（50 Hz，误差不超过 `5e-3 rad/s`）。当前 `forward_fast` 命令 `0.9 m/s` 而数据约 `0.17 m/s`，因此必须先重新生成或重新标注该轨迹；测试输出 `reference_42d_ready=False` 时，训练入口必须拒绝启动，不能静默退回 27 维。

验收命令必须同时检查：

```powershell
& $env:ISAACLAB_PYTHON gogo-learn\training\audit_amp_dataset.py --manifest gogo-learn\data\amp\a1_pace_mpc_v1\manifest.json --expected-dim 42 --require-speed-fidelity
```

预期：所有 11 类动作通过，输出 `reference_42d_ready=True`；任一速度、关节差分、足端坐标或 manifest hash 不通过，退出码非零。

- [ ] **Step 6：运行并提交**

```powershell
& $env:ISAACLAB_PYTHON -m unittest tests.test_amp_motion_dataset tests.test_amp_motion_replay_metrics tests.test_amp_system_contract -v
git commit -am "test: prove AMP expert and online state parity"
```

### Task 3：证明 reference initialization、reset 与 terminal transition 正确

参考实现使用 reset 前 terminal AMP state 替换 done 环境的 `next_state`。不能用 reset 后站立状态伪造摔倒前下一帧，也不能靠简单丢弃掩盖时序错误。

- [ ] **Step 1：写纯张量 terminal replacement 测试**

```python
from gogo_learn.dreamwaq.amp_contract import replace_terminal_next_state

next_state = torch.full((3, 42), 10.0)
terminal_state = torch.full((3, 42), 20.0)
dones = torch.tensor([False, True, False])
result = replace_terminal_next_state(next_state, terminal_state, dones)
assert torch.equal(result[1], terminal_state[1])
assert torch.equal(result[[0, 2]], next_state[[0, 2]])
```

- [ ] **Step 2：在环境 step 返回 extras 中保存 reset 前 terminal AMP state**

字段合同固定为：

```python
extras["amp_terminal_state"] = terminal_state
extras["amp_terminal_mask"] = dones.clone()
```

- [ ] **Step 3：构造强制 base-contact 的 16 环境测试**

断言 replay 中 done transition 的下一帧等于 terminal state，且不等于 reset 后默认站姿。

- [ ] **Step 4：验证 timeout bootstrap 与 AMP terminal 互不覆盖**

timeout 仍按 PPO value bootstrap；AMP transition 仍使用 timeout 前真实状态。

- [ ] **Step 5：验证参考状态初始化概率和物理合法性**

固定 seed 执行 10,000 次 reset，`reference_init` 命中比例必须在 `0.85 ± 0.02` 内；命中的根姿态、关节位置、关节速度和 42 维 AMP state 必须有限，足端不得低于地面 `5 mm` 以上，软关节限制违反率为 0。未命中 reset 的初始状态必须与参考默认 reset 完全一致。

- [ ] **Step 6：验证课程更新顺序**

首次 reset 不得改变任何 terrain level；后续 reset 必须先读取终止前位置/状态，再更新课程和环境原点。用一个成功 timeout、一个 base-contact termination 和一个纯旋转 timeout 分别断言升级、降级和保持不变。

- [ ] **Step 7：运行并提交**

```powershell
cmd /c run_windows_pace_dreamwaq_tests.cmd
git commit -am "fix: preserve terminal AMP transitions across resets"
```

### Task 4：按参考公式单独证明判别器数学正确

- [ ] **Step 1：固定小数据集训练 200 次**

输入为可人工区分的 expert/policy 高斯分布。标签必须严格为 expert=`+1`、policy=`-1`，损失为两者 MSE 的平均；交换标签后方向必须反转。

- [ ] **Step 2：相同分布不可被凭空分开**

expert 和 policy 使用同一批 transition 时，验证准确率长期接近随机水平，而不是通过 batch 顺序、style id 或设备信息泄漏达到 100%。

- [ ] **Step 3：验证 reward 单调性和界限**

```python
assert reward(expert_like_logit) > reward(policy_like_logit)
assert torch.isfinite(reward).all()
assert reward.min() >= 0.0
assert reward.max() <= 5.0
```

- [ ] **Step 4：验证 gradient penalty**

常数判别器的 penalty 接近 0；放大输入梯度后 penalty 严格增加；任何 NaN/Inf 立即抛错。

- [ ] **Step 5：验证 style 条件采样**

参考模式不把 style id 作为判别器输入，也不允许通过 style id 泄漏标签。专家 transition 按参考 `MotionWeight` 采样；缺失轨迹或零权重必须抛出异常，不能退化为随机全库采样。A1GatedAblation 的 style gate 只能在独立 task 中验证。

- [ ] **Step 6：运行并提交**

```powershell
& $env:ISAACLAB_PYTHON -m unittest tests.test_dreamwaq_amp -v
git commit -am "test: verify AMP discriminator objectives"
```

### Task 5：按参考公式证明 reward 只注入一次且尺度正确

- [ ] **Step 1：把 reward blend 抽成纯函数**

```python
def reference_amp_reward(discriminator_output, amp_reward_coef=0.5, dt=0.02):
    with torch.no_grad():
        base = torch.clamp(1.0 - 0.25 * (discriminator_output - 1.0).square(), min=0.0)
        return dt * float(amp_reward_coef) * base.squeeze(-1)
```

- [ ] **Step 2：验证四个不变量**

```python
prediction = torch.tensor([[-1.0], [1.0], [3.0]], requires_grad=True)
reward = reference_amp_reward(prediction)
torch.testing.assert_close(reward, torch.tensor([0.0, 0.01, 0.0]))
assert not reward.requires_grad
assert torch.isfinite(reward).all()
```

- [ ] **Step 3：验证没有重复乘 `dt`**

对同一 transition 手算 `0.02 × 0.5 × clamp(1 - 0.25(D-1)^2, 0)`，并与 storage 中实际 reward 精确比较。参考实现只在 reward 函数中乘一次 `dt`；runner 不得再次乘 `dt`。若采用 A1GatedAblation 的 gate，gate 只能乘在完整 reference reward 之后。

- [ ] **Step 4：记录尺度比**

每轮输出：`amp_raw_mean`、`amp_weighted_mean`、`task_reward_mean`、`abs(amp)/abs(task)` 和 gate fraction。比例非有限或超过配置上限立即停止。

- [ ] **Step 5：运行并提交**

```powershell
cmd /c run_windows_pace_dreamwaq_tests.cmd
git commit -am "test: make AMP reward injection auditable"
```

### Task 6：证明三个 optimizer 与四类梯度互不串线

- [ ] **Step 1：建立参数集合审计**

迁移版参考项目的 optimizer 域是：policy/critic optimizer、discriminator optimizer、VAE/CENet optimizer 三个独立域。三个域的参数不能交叉；梯度也必须隔离：

```python
groups = {
    "actor": parameter_ids(policy.actor),
    "critic": parameter_ids(policy.critic),
    "discriminator": parameter_ids(discriminator),
    "cenet": parameter_ids(policy.vae),
    "anchor": parameter_ids(anchor_policy),
}
assert not (groups["actor"] & groups["critic"])
assert not (groups["actor"] & groups["discriminator"])
assert not (groups["critic"] & groups["discriminator"])
assert not (groups["cenet"] & groups["discriminator"])
assert not (groups["anchor"] & groups["actor"])
```

- [ ] **Step 2：逐项 backward，保存每个参数梯度范数**

每次测试前将所有 `.grad=None`。ReferenceParity 断言目标组梯度 `>0`，并在 optimizer.step 后检查非目标参数快照不变；CENet 在 PPO backward 后允许存在瞬时梯度，但 policy step 后必须逐元素不变。A1GatedAblation 若启用 `detach_cenet_for_actor=True`，再额外要求 CENet 梯度严格为 0。

- [ ] **Step 3：逐 optimizer step 比较参数快照**

policy step 只能改变 actor/critic/std；discriminator step 只能改变 discriminator；VAE step 只能改变 CENet；A1GatedAblation anchor 的参数必须逐元素不变。旧 legacy 的共享 optimizer 必须单独标记，不能混入 ReferenceParity。

- [ ] **Step 4：验证 AMP weight=0 的退化等价性**

在相同 batch 和 RNG 状态下，ReferenceParity 的 AMP reward 设为 0 时，基础 DreamWaQ 与 AMP runner 的 actor/critic/VAE 参数更新结果使用 `rtol=1e-6, atol=1e-7` 比较。不同则说明 AMP 路径即使关闭也改变了基础算法。

- [ ] **Step 5：运行并提交**

```powershell
& $env:ISAACLAB_PYTHON -m unittest tests.test_amp_gradient_ownership -v
git commit -am "test: enforce AMP DreamWaQ gradient ownership"
```

### Task 7：按参考字段修复并证明 checkpoint 连续性

- [ ] **Step 1：AMP runner 继承 `DreamWaQOnPolicyRunner`**

优先复用迁移版 `go2_amp_dreamwaq_env.py`、`ppo_dreamwaq_amp.py`、`rollout_storage.py` 和 checkpoint 结构，再接入当前 DreamWaQ 的 CENet optimizer 与 terrain curriculum。AMP runner 仅在参考字段之外追加 A1/PACE manifest hash；不能丢失 reference init、replay 或 normalizer。

- [ ] **Step 2：验证从 `model17095` 首次迁移**

非 AMP checkpoint 必须恢复：policy、policy/critic optimizer、CENet optimizer、iteration=17095、4096 个精确 terrain levels/types；AMP 状态初始化后，只有 A1GatedAblation 才创建并验证 anchor，且 anchor 必须逐参数等于当前 policy。

- [ ] **Step 3：完整 AMP round-trip**

保存后加载，逐项比较 RL optimizer、VAE/CENet optimizer、discriminator（若使用独立 AMP optimizer 则另列）、normalizer、预加载专家采样状态、replay 内容与游标、anchor、课程直方图、RNG 和 iteration。

- [ ] **Step 4：确定性连续训练测试**

路径 A 连续执行两次 synthetic update；路径 B 执行一次、保存、加载、恢复 RNG 后再执行一次。最终全部参数及 optimizer moments 应在 `rtol=1e-6, atol=1e-7` 内一致。

- [ ] **Step 5：损坏 checkpoint 故障注入**

删除 CENet optimizer、修改 manifest hash、制造 replay state_dim 不一致和 terrain grid 不一致。四种情况都必须在 rollout 前失败并给出具体字段，不能静默重新初始化。

- [ ] **Step 6：运行并提交**

```powershell
& $env:ISAACLAB_PYTHON -m unittest tests.test_amp_checkpoint_continuation -v
git commit -am "fix: make AMP DreamWaQ continuation complete"
```

### Task 8：建立参考等价环境与独立 A/B 环境

- [ ] **Step 1：先建立 ReferenceParity 配置**

优先复用参考迁移版配置，不从当前 A1GatedAblation 配置反向拼接。ReferenceParity 必须明确设置：10×20 地形、参考地形比例、20 s episode、命令范围 `x[-1,1] / y[-0.6,0.6] / yaw[-1,1]`、`reference_init_probability=0.85`、42 维 AMP state 和参考 PaperRewards。A1/PACE 适配只允许改变机器人资产、关节顺序、执行器实现和 Isaac Lab API 所必需的字段。

- [ ] **Step 2：为 ReferenceParity 写配置差异白名单**

参考仓库与 A1 的差异必须落入以下白名单：

```python
{
    "asset.urdf_or_usd_path",
    "asset.joint_name_mapping",
    "actuator.pace_runtime_adapter",
    "isaaclab.scene_api",
    "isaaclab.sensor_api",
}
```

速度奖励、AMP reward 公式、AMP state 字段、命令范围、terrain proportions、episode、reference init、随机化或 PD 参数出现其他差异时测试失败，除非差异账本中有对应的参考源码行和独立测试。

- [ ] **Step 3：建立 A1Continuation Control/AMP 对照**

如果目标是从 `model17095` 继续训练，另建 A1Continuation 任务。Control 与 AMP 共享当前 A1 的全部 reward、命令、地形和课程；两者唯一差异是 AMP reward/判别器。A1Continuation 的结果不能写入 ReferenceParity 报告。

- [ ] **Step 4：课程恢复测试**

两个 A1Continuation 任务从 `model17095` 加载后必须得到相同 terrain level/type 张量和平均等级 `5.916259765625`；ReferenceParity 从头启动时必须验证 `max_init_terrain_level=5` 和 85% reference initialization。

- [ ] **Step 5：固定 seed 的首个 rollout 等价性**

AMP weight=0 时 A1Continuation Control/AMP 的初始 observation、action、task reward、done 和课程更新逐步一致。ReferenceParity 则逐项对照参考迁移测试的 42 维 shape、terminal state 和 reward 常量。

- [ ] **Step 6：运行并提交**

```powershell
cmd /c run_windows_pace_dreamwaq_tests.cmd
git commit -am "test: isolate AMP as the only training variable"
```

### Task 9：16 环境端到端故障注入

- [ ] **Step 1：正常运行 2 iterations**

确认 actor、critic、CENet、discriminator 四组参数均发生预期变化，anchor 不变，全部 loss/reward/observation/gradient 有限。

- [ ] **Step 2：分别注入 NaN**

在 expert state、online AMP state、AMP reward、CENet output 和 discriminator gradient 中各注入一次 NaN。每种故障必须在同一 iteration 内中止并指出组件，不能等到 PPO advantage 变 NaN。

- [ ] **Step 3：注入全关 gate 和空 replay**

系统应退化为基础 DreamWaQ，AMP optimizer 不 step，PPO/CENet 正常更新。

- [ ] **Step 4：注入全开 gate**

尺度保护必须检测 AMP/task ratio 超限并停止，而不是继续污染 rollout。

- [ ] **Step 5：运行命令**

```powershell
& $env:ISAACLAB_PYTHON gogo-learn\training\smoke_dreamwaq_amp_system.py --num-envs 16 --iterations 2 --inject none
& $env:ISAACLAB_PYTHON gogo-learn\training\smoke_dreamwaq_amp_system.py --num-envs 16 --iterations 1 --inject expert-nan
```

预期：正常运行退出 0；故障注入由测试 harness 识别预期异常后退出 0。

- [ ] **Step 6：提交**

```powershell
git add gogo-learn/training/smoke_dreamwaq_amp_system.py
git commit -m "test: add AMP system fault-injection smoke"
```

### Task 10：证明部署不依赖 AMP 传感器和文件

- [ ] **Step 1：导出只包含 DreamWaQ encoder 与 actor 的策略**

导出签名必须与基础模型一致，不允许出现 `amp_state`、style id、gate、discriminator 或专家文件输入。

- [ ] **Step 2：删除运行环境中的 AMP 数据路径后加载导出策略**

在临时目录运行 1000 次随机有限 observation，TorchScript 与 Python actor 输出满足 `rtol=1e-5, atol=1e-6`。

- [ ] **Step 3：Play 环境传感器集合比较**

基础 DreamWaQ Play 与 AMP 导出 Play 的真实部署 observation term 名称、维度和顺序必须完全相同。

- [ ] **Step 4：运行并提交**

```powershell
cmd /c run_windows_pace_dreamwaq_tests.cmd
git commit -am "test: prove AMP-free deployment contract"
```

## 5. 分阶段运行门禁

### Gate A：纯代码体系门禁

以下全部满足后才允许启动 4096 环境：

- 既有测试和新增测试全部通过，测试入口明确报告总数和零失败。
- 状态 golden parity、terminal transition、reward 手算、梯度矩阵、optimizer 集合、checkpoint deterministic continuation 全部通过。
- 5 种 NaN 注入均在来源组件被捕获。
- AMP weight=0 与基础 DreamWaQ 更新等价。

### Gate B：4096 环境 5-iteration 集成门禁

- 每个网络的参数 delta 与梯度所有权一致。
- A1GatedAblation 的 AMP gate fraction 与平地 cohort 比例一致，不能长期为 0 或 1；ReferenceParity 不得意外出现 gate 字段。
- policy/critic、discriminator、VAE/CENet 三个 optimizer 的 step count 正确，参数集合无交叉，不能出现 anchor 混入。
- checkpoint 保存后立即恢复，下一 iteration 有限。
- 不评价步态好坏，只证明真实 Isaac Lab 数据链路运行正确。

### Gate C：A1Continuation 同起点 100-iteration A/B

Control 和 AMP 使用同一 `model17095`、seed、课程、环境与 reward；唯一变量为 AMP weight。此阶段不用于证明 ReferenceParity，只检查 A1Continuation 的稳定性与早期伤害：

- 判别器 policy/expert accuracy 不得连续 10 轮同时超过 95%。
- AMP/task reward 绝对值比例保持在 1%～5%。
- CENet MSE 不得恶化超过 20%。
- 速度误差不得恶化超过 5%，base-contact 不得恶化超过 2 个百分点。

Gate C 未通过不代表代码必然错误，但禁止长训，必须回到数据、尺度或判别器层定位。

### Gate D：策略质量门禁

最后才使用固定能力基准比较终止率、生存时长、速度、前进距离、横漂、roll/pitch、载荷、站宽与越中线。该结果评价 AMP 是否有用，不用于替代 Gate A/B 对代码正确性的证明。

## 6. 最终证据包

每次候选实现必须输出：

- `amp_system_contract.json`：维度、顺序、坐标系、单位、manifest/source hash。
- `amp_gradient_matrix.json`：四类 backward 对四组参数的梯度范数。
- `amp_optimizer_ownership.json`：记录三个参考 optimizer 域和参数集合；CENet 与 anchor 不得混入 policy/discriminator 域。
- `amp_checkpoint_roundtrip.json`：所有状态字段、hash、课程直方图与确定性 continuation 结果。
- `amp_fault_injection.json`：每种 NaN/错维度/错 hash 的预期失败点。
- `amp_runtime_smoke.json`：真实 Isaac Lab 两轮参数 delta、loss 和 reward 有限性。
- `amp_ab_report.json`：同起点 Control/AMP 配置指纹及 100 轮差异。

缺失任一证据文件都不得声明“AMP+DreamWaQ 训练体系正确”。

## 7. 自审结果

- **需求覆盖：** 已将数据、在线观测、transition、判别器、reward、梯度、optimizer、联合 update、checkpoint、课程、环境单变量、故障注入和部署逐层拆开。
- **参考实现：** 以迁移版参考项目的 42 维 transition、gradient penalty、replay、三 optimizer 和联合 iteration 为默认；legacy 共享 optimizer 只做交叉对照。
- **已知差异：** 当前 27 维 speed-agnostic 状态只属于旧原型；主路线必须先通过 42 维专家速度与在线观测门禁。
- **执行边界：** 本计划不授权长训；Gate A、B、C 依次通过后才能申请 Gate D 长训。
