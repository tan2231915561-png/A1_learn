# DreamWaQ + AMP 联合训练体系白盒验收实施计划

> **供智能体执行：** 必须使用 `subagent-driven-development`（推荐）或 `executing-plans`，逐任务实施并在每个检查点复审。所有步骤使用复选框跟踪。

**目标：** 在不依赖最终运动效果的前提下，逐层证明 A1 的 DreamWaQ、PPO 与 AMP 数据、奖励、梯度、优化器、reset 和 checkpoint 链路实现正确，并建立失败即停止的训练的自动门禁。

**架构：** 保留现有 DreamWaQ actor/CENet/PPO、AMP 专家数据、风格判别器和混合地形环境。新增统一 AMP 状态合同与训练审计模块；AMP runner 复用 `DreamWaQOnPolicyRunner` 的 CENet/课程恢复能力，再叠加 AMP 状态。验证顺序严格从纯张量单元测试到 16 环境 runtime，再到同起点 A/B；下层未通过时不得启动上层训练。

**技术栈：** Python 3.11、PyTorch、Isaac Lab 5.1、RSL-RL 3.0.1、`unittest`、TensorBoard、NPZ/JSON manifest。

---

## 1. 验收边界

本计划证明的是“代码体系按定义 graded update”，不是“最终策略一定好看”。两类验收必须分开：

1. **体系正确性验收：** 张量含义、时序、reward、梯度、optimizer、reset、checkpoint 和部署依赖均符合合同。
2. **策略质量验收：** 速度、终止率、姿态、足端、载荷和地形能力是否改善。

只有第一类全部通过，第二类结果才具有解释价值。

当前结果对应基线提交：`60a8e8e chore: checkpoint existing AMP prototype`。

## 2. 目标数据流与参数所有权

```text
policy/history obs -> DreamWaQ CENet -> velocity + latent -> actor -> action
critic obs -----------------------------------------------> critic -> value

expert AMP state(t,t+1) ------+
                               +-> discriminator -> detached AMP reward
policy AMP state(t,t+1) ------+                         |
                                                        + task reward -> GAE/PPO

PPO loss          -> actor + critic optimizer
CENet loss        -> CENet optimizer
discriminator loss-> discriminator optimizer
anchor KL         -> current actor only；anchor 永远冻结
```

必须通过以下梯度矩阵：

| backward 来源 | Actor/Critic | CENet | Discriminator | Anchor |
|---|---:|---:|---:|---:|
| PPO loss | 有 | 无 | 无 | 无 |
| CENet loss | 无 | 有 | 无 | 无 |
| Discriminator loss | 无 | 无 | 有 | 无 |
| Anchor KL | 有 | 无 | 无 | 无 |

## 3. 文件边界

**新增：**

- `gogo-learn/gogo_learn/dreamwaq/amp_contract.py`：唯一的 AMP 状态打包、transition、terminal replacement 和 reward blend 纯张量合同。
- `gogo-learn/gogo_learn/dreamwaq/amp_audit.py`：参数梯度、optimizer 参数集合和 checkpoint 完整性审计。
- `gogo-learn/tests/test_amp_system_contract.py`：状态、时序、reward 和配置差异测试。
- `gogo-learn/tests/test_amp_gradient_ownership.py`：四类 backward 梯度矩阵。
- `gogo-learn/tests/test_amp_checkpoint_continuation.py`：非 AMP 迁移与确定性断点续训。
- `gogo-learn/training/smoke_dreamwaq_amp_system.py`：16 环境故障注入 runtime。

**修改：**

- `gogo-learn/gogo_learn/dreamwaq/amp_style.py`：专家数据统一调用 `amp_contract.py`，不再自行拼接字段。
- `gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`：修复 runner 继承、reward 注入、optimizer 与 checkpoint。
- `gogo-learn/gogo_learn/dreamwaq/runner.py`：抽出可复用的 DreamWaQ/CENet/课程状态保存和恢复方法。
- `gogo-learn/isaaclab_ext/a1_locomotion/mdp.py`：在线 AMP state 与 terminal state 使用统一打包函数。
- `gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_amp_env_cfg.py`：建立同环境 Control/AMP 两个任务。
- `gogo-learn/isaaclab_ext/a1_locomotion/agents/rsl_rl_ppo_cfg.py`：增加 Control runner、低权重 AMP runner 和审计开关。
- `gogo-learn/training/isaaclab_train.py`：在首轮前执行参数所有权与恢复合同检查。
- `gogo-learn/training/evaluate_dreamwaq_locomotion.py`：增加 AMP gate、style、判别器与部署独立性诊断。

## 4. 分层实施与白盒证明

### Task 1：冻结 AMP 状态合同

AMP v1 暂时保持 27 维：`joint_pos(12) + foot_pos_body(12) + base_ang_vel(3)`。参考项目的 42 维升级必须等 expert 实际速度通过数据门禁后另行进行。

- [ ] **Step 1：先写失败测试**

在 `tests/test_amp_system_contract.py` 写入：

```python
import torch
from gogo_learn.dreamwaq.amp_contract import pack_amp_state


def test_pack_amp_state_has_one_canonical_order():
    joint = torch.arange(12, dtype=torch.float32).reshape(1, 12)
    feet = torch.arange(12, 24, dtype=torch.float32).reshape(1, 4, 3)
    omega = torch.tensor([[24.0, 25.0, 26.0]])
    state = pack_amp_state(joint, feet, omega)
    assert state.shape == (1, 27)
    assert torch.equal(state, torch.arange(27, dtype=torch.float32).reshape(1, 27))
```

- [ ] **Step 2：运行并确认因模块不存在而失败**

```powershell
& D:\NVIDIA\env_isaaclab\Scripts\python.exe -m unittest tests.test_amp_system_contract -v
```

预期：`ModuleNotFoundError: gogo_learn.dreamwaq.amp_contract`。

- [ ] **Step 3：实现唯一打包函数**

```python
AMP_STATE_DIM = 27


def pack_amp_state(joint_pos, foot_pos_body, base_ang_vel):
    if joint_pos.shape[-1] != 12 or foot_pos_body.shape[-2:] != (4, 3):
        raise ValueError("AMP joint/foot shape mismatch")
    if base_ang_vel.shape[-1] != 3:
        raise ValueError("AMP angular velocity shape mismatch")
    state = torch.cat((joint_pos, foot_pos_body.flatten(-2), base_ang_vel), dim=-1)
    if state.shape[-1] != AMP_STATE_DIM or not torch.isfinite(state).all():
        raise ValueError("AMP state must be finite 27D")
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

- [ ] **Step 5：验证 42 维升级门禁但不启用**

每个运动的实际线/角速度必须落入其 style 区间。当前 `forward_fast` 命令 `0.9 m/s` 而数据约 `0.17 m/s`，因此测试应明确标记 `reference_42d_ready=False`，禁止将 base linear velocity 加入判别状态。

- [ ] **Step 6：运行并提交**

```powershell
& D:\NVIDIA\env_isaaclab\Scripts\python.exe -m unittest tests.test_amp_motion_dataset tests.test_amp_motion_replay_metrics tests.test_amp_system_contract -v
git commit -am "test: prove AMP expert and online state parity"
```

### Task 3：证明 reset 与 terminal transition 正确

参考实现使用 reset 前 terminal AMP state 替换 done 环境的 `next_state`。不能用 reset 后站立状态伪造摔倒前下一帧，也不能靠简单丢弃掩盖时序错误。

- [ ] **Step 1：写纯张量 terminal replacement 测试**

```python
from gogo_learn.dreamwaq.amp_contract import replace_terminal_next_state

next_state = torch.full((3, 27), 10.0)
terminal_state = torch.full((3, 27), 20.0)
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

- [ ] **Step 5：运行并提交**

```powershell
cmd /c run_windows_pace_dreamwaq_tests.cmd
git commit -am "fix: preserve terminal AMP transitions across resets"
```

### Task 4：单独证明判别器数学正确

- [ ] **Step 1：固定小数据集训练 200 次**

输入为可人工区分的 expert/policy 高斯分布。预期 expert 概率上升、policy 概率下降、loss 有限；交换标签后方向必须反转。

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

每个 policy style id 只能与相同 expert style 比较。缺失 style 必须抛出异常，不能退化为随机全库采样。

- [ ] **Step 6：运行并提交**

```powershell
& D:\NVIDIA\env_isaaclab\Scripts\python.exe -m unittest tests.test_dreamwaq_amp -v
git commit -am "test: verify AMP discriminator objectives"
```

### Task 5：证明 reward 只注入一次且尺度正确

- [ ] **Step 1：把 reward blend 抽成纯函数**

```python
def blend_amp_reward(task, style, gate, weight):
    if task.shape != style.shape or task.shape != gate.shape:
        raise ValueError("AMP reward shape mismatch")
    return task + float(weight) * gate * style.detach()
```

- [ ] **Step 2：验证四个不变量**

```python
task = torch.ones(4, requires_grad=True)
style = torch.full((4,), 2.0, requires_grad=True)
gate = torch.tensor([1.0, 0.0, 1.0, 0.0])
assert torch.equal(blend_amp_reward(task, style, gate, 0.0), task)
assert torch.equal(blend_amp_reward(task, style, torch.zeros_like(gate), 0.02), task)
result = blend_amp_reward(task, style, gate, 0.02)
torch.testing.assert_close(result - task, 0.02 * gate * style.detach())
result.sum().backward()
assert task.grad is not None
assert style.grad is None
```

- [ ] **Step 3：验证没有重复乘 `dt`**

对同一 transition 手算期望 AMP contribution，并与 storage 中实际 reward 精确比较。当前 task reward 已由 Isaac Lab 按 step 处理，AMP 只能采用一种明确尺度。

- [ ] **Step 4：记录尺度比**

每轮输出：`amp_raw_mean`、`amp_weighted_mean`、`task_reward_mean`、`abs(amp)/abs(task)` 和 gate fraction。比例非有限或超过配置上限立即停止。

- [ ] **Step 5：运行并提交**

```powershell
cmd /c run_windows_pace_dreamwaq_tests.cmd
git commit -am "test: make AMP reward injection auditable"
```

### Task 6：证明三个 optimizer 与四类梯度互不串线

- [ ] **Step 1：建立参数集合审计**

```python
groups = {
    "ppo": parameter_ids(ppo_optimizer),
    "cenet": parameter_ids(cenet_optimizer),
    "amp": parameter_ids(amp_optimizer),
    "anchor": parameter_ids(anchor_policy),
}
assert not (groups["ppo"] & groups["cenet"])
assert not (groups["ppo"] & groups["amp"])
assert not (groups["cenet"] & groups["amp"])
assert not (groups["anchor"] & groups["ppo"])
```

- [ ] **Step 2：逐项 backward，保存每个参数梯度范数**

每次测试前将所有 `.grad=None`。按本计划第 2 节矩阵断言目标组梯度 `>0`，非目标组严格为 `None` 或 0。

- [ ] **Step 3：逐 optimizer step 比较参数快照**

PPO step 只能改变 actor/critic；CENet step 只能改变 CENet；AMP step 只能改变 discriminator；anchor 的参数必须逐元素不变。

- [ ] **Step 4：验证 AMP weight=0 的退化等价性**

在相同 batch 和 RNG 状态下，基础 DreamWaQ 与 AMP runner 的 PPO/CENet 参数更新结果使用 `rtol=1e-6, atol=1e-7` 比较。不同则说明 AMP 路径即使关闭也改变了基础算法。

- [ ] **Step 5：运行并提交**

```powershell
& D:\NVIDIA\env_isaaclab\Scripts\python.exe -m unittest tests.test_amp_gradient_ownership -v
git commit -am "test: enforce AMP DreamWaQ gradient ownership"
```

### Task 7：修复并证明 checkpoint 连续性

- [ ] **Step 1：AMP runner 继承 `DreamWaQOnPolicyRunner`**

禁止继续直接继承基础 `OnPolicyRunner`。基础 runner 负责 model、PPO optimizer、CENet optimizer 和 terrain curriculum；AMP runner 仅追加 discriminator、AMP optimizer、normalizer、replay、anchor、AMP update count 与 manifest hash。

- [ ] **Step 2：验证从 `model17095` 首次迁移**

非 AMP checkpoint 必须恢复：policy、PPO optimizer、CENet optimizer、iteration=17095、4096 个精确 terrain levels/types；AMP 状态初始化后 anchor 必须逐参数等于当前 policy。

- [ ] **Step 3：完整 AMP round-trip**

保存后加载，逐项比较三个 optimizer state、normalizer、replay 内容与游标、anchor、课程直方图、RNG 和 iteration。

- [ ] **Step 4：确定性连续训练测试**

路径 A 连续执行两次 synthetic update；路径 B 执行一次、保存、加载、恢复 RNG 后再执行一次。最终全部参数及 optimizer moments 应在 `rtol=1e-6, atol=1e-7` 内一致。

- [ ] **Step 5：损坏 checkpoint 故障注入**

删除 CENet optimizer、修改 manifest hash、制造 replay state_dim 不一致和 terrain grid 不一致。四种情况都必须在 rollout 前失败并给出具体字段，不能静默重新初始化。

- [ ] **Step 6：运行并提交**

```powershell
& D:\NVIDIA\env_isaaclab\Scripts\python.exe -m unittest tests.test_amp_checkpoint_continuation -v
git commit -am "fix: make AMP DreamWaQ continuation complete"
```

### Task 8：建立真正的单变量 Control/AMP 环境

- [ ] **Step 1：从当前 InitLevel3 配置派生共同基类**

共同基类包含保留 `model17095` 的全部 reward、命令、随机化、课程和 10×20 地形。若需要 20% 平地 cohort，Control 与 AMP 必须同时拥有相同平地比例。

- [ ] **Step 2：生成结构化配置 diff**

Control 与 AMP 允许的差异白名单仅为：

```python
{
    "runner.class_name",
    "algorithm.class_name",
    "algorithm.amp_max_weight",
    "observations.amp_state",
    "observations.amp_style",
    "observations.amp_gate",
}
```

速度奖励 `1.25`、髋约束、命令范围、terrain proportions、episode、随机化或 PD 参数出现其他差异时测试失败。

- [ ] **Step 3：课程恢复测试**

两个任务从 `model17095` 加载后必须得到相同 terrain level/type 张量和平均等级 `5.916259765625`。

- [ ] **Step 4：固定 seed 的首个 rollout 等价性**

AMP weight=0 时 Control/AMP 的初始 observation、action、task reward、done 和课程更新逐步一致。

- [ ] **Step 5：运行并提交**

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
& D:\NVIDIA\env_isaaclab\Scripts\python.exe gogo-learn\training\smoke_dreamwaq_amp_system.py --num-envs 16 --iterations 2 --inject none
& D:\NVIDIA\env_isaaclab\Scripts\python.exe gogo-learn\training\smoke_dreamwaq_amp_system.py --num-envs 16 --iterations 1 --inject expert-nan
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

- 204 项既有测试和新增测试全部通过。
- 状态 golden parity、terminal transition、reward 手算、梯度矩阵、optimizer 集合、checkpoint deterministic continuation 全部通过。
- 5 种 NaN 注入均在来源组件被捕获。
- AMP weight=0 与基础 DreamWaQ 更新等价。

### Gate B：4096 环境 5-iteration 集成门禁

- 每个网络的参数 delta 与梯度所有权一致。
- AMP gate fraction 与平地 cohort 比例一致，不能长期为 0 或 1。
- 三个 optimizer step count 正确且相互独立。
- checkpoint 保存后立即恢复，下一 iteration 有限。
- 不评价步态好坏，只证明真实 Isaac Lab 数据链路运行正确。

### Gate C：同起点 100-iteration A/B

Control 和 AMP 使用同一 `model17095`、seed、课程、环境与 reward；唯一变量为 AMP weight。此阶段同时检查体系稳定性与早期伤害：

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
- `amp_optimizer_ownership.json`：optimizer 参数集合交集必须为空。
- `amp_checkpoint_roundtrip.json`：所有状态字段、hash、课程直方图与确定性 continuation 结果。
- `amp_fault_injection.json`：每种 NaN/错维度/错 hash 的预期失败点。
- `amp_runtime_smoke.json`：真实 Isaac Lab 两轮参数 delta、loss 和 reward 有限性。
- `amp_ab_report.json`：同起点 Control/AMP 配置指纹及 100 轮差异。

缺失任一证据文件都不得声明“AMP+DreamWaQ 训练体系正确”。

## 7. 自审结果

- **需求覆盖：** 已将数据、在线观测、transition、判别器、reward、梯度、optimizer、联合 update、checkpoint、课程、环境单变量、故障注入和部署逐层拆开。
- **参考实现：** 保留参考项目的 transition 判别、gradient penalty、replay 和联合 iteration；不复制其 PPO/判别器共用 optimizer，当前项目继续使用更容易证明所有权的三个独立 optimizer。
- **已知差异：** 27 维 speed-agnostic 状态是有意选择；42 维参考合同需先修正专家实际速度。
- **执行边界：** 本计划不授权长训；Gate A、B、C 依次通过后才能申请 Gate D 长训。
