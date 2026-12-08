# 平地质心与姿态稳定奖励设计

## 目标

从 `model_20097` 开始做一轮平地 AMP 短训，使机器狗在保留横向速度命令能力的前提下，减少未命令的质心横移、机身滚转和俯仰摆动。现有 `flat_go2_calibrated` 作为基线保留，不直接改写，便于比较。

## 当前问题

- `flat_orientation_l2` 权重为 `-0.2`，对滚转和俯仰约束偏弱。
- `ang_vel_xy_l2` 权重为 `-0.05`，对姿态变化速度的抑制偏弱。
- `lateral_vel_penalty` 权重为 `0`，因此没有额外惩罚机体横向速度相对命令的残差。
- 当前平地 run 的横向残差项持续为 `0`，不能用它区分命令内的正常侧移和未命令漂移。

## 方案

新增一个稳定性平地奖励 profile，继承 `flat_go2_calibrated` 的其他项，只覆盖三项：

```text
flat_orientation_l2: -0.8
ang_vel_xy_l2:       -0.10
lateral_vel_penalty: -0.25
```

横向惩罚使用现有 `_lateral_vel_y_residual_l2`，计算机体横向速度与 `base_velocity` 横向命令的残差平方，因此保留合法横向命令；不把 `lin_vel_y` 命令范围强制设为零。高度项继续使用当前 `-5` 配置，AMP/task 比例继续为 `0.1/0.9`。

## 训练与验证

1. 当前正在运行的原配置作为基线，不在运行中修改。
2. 从迁移后的 `model_20097.pt` 重新启动平地 1000 it，重置优化器，保持 AMP 专家状态初始化关闭。
3. 每次启动同时生成 TensorBoard 地址和最新 checkpoint 推理脚本。
4. 对比以下标量：
   - `Episode_Reward/flat_orientation_l2`
   - `Episode_Reward/ang_vel_xy_l2`
   - `Episode_Reward/lateral_vel_penalty`
   - `Metrics/AMP/lateral_velocity_error_rms`
   - `Metrics/base_velocity/error_vel_xy`
5. 通过条件：横向残差 RMS 明显下降，姿态项不再为零且训练无 NaN；线速度追踪相对基线下降不超过 5%，同时不引入频繁 base contact 或 episode 提前终止。

## 风险控制

如果稳定性项使速度追踪明显下降，下一轮只把横向残差从 `-0.25` 降至 `-0.10`；如果姿态仍有明显摆动，再把 `flat_orientation_l2` 提至 `-1.2`，不同时提高多个惩罚项。
