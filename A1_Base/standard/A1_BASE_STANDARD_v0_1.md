# A1_Base 先行标准 v0.1

本文档是 A1_Base 的权威约定入口。它不是 Unitree 官方标准，而是基于当前已验证的 A1 仿真和真机一致性经验，形成的一套先行标准。

目标是让不同仿真平台、操作系统和真机通信方式都能遵守同一套接口：

```text
backend 原始状态 -> A1_Base 标准状态 -> 用户算法 -> A1_Base 标准命令 -> backend 原始命令
```

只要 backend 正确完成转换，走 A1_Base 标准接口的可迁移算法核心就不需要知道底层是 Gazebo、MuJoCo、Isaac、Webots、Unitree SDK、ROS 还是自研通信。

用户仍然可以编写直接依赖 ROS、Gazebo、Unitree SDK 或其它平台 API 的平台专用算法。只是这类算法应明确标为平台专用应用，不属于 A1_Base 的平台无关核心契约。

## 1. 非目标

A1_Base 标准不绑定：

- ROS；
- WSL；
- Gazebo；
- Unitree SDK；
- RealSense；
- 某一个 Linux 发行版；
- 某一个机器人进程管理方式。

这些只能作为 adapter 或工具存在，不能污染标准层和 core 层。

## 2. 标准关节顺序

所有状态、命令、日志、测试向量和 backend 归一化结果必须使用下面顺序：

```text
0  FR_hip
1  FR_thigh
2  FR_calf
3  FL_hip
4  FL_thigh
5  FL_calf
6  RR_hip
7  RR_thigh
8  RR_calf
9  RL_hip
10 RL_thigh
11 RL_calf
```

腿顺序固定为：

```text
FR, FL, RR, RL
```

每条腿关节顺序固定为：

```text
hip, thigh, calf
```

任何 backend 如果内部顺序不同，必须在 backend 内部重排，不能把内部顺序暴露给用户算法。

## 3. 标准单位

标准层只允许以下单位：

```text
长度       m
角度       rad
角速度     rad/s
时间       s
力         N
力矩       N*m
```

backend 必须把自己的原始单位转换为标准单位。算法层不得依赖 degree、mm 或 SDK 原始单位。

## 4. 规范来源与冻结数值

本标准的初始数值来自已对齐验证的 A1 URDF、`unitree_guide` 数学模型、Gazebo 仿真和真机低层关节角读数。

发布后，以 A1_Base 本标准文档和 `conformance/golden_vectors.json` 中冻结的数值为规范。后端实现者不需要依赖 URDF、`unitree_guide`、ROS 或 Gazebo 才能合规；这些只能作为来源说明或 adapter 示例。

## 5. 标准机身坐标系

机身坐标系采用 A1_Base 冻结约定，该约定与已验证的 A1 URDF/control 约定一致：

```text
+x 向前
+y 向左
+z 向上
```

足端位置默认表示在 body frame 中。只有函数名或字段名明确写出 `hip`、`world` 或 `camera` 时，才允许使用其它坐标系。

## 6. 标准零位

A1_Base 标准零位是 A1_Base 冻结数学零位，该零位与已验证的 A1 URDF / `unitree_guide` 数学零位一致。

单腿 `q = [0, 0, 0]` 表示：

- hip 角为 0；
- thigh 在模型中竖直向下；
- calf 继续竖直向下；
- 足端在 hip 下方 0.4 m。

这是算法零位，不是物理站立命令。A1 calf 的物理命令范围不包含 0，因此不能把全零关节角直接下发到真机。

backend 如果原始零位不同，必须执行：

```text
raw_q -> 零位偏置修正 -> 方向符号修正 -> 关节顺序重排 -> A1_Base 标准 q
```

命令下发时必须执行反向转换：

```text
A1_Base 标准 q_des -> 关节顺序映射 -> 方向符号映射 -> 零位偏置映射 -> backend 命令
```

走 A1_Base 标准接口的可迁移算法核心只应看到 A1_Base 标准 q。

## 7. 标准状态

标准状态最小结构：

```cpp
struct A1StateCapability {
  bool has_motor_position;
  bool has_motor_velocity;
  bool has_motor_torque;
  bool has_imu_quaternion;
  bool has_imu_gyro;
  bool has_imu_acc;
  bool has_imu_rpy;
  bool has_foot_force;
};

struct A1State {
  double q[12];
  double dq[12];
  double tau_est[12];

  double imu_quat[4];    // w, x, y, z
  double imu_gyro[3];
  double imu_acc[3];
  double imu_rpy[3];

  double foot_force[4];  // FR, FL, RR, RL

  uint64_t tick;
  double timestamp_sec;
  A1StateCapability capability;
};
```

能力缺失必须通过 capability 表达，不能用数值 0 表示“没有数据”。

A1_Base C++ 参考实现当前使用 `a1_base::A1LowState` 表达同一语义：`motor[i].q/dq/tau_est` 对应标准状态中的 `q[i]/dq[i]/tau_est[i]`，关节顺序仍然必须完全遵守本标准。

## 8. 标准命令

标准命令最小结构：

```cpp
struct A1Command {
  double q_des[12];
  double dq_des[12];
  double kp[12];
  double kd[12];
  double tau_ff[12];
  bool enable[12];
};
```

未启用关节不得发送危险命令。backend 必须把 disabled joint 映射为该平台的安全默认命令，例如零力矩、阻尼或停止占位值。

A1_Base C++ 参考实现当前使用 `a1_base::A1LowCmd` 表达同一语义：`motor[i].q_des/dq_des/kp/kd/tau_ff/enabled` 对应标准命令中的同名数组元素。

## 9. Backend 责任

backend 必须实现以下逻辑：

```text
read_raw_state()
normalize_to_a1_state()
run_user_algorithm()
denormalize_to_backend_command()
write_raw_command()
```

backend 必须负责：

- 关节顺序重排；
- 符号修正；
- 零位偏置修正；
- 单位转换；
- 状态新鲜度判断；
- capability 标志；
- 安全默认命令；
- backend 专属通信和错误处理。

如果目标是仿真到实机的可迁移性，算法核心不应直接处理 backend 原始状态。平台专用应用可以直接使用原始状态，但需要自行承担顺序、符号、零位和单位一致性风险。

## 10. 参考几何参数

当前标准采用 A1_Base 冻结几何参数，该参数与已验证的 A1 URDF 和 `unitree_guide` 模型对齐：

```text
leg_offset_x      = 0.1805
leg_offset_y      = 0.0470
abad_link_length  = 0.0838
hip_link_length   = 0.2000
knee_link_length  = 0.2000
```

hip 在 body frame 中的位置：

```text
FR [ 0.1805, -0.0470, 0.0]
FL [ 0.1805,  0.0470, 0.0]
RR [-0.1805, -0.0470, 0.0]
RL [-0.1805,  0.0470, 0.0]
```

## 11. 标准测试向量

数学零位 FK：

```text
FR [ 0.1805, -0.1308, -0.4000]
FL [ 0.1805,  0.1308, -0.4000]
RR [-0.1805, -0.1308, -0.4000]
RL [-0.1805,  0.1308, -0.4000]
```

标准站立足端目标：

```text
FR [ 0.1805, -0.1308, -0.3180]
FL [ 0.1805,  0.1308, -0.3180]
RR [-0.1805, -0.1308, -0.3180]
RL [-0.1805,  0.1308, -0.3180]
```

标准站立 IK：

```text
FR [0.000000, 0.651788953653, -1.303577907307]
FL [0.000000, 0.651788953653, -1.303577907307]
RR [0.000000, 0.651788953653, -1.303577907307]
RL [0.000000, 0.651788953653, -1.303577907307]
```

完整 golden vectors 见：

```text
conformance/golden_vectors.json
```

## 12. 合规测试要求

每个 backend 至少通过：

1. joint order test；
2. sign test；
3. zero pose test；
4. normal stand test；
5. state normalization test；
6. command normalization test；
7. disabled command safety test。

合规测试说明见：

```text
conformance/README.md
standard/conformance_tests.md
```

## 13. 版本策略

`v0.1` 是先行标准。允许继续修正，但任何破坏性变更都必须：

- 明确说明影响；
- 更新 golden vectors；
- 更新 conformance 测试；
- 在 `CHANGELOG.md` 记录。
