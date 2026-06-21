# A1_Base 用户平台适配层一致性验证

本目录用于判断用户实现的平台适配层是否已经对齐 A1_Base 标准。

核心目标：

```text
同一份用户控制器
  -> 在仿真平台适配层得到标准一致的状态和命令
  -> 在真机平台适配层得到标准一致的状态和命令
```

只要用户平台适配层通过一致性验证，走 A1_Base 标准接口的控制器核心就可以用同一套 `SensorSnapshot` 和 `A1LowCmd` 面向仿真与真机。

用户可以直接依赖 ROS、Gazebo、MuJoCo、Isaac、Unitree SDK 或自研通信实现平台适配层。A1_Base 不替用户写这些适配代码，只提供统一接口、标准数据和检查方法。

## 文件

```text
golden_vectors.json              标准数值向量
backend_conformance_checklist.md 平台适配层审核清单
backend_mapping_template.json    平台适配层映射记录模板
```

## 最小验证流程

先运行标准数值自检：

```bash
python3 conformance/check_golden_vectors.py --golden conformance/golden_vectors.json
```

通过输出：

```text
A1_Base golden vectors passed
```

每个用户平台适配层至少完成下面检查。

1. 关节顺序

   平台原始顺序必须映射到：

   ```text
   FR_hip, FR_thigh, FR_calf,
   FL_hip, FL_thigh, FL_calf,
   RR_hip, RR_thigh, RR_calf,
   RL_hip, RL_thigh, RL_calf
   ```

2. 单位

   状态和命令都必须使用：

   ```text
   m, rad, rad/s, s, N, N*m
   ```

3. 零位

   平台适配层标准化后的 `q = [0, 0, 0]` 单腿 FK 必须落在 `golden_vectors.json` 的 `zero_pose.foot_body`。

4. 正常站立

   `normal_stand.foot_body` 经过 IK 后必须得到 `normal_stand.q_by_leg`，再 FK 回来必须等于原足端目标。

5. 非零 FK oracle

   `fk_oracles` 中的每组 `q` 和 `foot_body` 必须逐项匹配。这个测试用于发现符号、零偏和左右腿侧向符号错误。

6. 关节范围

   平台适配层下发命令前必须检查 `joint_limits_rad`。不要把数学全零位直接当作真机站立命令。

7. 奇异性保守检查

   建议使用 `singularity_oracles.min_abs_det_recommended` 作为初始阈值。正常站立和 15 cm 低姿态应通过，近伸直膝关节姿态应被拒绝。

8. disabled command

   标准命令中 `A1MotorCmd.enabled == false` 的关节必须映射到平台安全默认命令，例如零力矩、阻尼或停止占位值，不能发送未初始化位置命令。

9. 双向 round-trip

   用户平台适配层必须证明：

   ```text
   standard state -> raw fixture -> standard state
   standard command -> raw command -> standard command
   ```

   在声明容差内保持一致。

## 接入边界

面向 A1_Base 可迁移控制器核心时，用户平台适配层只应暴露 A1_Base 标准状态和标准命令。下面内容必须在用户平台适配层内部处理：

- 仿真或 SDK 原始关节顺序；
- 原始单位；
- 原始零位；
- 方向符号；
- 网络、ROS topic、共享内存或串口细节；
- 平台专属的进程管理；
- 状态新鲜度和通信错误。

## 通过标准

一个用户平台适配层可以称为 A1_Base v0.1 兼容，必须满足：

- 所有 golden vectors 数值检查通过；
- 状态标准化检查通过；
- 命令反标准化检查通过；
- 双向 round-trip 检查通过；
- disabled command 安全检查通过；
- 在文档中明确说明底层原始关节顺序、零位偏置和符号映射，可从 `backend_mapping_template.json` 复制填写。
