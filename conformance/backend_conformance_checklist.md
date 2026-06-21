# 用户平台适配层审核清单

本文档用于审查用户实现的平台适配层是否可以接入 A1_Base。

## 基本信息

适配层名称：

```text
待填写
```

建议复制 `backend_mapping_template.json`，形成该平台适配层的映射记录文件。

平台类型：

```text
仿真 / 真机 / 离线日志 / 其它
```

底层依赖：

```text
待填写，例如 Unitree SDK、ROS、MuJoCo、Isaac、Webots、自研 UDP
```

## 关节映射

必须记录底层原始顺序到标准顺序的映射。

标准顺序：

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

检查项：

- [ ] raw -> standard 顺序映射已写入代码；
- [ ] standard -> raw 命令映射已写入代码；
- [ ] 单关节脉冲测试能证明每个关节没有串位；
- [ ] 左右腿没有互换；
- [ ] 前后腿没有互换。

## 零位与符号

检查项：

- [ ] 已记录每个关节 raw 零位到标准零位的偏置；
- [ ] 已记录每个关节方向符号；
- [ ] raw state 标准化后符合 A1_Base 数学零位定义；
- [ ] 标准命令反标准化后回到 backend 期望命令；
- [ ] 不把 `q = 0` 全关节数学零位当作真机安全站立姿态。

## 单位

检查项：

- [ ] 长度为 m；
- [ ] 角度为 rad；
- [ ] 角速度为 rad/s；
- [ ] 时间为 s；
- [ ] 力为 N；
- [ ] 力矩为 N*m；
- [ ] 文档中说明底层原始单位和转换系数。

## 状态接口

检查项：

- [ ] `q[12]` 使用标准关节顺序；
- [ ] `dq[12]` 使用标准关节顺序；
- [ ] `tau_est[12]` 使用标准关节顺序；
- [ ] IMU 四元数顺序为 `w, x, y, z`；
- [ ] 足底力顺序为 `FR, FL, RR, RL`；
- [ ] 缺失数据通过 capability 或 valid 标志表达；
- [ ] 状态时间戳可用于新鲜度判断；
- [ ] 已定义最大 stale 时间；
- [ ] timestamp 或 tick 的单调性规则已记录；
- [ ] 状态过期时不会继续执行位置控制。

## 命令接口

检查项：

- [ ] `q_des[12]` 使用标准关节顺序；
- [ ] `dq_des[12]` 使用标准关节顺序；
- [ ] `kp[12]`、`kd[12]`、`tau_ff[12]` 使用标准关节顺序；
- [ ] `A1MotorCmd.enabled == false` 有明确安全默认命令；
- [ ] 下发前检查关节范围；
- [ ] 下发前检查数值有限性；
- [ ] 下发前检查轨迹步长或速度限制；
- [ ] 真机执行路径有外部急停和控制权确认。
- [ ] disabled command 的 raw 映射已写明。

## 数值一致性

检查项：

- [ ] `golden_vectors.json` 可被 backend 测试读取；
- [ ] 数学零位 FK 通过；
- [ ] 正常站立 IK/FK round-trip 通过；
- [ ] 非零 FK oracle 通过；
- [ ] 关节范围 oracle 通过；
- [ ] 奇异性 oracle 通过；
- [ ] standard -> raw -> standard round-trip 通过；
- [ ] raw -> standard -> raw round-trip 通过；
- [ ] 仿真和真机对同一标准命令的趋势一致。

## 发布要求

平台适配层作为示例合入 A1_Base 发布包前，至少提供：

- [ ] 平台适配层说明文档；
- [ ] raw/standard 映射表；
- [ ] 可重复运行的一致性测试入口；
- [ ] 一份测试日志或测试结果摘要；
- [ ] 如果涉及真机，必须提供只读检查流程和 dry-run 流程。
