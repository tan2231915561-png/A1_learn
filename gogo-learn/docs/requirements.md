# 四足机器狗强化学习训练与 ESP32-S3 部署需求文档

版本: v0.1  
日期: 2026-06-03  
目标平台: IsaacLab / RSL-RL / Unitree A1 / ESP32-S3 / ESP-IDF

## 1. 项目目标

本项目目标是基于 IsaacLab 和 RSL-RL 训练 Unitree A1 12 自由度四足机器狗的高速 trot 步态策略，并将最终 student policy 部署到 ESP32-S3 上实时运行。

策略需要满足以下方向:

- 动作灵活、稳定、节律清晰。
- 步态美观，躯干安静，摆腿干净，落脚冲击小。
- 可在 ESP32-S3 上高速推理运行。
- 适配位置控制电机接口。
- 具备从仿真到真机迁移的工程可靠性。

本项目不以一次性训练出 3 m/s 真机策略为第一目标，而采用逐级训练、逐级测试、逐级解锁速度的方式推进。

## 2. 已知输入条件

### 2.1 机器人

- 机器人模型: Unitree A1
- 自由度: 12 DOF
- 腿部结构: 四足，每条腿 3 个关节
- 控制方式: 关节位置控制
- 目标 gait: trot
- 目标速度: 最终约 3 m/s

### 2.2 传感器

部署端可用传感器:

- IMU
- 关节角度回传

部署端暂不假设可用:

- 真实 base linear velocity
- 足端接触传感器
- 接触力
- 足端位置测量
- 电机力矩真实反馈

关节速度应由关节角度差分和滤波估计得到。训练和部署必须使用一致的速度估计方式或尽量接近的噪声模型。

### 2.3 训练环境

- Isaac Sim 路径: `/home/cb/isaac-sim-standalone-5.1.0-linux-x86_64`
- Isaac Sim 版本: `5.1.0-rc.19+release.26219.9c81211b.gl`
- 目标 IsaacLab 版本: `v2.3.2`
- 强化学习库: RSL-RL
- 主训练框架: IsaacLab manager-based RL workflow
- 当前项目执行前置: `/home/cb/IsaacLab` 安装完成后，Isaac Sim Python 必须能导入 IsaacLab、IsaacLab tasks 和 RSL-RL。

### 2.4 嵌入式平台

- MCU: ESP32-S3
- SDK: ESP-IDF
- 推理目标: 100-200 Hz
- 首选部署方式: ESP-DL INT8
- 备选部署方式: TFLite Micro + ESP-NN
- 最终性能优化方式: 手写定点 MLP

## 3. 成功标准

### 3.1 仿真成功标准

第一阶段仿真策略需要满足:

- 能稳定完成 trot gait。
- 在 0.5-1.0 m/s 下低跌倒率运行。
- 机身 roll/pitch 控制稳定。
- 不出现明显拖脚、乱甩腿、关节打限位。
- action 输出连续，无明显高频抖动。

中期仿真策略需要满足:

- 能覆盖 0-2.0 m/s 速度命令。
- 支持小范围 yaw rate command。
- 支持轻微外力扰动恢复。
- 支持摩擦、质量、执行器延迟随机化。

最终仿真策略需要满足:

- 能覆盖 0-3.0 m/s 前向速度命令。
- 高速 trot 下步态节律清晰。
- 支撑脚滑移受控。
- 摆动脚 clearance 充足。
- 关节速度、关节加速度、估计 torque、机械功率不过度异常。
- INT8 student policy 闭环表现接近 FP32 student。

### 3.2 ESP32-S3 推理成功标准

推荐验收线:

- policy 推理频率: 100 Hz 起步，200 Hz 作为优化目标。
- 200 Hz 下单周期预算: 5 ms。
- INT8 MLP 推理 P99 延迟: 小于 1 ms。
- sensor-to-command P99 延迟: 小于 3-5 ms。
- 连续运行 1 小时无 missed deadline。
- 控制任务无动态内存分配。
- 控制任务无阻塞日志输出。
- 推理异常、传感器异常、姿态异常、通信异常均有保护逻辑。

### 3.3 真机阶段成功标准

真机不直接以 3 m/s 为第一目标。推荐速度解锁:

- 阶段 A: 吊架悬空测试。
- 阶段 B: 原地站立和原地踏步。
- 阶段 C: 0.3-0.5 m/s 低速行走。
- 阶段 D: 1.0 m/s 稳定 trot。
- 阶段 E: 1.5-2.0 m/s 中速 trot。
- 阶段 F: 2.0 m/s 以上高速实验。
- 阶段 G: 在安全条件下尝试接近 3.0 m/s。

每个阶段必须检查:

- 跌倒率
- 关节目标误差
- IMU 姿态峰值
- 机身振荡
- 电机温度和电流
- 足端打滑
- 拖脚次数
- 通信超时
- policy deadline miss

## 4. 功能需求

### 4.1 训练环境需求

训练环境必须支持:

- Unitree A1 12 DOF 模型加载。
- 关节顺序、方向、零位、限位校验。
- 位置控制 actuator 建模。
- torque limit、velocity limit、motor bandwidth 建模。
- 观测延迟和动作延迟建模。
- IMU 噪声和关节角噪声建模。
- 摩擦、质量、质心、PD 参数随机化。
- velocity command curriculum。
- gait phase 输入和 phase-conditioned reward。
- teacher-student distillation。
- student policy 导出和量化验证。

### 4.2 策略输入需求

最终部署 actor 的 observation 只能使用真机可获得或固件可生成的信息。

推荐 observation:

- projected gravity 或姿态估计: 3
- IMU gyro: 3
- joint position: 12
- estimated joint velocity: 12
- last action: 12
- velocity command: 3
- gait phase sin/cos: 2
- 可选: history stack 或短历史编码

第一版 student actor 基础输入维度固定为:

```text
3 + 3 + 12 + 12 + 12 + 3 + 2 = 47
```

若使用 2-3 帧历史，维度会增加，需要重新评估 ESP32-S3 推理预算，并更新训练、导出和固件三端接口配置。

第一版 canonical joint order 固定为:

```text
FR_hip, FR_thigh, FR_calf,
FL_hip, FL_thigh, FL_calf,
RR_hip, RR_thigh, RR_calf,
RL_hip, RL_thigh, RL_calf
```

该顺序必须在 IsaacLab observation/action、policy export 和 ESP32-S3 固件中保持一致。

禁止最终 actor 依赖:

- 仿真真实 base linear velocity
- 足端接触真值
- 接触力真值
- 足端速度真值
- domain randomization 参数真值

这些信息可以给 teacher 或 critic 使用，但不能给部署端 student actor 使用。

### 4.3 策略输出需求

policy 输出为 12 个关节位置 residual target，不直接输出 torque。

命令生成:

```text
q_target = q_nominal + action_scale * policy_output
```

固件侧必须执行:

- action clamp
- action rate limit
- joint target clamp
- joint target low-pass filter
- joint limit protection
- fall protection
- communication watchdog

### 4.4 Gait phase 需求

必须支持 trot phase:

```text
FL 和 RR 同相
FR 和 RL 同相
两组相差 0.5 周期
```

phase 用途:

- 作为 actor observation。
- 作为 reward gate。
- 作为接触时序 prior。
- 作为步态节律控制输入。

phase 不应作为硬轨迹控制器完全决定关节动作。神经网络仍应拥有完整 12 DOF residual 输出能力，以保持灵活性和抗扰动能力。

### 4.5 Reward 需求

Reward 系统应使用 IsaacLab RewardManager 组织。可参考 legged_gym、RobotLab、Unitree RL Lab 的 reward 配方。

必须包含的 reward/penalty 类别:

- 速度跟踪
- 姿态稳定
- gait phase 接触时序
- swing foot clearance
- stance foot slip
- action smoothness
- joint smoothness
- torque / power
- joint limit
- 非足端碰撞
- termination

美观相关 reward 必须可度量，不能只用主观描述。

### 4.6 Teacher-student 需求

必须采用 teacher-student 或 privileged critic + student actor 的路线。

Teacher 可使用:

- base linear velocity
- base angular velocity
- foot contact
- foot position / velocity
- contact force
- full simulator state
- randomization parameters

Student 只能使用:

- IMU
- joint position
- estimated joint velocity
- last action
- command
- gait phase
- optional observation history

蒸馏完成后，最终只部署 student actor。

### 4.7 量化需求

最终部署模型需要支持 INT8 推理。

量化策略:

- 优先 QAT。
- 备选 PTQ + representative calibration set。
- 校准数据必须覆盖起步、停止、低速、中速、高速、扰动、转向和接近关节边界的状态。
- 量化后必须做 IsaacLab 闭环验证。
- 不能只用离线 action MSE 判断可部署性。

部署模型图应只包含:

- FullyConnected / Gemm
- Bias
- ReLU 或简单 clamp
- final linear

应避免:

- LSTM / GRU / attention
- LayerNorm / BatchNorm 在线执行
- tanh / sigmoid / ELU / GELU / Swish
- exp / log / sqrt / pow / divide
- 图内 normalize
- 图内 sin / cos
- 动态 shape
- custom op

## 5. 非功能需求

### 5.1 实时性

- policy loop 目标: 100 Hz 起步，200 Hz 优化。
- safety loop 目标: 500-1000 Hz。
- 电机位置命令更新: 根据硬件能力目标 500-1000 Hz。
- 控制链路必须记录 P50/P95/P99/P999 延迟。

### 5.2 可靠性

必须实现:

- sensor timeout protection
- inference timeout protection
- communication timeout protection
- abnormal action protection
- roll/pitch fall detection
- joint error protection
- joint limit protection
- low-voltage / over-current / over-temperature hook
- safe fallback stance

### 5.3 可追踪性

训练端必须记录:

- 每个 reward term 的 episode mean
- 速度跟踪误差
- 跌倒率
- 接触时序
- 足端滑移
- swing clearance
- action rate
- joint acceleration
- torque / power
- termination 原因

部署端必须记录:

- sensor timestamp
- inference start / end
- command send timestamp
- missed deadline
- action saturation count
- rate limit trigger count
- fall protection trigger
- communication timeout

### 5.4 安全性

真机测试必须具备:

- 物理急停
- 软件急停
- 吊架或安全绳
- 起步限速
- 速度逐级解锁
- 跌倒后卸力或安全姿态
- 禁止首次落地即运行高速策略

## 6. 推荐训练阶段

### 阶段 1: 模型与接口校验

目标:

- A1 URDF/USD 导入正确。
- 关节顺序、方向、零位正确。
- q_target 输出方向和真机一致。
- 默认站姿稳定。

### 阶段 2: 低速 trot

目标:

- 速度范围 0-0.8 m/s。
- 学会对角 trot。
- 不摔、不拖脚、不打限位。

### 阶段 3: 中速 trot

目标:

- 速度范围 0-1.5 或 2.0 m/s。
- 加入小范围 yaw command。
- 加入轻微扰动和小随机化。

### 阶段 4: 高速 curriculum

目标:

- 速度逐步扩大到 2.5-3.0 m/s。
- 增加执行器随机化、延迟、摩擦随机化。
- 强化 slip、clearance、power、action smoothness。

### 阶段 5: 美化 fine-tune

目标:

- 不再单纯提高速度。
- 调整动作平滑性、落地冲击、身体稳定、左右对称性。
- 通过视频和指标评估步态美观性。

### 阶段 6: Student distillation

目标:

- teacher 固定。
- student 只用部署端 observation。
- 加 observation noise、action delay、history dropout。
- 验证 student 闭环性能。

### 阶段 7: INT8 部署验证

目标:

- 导出 student actor。
- INT8 量化。
- IsaacLab 中使用量化模型闭环测试。
- ESP32-S3 上测试延迟和 jitter。

### 阶段 8: 真机逐级测试

目标:

- 悬空测试。
- 站立测试。
- 原地踏步。
- 低速行走。
- 中速行走。
- 高速实验。

## 7. 主要风险

### 7.1 3 m/s 风险

3 m/s 对 A1 属于高风险目标。风险包括:

- 触地冲击大。
- 位置控制跟踪误差放大。
- 关节速度和电流峰值高。
- 接触模型误差放大。
- ESP32-S3 延迟会转化为相位错误。
- 跌倒能量大，硬件损伤风险高。

缓解方式:

- 速度逐级解锁。
- 执行器随机化。
- 延迟建模。
- 强安全保护。
- 严格记录真机日志。

### 7.2 观测不足风险

仅 IMU + 关节角会导致状态不可完全观测。

缓解方式:

- 使用 teacher-student。
- 使用 observation history。
- 使用关节速度滤波估计。
- 不让部署 actor 依赖仿真真值速度。

### 7.3 量化风险

INT8 可能导致策略动作偏移、饱和或抖动。

缓解方式:

- QAT 优先。
- 校准集覆盖完整状态分布。
- 闭环验证。
- 输出限幅和 rate limit。

### 7.4 仿真到真机风险

理想位置控制会高估真机能力。

缓解方式:

- 建模 motor bandwidth。
- 建模 torque / velocity limit。
- 建模 delay / jitter。
- 随机化 PD 参数。
- 真机逐级测试。

## 8. 暂不纳入第一版的范围

第一版暂不做:

- 视觉输入。
- 复杂地形越障。
- 端到端力矩控制。
- 大型 RNN policy。
- 多 gait 自由切换。
- 复杂 MPC/WBC 混合控制。
- 真机直接 3 m/s 首测。

第一版专注:

- 平地 phase-conditioned trot。
- 小型 student MLP。
- 位置 residual 输出。
- 高可靠 sim-to-real 基础。
