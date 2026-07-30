# Real A1 Quickstart

本页只描述 A1_Base 当前已经验证过的真机最短路径。

当前真机能力定位为 `v0.1-alpha` 示例：低层 MIT `MotorCmd` 位置控制，不是生产级 locomotion controller。

## 前提

必须满足：

```text
1. 机器人有物理支撑。
2. 遥控器急停或断电手段在手边。
3. 低层控制链路只有一个客户端。
4. 已确认仿真和真机关节顺序、零点、方向一致。
5. 先 dry-run，再 execute。
```

不要跳过 `dry-run`。

## 构建真机工具

在 WSL / Linux bash 中运行：

```bash
cd /mnt/c/Users/22319/Documents/a1_project
bash A1_Base/scripts/02_build_real.sh
```

关键输出：

```text
noetic_ws/devel/lib/unitree_guide/a1_standup_trot_real_probe
```

## 停止 A1_sport

进入 PC 低层控制前必须停止 `A1_sport`：

```bash
python3 A1_Base/scripts/04_stop_a1_sport.py
```

如果输出：

```text
A1_sport/keep_program not detected after stop command
```

说明当前没有检测到官方运动程序占用低层控制。

## 只读检查

先确认 LowState 能读到：

```bash
bash A1_Base/scripts/05_read_real_lowstate.sh
bash A1_Base/scripts/13_real_sensor_snapshot_demo.sh
```

检查点：

```text
1. 12 个关节角度是有限数值。
2. IMU quaternion 合理。
3. FK feet_body 能算出当前足端位置。
```

## Standup + Trot Dry-run

当前示例动作：

```text
3.0s 从当前足端位置插值到 30cm 站姿
0.5s 保持
5.0s 原地高频对角踏步
结束后进入阻尼，再 stop
```

默认参数：

```text
stand_height = 0.30 m
step_sec = 0.25 s
trot_duration_sec = 5.0 s
lift = 0.04 m
kp_scale = 0.85
kd_scale = 1.05
min_abs_det = 0.001
max_step_dq = 0.018 rad
```

运行：

```bash
bash A1_Base/scripts/19_real_standup_trot_dryrun.sh
```

期望看到：

```text
PASS dry-run accepted standup trot plan; no position command executed
```

dry-run 会读取当前真机姿态，并规划从当前足端位置到目标站姿的轨迹。失败时不要执行。

## Execute

确认现场安全后运行：

```bash
A1_CONFIRM_STANDUP_TROT=YES bash A1_Base/scripts/20_real_standup_trot_execute.sh
```

期望看到：

```text
PASS executed standup trot probe
```

执行日志会打印部分跟踪点，例如：

```text
EXEC point=1500 q0=... q1=... q2=... tgt0=... tgt1=... tgt2=...
```

用这些日志判断关节是否跟踪目标。如果实测 q 长期滞后目标 q，优先考虑增益、供电、支撑状态和机械负载。

## 参数覆盖

可以通过环境变量覆盖：

```bash
A1_TROT_STEP_SEC=0.25 \
A1_TROT_LIFT=0.04 \
A1_TROT_STAND_HEIGHT=0.30 \
A1_KP_SCALE=0.85 \
A1_KD_SCALE=1.05 \
A1_CONFIRM_STANDUP_TROT=YES \
bash A1_Base/scripts/20_real_standup_trot_execute.sh
```

不要一次大幅提高参数。建议每次只改一个维度：

```text
1. 先提高 kp_scale。
2. 再提高 kd_scale。
3. 最后缩短 step_sec 或提高 lift。
```

## 风险边界

这个示例没有：

```text
1. 姿态闭环。
2. 足端力闭环。
3. 落足位置修正。
4. 防摔恢复。
5. 地形适应。
```

它用于验证 A1_Base 标准接口、IK、零点对齐和 Unitree 低层 MotorCmd 链路。不要把它当作完整步态控制器。
