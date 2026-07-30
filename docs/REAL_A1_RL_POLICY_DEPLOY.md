# Real A1 RL Policy Deploy

本页描述 `Gogo-A1-PACE-Paper-Flat-Speed-Impact-Play-v0` /
`model_5625.pt` 到真机低层控制的当前落地路径。

当前实现是 Unitree low-level SDK 直连 runtime：

```text
LowState -> 47D policy obs -> FP32 policy -> 12D action -> q_target -> LowCmd MotorCmd
```

它不启动 IsaacLab，也不启动 ROS。IsaacLab 只作为训练配置和 checkpoint 来源。

## 训练配置依据

任务注册：

```text
/home/cb/gogo-learn/isaaclab_ext/a1_locomotion/__init__.py
Gogo-A1-Flat-Fast-Robust-Play-v2 -> GogoA1FlatFastRobustEnvCfg_PLAY
```

关键控制配置：

```text
sim.dt = 0.005
decimation = 4
policy_dt = 0.020 s = 50 Hz
```

动作配置：

```text
JointPositionActionCfg(..., use_default_offset=True)
q_target = default_joint_pos + action_scale * action
```

`GogoA1FlatFastElegantEnvCfg` 把 A1 action scale 改为：

```text
hip   0.25
thigh 0.45
calf  0.45
```

`UNITREE_A1_CFG` 默认姿态：

```text
FR [-0.1, 0.8, -1.5]
FL [ 0.1, 0.8, -1.5]
RR [-0.1, 1.0, -1.5]
RL [ 0.1, 1.0, -1.5]
```

注意：IsaacLab policy 的实际 joint order 不是 A1_Base 的 `FR, FL, RR, RL` 每腿三关节顺序。仿真日志中 `JointPositionAction` 解析出的顺序是：

```text
FL_hip, FR_hip, RL_hip, RR_hip,
FL_thigh, FR_thigh, RL_thigh, RR_thigh,
FL_calf, FR_calf, RL_calf, RR_calf
```

真机 runtime 会按这个顺序构造 observation 和解码 action，然后再映射到 Unitree SDK 的电机顺序：

```text
FR hip/thigh/calf, FL hip/thigh/calf, RR hip/thigh/calf, RL hip/thigh/calf
```

仿真 actuator：

```text
stiffness = 25.0
damping   = 0.5
```

真机 runtime 默认用这组数作为基准，并通过 `--kp-scale` / `--kd-scale` 打比例。

## 构建

```bash
cd /home/cb/A1_Base
bash scripts/21_build_unitree_sdk_rl.sh
bash scripts/24_check_rl_policy_offline.sh
```

输出：

```text
real/unitree_sdk_rl/build/a1_rl_policy_real
```

模型资产：

```text
src_manifest/gogo_a1_policy_model_5625/
  a1_policy_model_fp32.h
  a1_policy_model_fp32.c
  policy_fp32_report.json
```

当前 checksum：

```text
0x3e298892
```

## 电机 encoder bias

实机 runtime 当前不在 LowState/LowCmd 接口额外补偿 `a1_motor_id_flow_20260726_clean`
识别出的 12 关节 encoder 零偏。训练策略、Unitree LowState 读数和 LowCmd 目标都按同一套
A1 关节坐标约定使用：

```text
观测进入 policy 前:     q_policy = q_encoder
下发 LowCmd 目标前:     q_cmd = q_target
速度反馈:               dq 直接使用
```

下面这组 fitted bias 只作为电机辨识/仿真 replay 的参考参数保留在 trace metadata 中，不参与实机控制路径。Unitree SDK 电机顺序 `FR hip/thigh/calf, FL hip/thigh/calf, RR hip/thigh/calf, RL hip/thigh/calf`：

```text
0.053915866,  0.032530420, -0.099517889,
0.091497369,  0.045333721, -0.007150248,
0.098850451, -0.053237975, -0.099605560,
-0.095693141, -0.042357266, 0.024042465
```

## 真机 dry-run

先停止官方运动程序：

```bash
python3 scripts/04_stop_a1_sport.py
```

然后做只读预检：

```bash
bash scripts/25_real_rl_policy_preflight.sh
```

它会检查：

```text
1. RL runtime 和离线 policy check 是否可运行。
2. 模型资产是否存在，checksum 是否匹配当前导出。
3. PC 是否能 ping 到 192.168.123.161 和 192.168.123.10。
4. 机器人 UP 板 SSH 是否可达。
5. 只读检查 A1_sport/keep_program 和 UDP socket 状态。
6. 如果 A1_sport 仍在运行，preflight 会阻塞，提示先释放低层控制权。
```

最后做 RL dry-run：

```bash
bash scripts/22_real_rl_policy_dryrun.sh
```

dry-run 只读 `LowState`，构造 observation，运行 policy，并打印部分目标，不发送位置命令。

建议首次 dry-run 使用零命令：

```bash
GOGO_TELEOP_VX=0 GOGO_TELEOP_VY=0 GOGO_TELEOP_WZ=0 \
bash scripts/22_real_rl_policy_dryrun.sh
```

## 真机 execute

必须满足：

```text
1. 机器人有物理支撑。
2. 急停或断电手段在手边。
3. A1_sport 已停止。
4. dry-run 已通过。
5. 现场有人观察温度、声音、姿态和跟踪误差。
6. preflight 中没有发现网络、模型或控制权异常。
```

首次 execute 用零命令和保守增益：

```bash
A1_CONFIRM_RL_POLICY=YES \
GOGO_TELEOP_VX=0 GOGO_TELEOP_VY=0 GOGO_TELEOP_WZ=0 \
A1_RL_KP_SCALE=0.5 A1_RL_KD_SCALE=1.0 \
bash scripts/23_real_rl_policy_execute.sh
```

确认支撑架上稳定后，再小步增加命令：

```bash
A1_CONFIRM_RL_POLICY=YES \
GOGO_TELEOP_VX=0.1 GOGO_TELEOP_VY=0 GOGO_TELEOP_WZ=0 \
A1_RL_KP_SCALE=0.5 A1_RL_KD_SCALE=1.0 \
bash scripts/23_real_rl_policy_execute.sh
```

不要首次使用当前 5625 上限命令：

```text
vx=1.90, vy=0.75, wz=1.10
```

## WiFi 遥控

推荐使用一键 GUI 启动器。它会通过 WiFi SSH 到机载电脑，自动停止 `A1_sport`，执行 preflight，做 LowState 检查，然后启动策略 runtime 站起并等待速度命令：

```bash
cd /home/cb/A1_Base
bash scripts/31_a1_rl_wifi_stand_gui.sh
```

GUI 支持虚拟摇杆遥控，也支持 `WASD` 控制平移、`Q/E` 控制角速度、空格归零、`Esc` 进入阻尼停止。键盘按下即给对应轴最大值，松开即把对应轴归零；多键同时按下时各轴独立叠加，不做速度向量归一化。

手机控制时，在机载电脑上启动 HTML 控制台：

```bash
cd /home/unitree/A1_Base-a1-pace
bash scripts/32_a1_rl_mobile_web.sh
```

手机连接 A1 WiFi 后打开：

```text
http://192.168.123.161:8088/
```

手机页面运行同一套流程：命令归零、停止旧 runtime、关闭 `A1_sport`、preflight、LowState dry-run 检查，然后启动起立和推理 runtime。页面会每 0.25 s 刷新非零速度命令；WiFi 或网页断开后，runtime 的 teleop timeout 会自动把速度归零。

使用手机 Web 遥控前，先关闭桌面端 `tools/a1_rl_wifi_stand_gui.py`。桌面 GUI 也会持续写同一个 `/tmp/a1_rl_teleop_cmd.txt`，如果两个控制端同时打开，速度命令会互相覆盖。

机载电脑运行策略，本机只通过 WiFi 写速度命令文件。也可以不用 GUI，先在本机把命令文件归零：

```bash
cd /home/cb/A1_Base
tools/a1_rl_wifi_cmd.py --zero
```

然后在一个终端里通过 WiFi 启动机载电脑上的 runtime：

```bash
ssh -o ProxyCommand='python3 /home/cb/gogo-learn/tools/ssh_bind_interface_proxy.py wlp5s0 %h %p' \
  -o StrictHostKeyChecking=no unitree@192.168.123.161 \
  'cd ~/A1_Base-a1-pace && \
   A1_CONFIRM_RL_POLICY=YES \
   A1_RL_TELEOP_FILE=/tmp/a1_rl_teleop_cmd.txt \
   A1_RL_WAIT_COMMAND_BEFORE_POLICY=YES \
   A1_RL_DURATION=3600 \
   A1_RL_STAND_SEC=6 \
   A1_RL_KP_SCALE=0.5 \
   A1_RL_KD_SCALE=1.0 \
   bash scripts/23_real_rl_policy_execute.sh'
```

另开一个本机终端发送命令：

```bash
cd /home/cb/A1_Base
tools/a1_rl_wifi_cmd.py --interactive
```

也可以单次写入：

```bash
tools/a1_rl_wifi_cmd.py --vx 0.10 --vy 0 --wz 0
tools/a1_rl_wifi_cmd.py --zero
```

`scripts/23_real_rl_policy_execute.sh` 在设置 `A1_RL_TELEOP_FILE` 时默认开启 `A1_RL_TELEOP_TIMEOUT_SEC=1.0`。交互工具会每 0.25 s 刷新一次命令文件；如果 WiFi 写入停止，runtime 会把速度命令归零。

## Runtime 行为

低层循环：

```text
500 Hz Unitree UDP send/read
50 Hz policy inference
```

observation 布局：

```text
projected_gravity[3]
imu_gyro[3]
joint_pos - default_joint_pos[12]
joint_vel[12]
last_action[12]
velocity_command[3]
gait_phase_sin_cos[2]
```

trot phase：

```text
frequency = clamp(1.4 + 0.8 * (norm([vx, vy]) + 0.35 * abs(wz)), 1.4, 3.2)
```

零命令时 phase 强制为：

```text
[sin, cos] = [0, 1]
```

安全保护：

```text
1. 默认 dry-run，不发位置命令。
2. execute 需要 --execute --confirm YES 和脚本环境变量 A1_CONFIRM_RL_POLICY=YES。
3. 启动时从当前关节角插值到训练默认姿态。
4. action clamp 到 [-1, 1]。
5. q_target 经过关节限位、速率限制和低通。
6. roll/pitch 超限或关节越界进入 damping。
7. 退出时发送 damping。
8. Unitree SDK Safety::PositionLimit 和 PowerProtect 会被调用。
9. 参数解析拒绝 NaN/Inf 和超出保护范围的速度、增益、滤波和速率参数。
10. motor temperature、execute 跟踪误差和 LowState stale tick 会触发 fault。
11. 启动阶段最多等待有效 LowState，避免第一帧零数据被误判为真机状态。
12. WiFi teleop 可设置心跳超时，命令文件不再刷新时自动归零。
```

可调保护环境变量：

```text
A1_RL_MAX_ROLL              默认 0.85 rad
A1_RL_MAX_PITCH             默认 0.85 rad
A1_RL_MAX_MOTOR_TEMP_C      默认 75
A1_RL_MAX_TRACKING_ERROR    默认 0.75 rad
A1_RL_POWER_PROTECT         默认 1，范围 1..10
A1_RL_LOG_EVERY_POLICY      默认 25，0 关闭 policy 日志
A1_RL_STARTUP_WAIT          默认 2 s
A1_RL_TELEOP_TIMEOUT_SEC    execute+teleop 默认 1.0 s，0 关闭
```

## 延迟测量

开启延迟统计：

```bash
A1_RL_LATENCY_STATS=1 A1_RL_DURATION=20 bash scripts/22_real_rl_policy_dryrun.sh
```

execute 模式下还能测真实 `SetSend/Send` 链路：

```bash
A1_CONFIRM_RL_POLICY=YES A1_RL_LATENCY_STATS=1 A1_RL_DURATION=20 bash scripts/23_real_rl_policy_execute.sh
```

可选周期打印：

```bash
A1_RL_LATENCY_STATS=1 A1_RL_LATENCY_LOG_EVERY=500 bash scripts/22_real_rl_policy_dryrun.sh
```

默认日志路径：

```text
/tmp/a1_base/real_rl_policy_dryrun/dryrun.log
/tmp/a1_base/real_rl_policy_execute/execute.log
```

解析成表格或 JSON：

```bash
scripts/27_parse_rl_latency.py /tmp/a1_base/real_rl_policy_dryrun/dryrun.log
scripts/27_parse_rl_latency.py --json /tmp/a1_base/real_rl_policy_execute/execute.log
```

日志最后会输出 `LATENCY_SUMMARY` 和多行 `LATENCY_METRIC`。单位都是 ms：

```text
recv_call                         udp.Recv() 本机调用耗时
getrecv_call                      udp.GetRecv() 本机拷贝耗时
lowstate_receive_period           本机收到相邻有效 LowState 的周期
lowstate_tick_delta_raw           相邻 LowState.tick 的原始增量；不同固件 tick 单位可能不同
state_receive_residual            LowState.tick 与本机接收时钟线性拟合后的到达抖动，不是绝对传感器年龄
receive_to_observation            本机收到 LowState 到开始构造 policy observation
observation_build                 构造 47D policy observation 的耗时
policy_compute                    FP32 policy 前向推理耗时
observation_to_send               policy tick 上从 observation 构造到对应命令 Send 完成
receive_to_send                   每个低层 tick 上从收到 LowState 到 Send 完成
setsend_send                      udp.SetSend()+udp.Send() 本机调用耗时
send_call                         udp.Send() 本机调用耗时
loop_period                       本机低层循环实际周期
sleep_late                        sleep_until 之后的迟到量
cmd_send_to_next_lowstate_tick_delta_raw Send 后下一帧新 LowState.tick 的原始差值
cmd_send_to_next_lowstate_receive Send 后下一帧新 LowState 到达本机的时间差
```

训练里建议区分三类量：

```text
observation/input delay:
  使用 receive_to_observation + observation_build + policy_compute 前的队列/抖动；
  state_receive_residual 只作为 jitter 参考，因为机器人控制器 tick 和本机 steady_clock 没有绝对同步。

action/output delay:
  execute 日志里的 observation_to_send 或 receive_to_send 是本机命令生成到 UDP 发出的延迟；
  cmd_send_to_next_lowstate_* 是命令发出后看到下一帧反馈的下界/近似，不等同于电机已经完成响应。

control jitter:
  使用 loop_period、sleep_late、policy_compute 的 p95/p99，而不是只看 mean。
```

严格的“传感器采样瞬间到本机收到”的绝对延迟，需要机器人控制器时钟和本机时钟同步，或在机器人端给包打同一时钟域的时间戳。严格的“命令到电机实际生效”需要电机侧 ACK、驱动器时间戳，或用小幅阶跃命令结合关节位置/速度响应做系统辨识。当前统计给的是 runtime 可以直接观测的主机侧链路和反馈近似，足够先把训练中的 delay/jitter randomization 补上。

## 机载 sim2real trace

sim2real 分析要让记录程序运行在 A1 机载电脑里。低层 runtime 支持 onboard trace：

```bash
A1_CONFIRM_RL_POLICY=YES \
A1_RL_TRACE=1 \
A1_RL_TRACE_LOWLEVEL_DECIMATION=1 \
bash scripts/23_real_rl_policy_execute.sh
```

也可以指定目录：

```bash
A1_RL_TRACE_DIR=/tmp/a1_base/sim2real_trace_001 bash scripts/23_real_rl_policy_execute.sh
```

trace 目录里会生成：

```text
metadata.txt
events.csv
policy_50hz.csv
lowlevel_500hz.csv
```

统一时间轴来自同一个机载低层进程的 `std::chrono::steady_clock`：

```text
mono_ns
t_from_start_s
low_tick
policy_tick
stage
cmd_seq
```

GUI 或脚本只负责写速度文件；runtime 读到命令后用自己的时钟写 `cmd_update` 事件。因此分析时以 `events.csv`
里的 `cmd_update.t_from_start_s` 为命令生效时间，不使用 GUI/SSH 的本地电脑时间。

`policy_50hz.csv` 每个 policy tick 记录完整 47D observation、raw action、clip 后 action、目标关节角、低通后目标和 policy 计算耗时。
`lowlevel_500hz.csv` 每个低层 tick 记录 LowState、IMU、12 电机 `q/dq/tauEst/temp/mode`、当前命令、当前目标、实际发送的 `q/Kp/Kd` 和 fitted bias reference。文件中的目标关节角是 Unitree motor order；action 和 observation 里的 policy 关节顺序见 `metadata.txt`。

普通体验不需要打开 trace。打开全量 500 Hz trace 会写较多 CSV，只在固定脚本命令的 sim2real 诊断中使用。

## 注意

这不是已经完成实地调参的 locomotion controller。它是可审计的第一版真机部署 runtime。真正上地前必须先在支撑架上完成 LowState 对齐、单腿方向检查、零命令站姿检查、温度/电流观察和小速度命令测试。
