# A1 RL Real Deployment and Inference Flow

本文档记录当前 A1 机载电脑部署和实机推理的完整流程。它对应
`A1_Base` 里的 Unitree low-level SDK 直连 runtime，不启动 IsaacLab，也不启动 ROS。

```text
LowState -> 47D observation -> FP32 C policy -> 12D action
         -> q_target -> LowCmd MotorCmd
```

## 当前入口

本机操作端：

```bash
cd /home/cb/A1_Base
bash scripts/31_a1_rl_wifi_stand_gui.sh
```

默认连接：

```text
机载电脑 IP: 192.168.123.161
电机 MCU IP: 192.168.123.10
SSH user: unitree
远端项目: /home/unitree/A1_Base-a1-pace
SSH 网卡: auto
遥控命令文件: /tmp/a1_rl_teleop_cmd.txt
```

GUI 和 `tools/a1_rl_wifi_cmd.py` 默认 `--interface auto`，会用 `ip route get 192.168.123.161`
选择实际出口网卡。需要强制指定时再传 `--interface wlp5s0` 或设置 `A1_WIFI_IFACE=wlp5s0`。

一键 GUI 默认会自动开始启动流程。只想打开 GUI、暂不启动实机：

```bash
bash scripts/31_a1_rl_wifi_stand_gui.sh --no-auto-start
```

如果远端 runtime 已经在跑，只想接管遥控命令：

```bash
bash scripts/31_a1_rl_wifi_stand_gui.sh --attach-running
```

手机 HTML 控制台运行在机载电脑本地：

```bash
cd /home/unitree/A1_Base-a1-pace
bash scripts/32_a1_rl_mobile_web.sh
```

手机连接 A1 WiFi 后打开：

```text
http://192.168.123.161:8088/
```

## 策略模型部署

真机 runtime 不直接加载 `.pt` / `.onnx`。策略会先导出成 FP32 C 数组，再编译进：

```text
real/unitree_sdk_rl/build/a1_rl_policy_real
```

当前模型资产目录格式：

```text
src_manifest/gogo_a1_policy_model_xxxx/
  a1_policy_model_fp32.h
  a1_policy_model_fp32.c
  policy_fp32_report.json
```

当前真机默认部署 checkpoint 是：

```text
logs/rsl_rl/gogo_a1_pace_paper_flat_speed_impact_v0/2026-07-28_12-10-18_pace_reverse_1p9_from5075_20260728/model_5625.pt
```

对应 FP32 C manifest 是：

```text
/home/cb/A1_Base/src_manifest/gogo_a1_policy_model_5625
checksum = 0x3e298892
```

`.pt` 只是训练产物；只有导出成 FP32 C、重新构建并同步到机载电脑后，才会成为真机 runtime 实际使用的模型。

导出一个新 checkpoint 示例：

```bash
cd /home/cb/gogo-learn
env TERM=xterm /home/cb/IsaacLab/isaaclab.sh -p tools/export_rk3566_policy.py \
  --checkpoint /path/to/model_xxxx.pt \
  --out-dir /home/cb/A1_Base/src_manifest/gogo_a1_policy_model_xxxx
```

构建并离线检查当前默认 5625 模型：

```bash
cd /home/cb/A1_Base
bash scripts/21_build_unitree_sdk_rl.sh
bash scripts/24_check_rl_policy_offline.sh
```

同步到机载电脑后，在机载电脑重新构建：

```bash
rsync -az \
  --exclude '.git/' \
  --exclude 'real/unitree_sdk_rl/build/' \
  -e "ssh -o ProxyCommand='python3 /home/cb/gogo-learn/tools/ssh_bind_interface_proxy.py wlp5s0 %h %p' -o StrictHostKeyChecking=no" \
  /home/cb/A1_Base/ unitree@192.168.123.161:/home/unitree/A1_Base-a1-pace/

ssh -o ProxyCommand='python3 /home/cb/gogo-learn/tools/ssh_bind_interface_proxy.py wlp5s0 %h %p' \
  -o StrictHostKeyChecking=no unitree@192.168.123.161 \
  'cd /home/unitree/A1_Base-a1-pace && \
   bash scripts/21_build_unitree_sdk_rl.sh && \
   bash scripts/24_check_rl_policy_offline.sh'
```

真正实机运行时，以 runtime 启动日志里的 `checkpoint=` 和 `checksum=` 为准，不要只看本机
`.pt` 文件路径。

## Encoder bias

当前实机 runtime 不在 LowState/LowCmd 接口额外补偿 fitted encoder bias。训练策略、Unitree
LowState 读数和 LowCmd 目标都按同一套 A1 关节坐标约定使用：

```text
观测进入 policy 前: q_policy = q_encoder
目标下发电机前:   q_cmd = q_target
速度反馈:         dq 直接使用
```

下面这组 fitted bias 只作为电机辨识/仿真 replay 的参考参数保留在 trace metadata 中，不参与实机控制路径。Unitree 电机顺序
`FR hip/thigh/calf, FL hip/thigh/calf, RR hip/thigh/calf, RL hip/thigh/calf`：

```text
0.053915866,  0.032530420, -0.099517889,
0.091497369,  0.045333721, -0.007150248,
0.098850451, -0.053237975, -0.099605560,
-0.095693141, -0.042357266,  0.024042465
```

对应代码在 `real/unitree_sdk_rl/a1_rl_policy_real.cpp`：

```text
motor_encoder_to_algo_q(i, q_encoder) = q_encoder
motor_algo_to_encoder_q(i, q_algo)    = q_algo
```

## 一键 GUI 做了什么

点击“起立/启动推理”后，GUI 按这个顺序执行：

```text
1. 速度命令写零。
2. SSH 到机载电脑，停止 A1_sport / keep_program。
3. 运行 scripts/25_real_rl_policy_preflight.sh。
4. 运行 scripts/22_real_rl_policy_dryrun.sh 检查 LowState；只允许 startup damping prime，不下发位置目标。
5. 启动 scripts/23_real_rl_policy_execute.sh。
6. runtime 等待有效 LowState，并做启动 damping prime。
7. 从当前关节角插值到训练默认站姿。
8. runtime 输出 `STAND complete` 后，GUI 才显示“推理就绪，等待速度命令”；旧 runtime 没有该日志时，会在起立时间结束后按时间降级判定。
9. 第一条非零速度命令到达后，runtime 输出 `POLICY started` 并进入 50 Hz policy 推理。
```

默认关键参数：

```text
stand_sec = 6.0
duration = 3600.0
Kp = 25 * kp_scale, 默认 kp_scale=1.0
Kd = 2  * kd_scale, 默认 kd_scale=1.0
fault/stop damping Kd = 4.0
target_lowpass_hz = 12.0
action_rate = 0.0，表示不限制 action target 速率
max_tracking_error = 1.20 rad
teleop_timeout = 1.0 s
teleop/runtime command guard = vx +/-1.90 m/s, vy +/-0.75 m/s, wz +/-1.10 rad/s
```

注意：`阻尼 Kd=4.0` 只用于保护、停止或 damping-only，不是策略正常推理时的 Kd。

## 推理循环

runtime 的控制频率：

```text
Unitree UDP send/read: 500 Hz
policy inference:      50 Hz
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

action 解码：

```text
action clamp 到 [-1, 1]
q_target = default_joint_pos + action_scale * action
q_target 经过关节限位
q_target 可选低通，当前默认 12 Hz
q_cmd = q_target
```

policy 的 joint order 是 IsaacLab action order：

```text
FL_hip, FR_hip, RL_hip, RR_hip,
FL_thigh, FR_thigh, RL_thigh, RR_thigh,
FL_calf, FR_calf, RL_calf, RR_calf
```

runtime 会映射到 Unitree 电机顺序：

```text
FR hip/thigh/calf, FL hip/thigh/calf, RR hip/thigh/calf, RL hip/thigh/calf
```

## GUI 遥控

GUI 有两个虚拟摇杆：

```text
平移摇杆: vx / vy
转向摇杆: wz
```

键盘控制：

```text
W/S 或 Up/Down:     前进/后退
A/D:                左移/右移
Q/E 或 Left/Right:  左转/右转
Space:              速度归零
Esc:                进入阻尼/停止
```

键盘逻辑是“按下即给对应轴最大值，松开即把对应轴归零”。`W/S` 控制 `vx`，`A/D`
叠加 `vy`，`Q/E` 控制 `wz`；多键同时按下时各轴独立生效，不做速度向量归一化。GUI 只改变速度命令，不限制 policy action 峰值；action target 速率默认也是关闭的。

手机 HTML 控制台提供同样的按住即最大值按键，并提供平移/转向两个触摸摇杆。

不用 GUI 时，可以直接写速度命令：

```bash
cd /home/cb/A1_Base
tools/a1_rl_wifi_cmd.py --zero
tools/a1_rl_wifi_cmd.py --vx 0.10 --vy 0.00 --wz 0.00
tools/a1_rl_wifi_cmd.py --interactive
```

## 保护逻辑

系统级保护分两层。

启动前保护：

```text
execute 必须有 --execute --confirm YES 和 A1_CONFIRM_RL_POLICY=YES。
preflight 检查 runtime、模型资产、网络、SSH、A1_sport 占用。
LowState 检查必须读到有效关节和 IMU 数据。
A1_sport 仍在运行时，preflight 会阻塞。
```

运行中保护：

```text
roll/pitch 超限进入 damping。
关节角越过保护范围进入 damping。
电机温度超过阈值进入 damping。
execute 下 q target 跟踪误差超过阈值进入 damping。
LowState 长时间无有效更新进入 fault。
WiFi teleop 文件超过 1 s 未刷新，速度命令自动归零。
Unitree SDK Safety::PositionLimit 始终调用。
Unitree SDK Safety::PowerProtect 默认调用，power_protect=1。
SIGINT、GUI 停止、故障退出都会写 damping LowCmd 收尾。
```

保护退出后，GUI 上按“保护后重启”会：

```text
1. 写零速度。
2. 停止旧 a1_rl_policy_real。
3. 重新停止 A1_sport。
4. 重新 preflight 和 LowState 检查。
5. 重新插值起立并等待命令。
```

## 推荐实机流程

每次上电或换策略后按这个顺序做：

```text
1. 机器人上支撑架，急停/断电在手边。
2. 确认只有一个低层控制客户端。
3. 同步最新 A1_Base 和策略 manifest 到 /home/unitree/A1_Base-a1-pace。
4. 在机载电脑构建 runtime，并看 policy_offline_check 的 checksum。
5. 本机运行 bash scripts/31_a1_rl_wifi_stand_gui.sh。
6. 看 GUI 日志确认 A1_sport 已停止、preflight PASS、LowState check PASS。
7. 等待插值起立完成。
8. 先发很小速度命令，例如 vx=0.05。
9. 观察声音、抖动、温度、roll/pitch、tracking error。
10. 有异常立即 Space 归零或 Esc 进入阻尼。
```

不要跳过 dry-run / LowState 检查，也不要在未确认 checkpoint/checksum 的情况下直接上地。
