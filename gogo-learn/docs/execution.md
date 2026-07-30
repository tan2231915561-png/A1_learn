# 执行状态

日期: 2026-06-03

## 当前目标

不在文档审核处停止，继续推进到:

1. IsaacLab / RSL-RL 训练 A1 trot teacher。
2. Student distillation。
3. Student policy 导出、INT8 量化和闭环/离线推理验证。
4. ESP32-S3 USB 连接设备刷写并运行推理。

## 环境定位

- Isaac Sim: `/home/cb/isaac-sim-standalone-5.1.0-linux-x86_64`
- Isaac Sim 版本: `5.1.0-rc.19+release.26219.9c81211b.gl`
- Isaac Sim Python: `/home/cb/isaac-sim-standalone-5.1.0-linux-x86_64/python.sh`
- A1 URDF: `/home/cb/urdf/unitree_ros/robots/a1_description/urdf/a1.urdf`
- GPU: NVIDIA GeForce RTX 5070, driver 580.126.09
- ESP32-S3 USB: `/dev/ttyACM0`, USB ID `303a:1001`
- 当前用户在 `dialout` 组，可访问 `/dev/ttyACM0`

## 已解决问题

- 初始系统未找到 ESP-IDF 的 `idf.py` 或常见 `export.sh`。
- 已安装 ESP-IDF v5.5.4 到 `/home/cb/esp/esp-idf`，并完成 ESP32-S3 build/flash/monitor 验收。

## 已完成环境安装

- IsaacLab 已安装到 `/home/cb/IsaacLab`。
- IsaacLab git ref: `v2.3.2` / commit `37ddf626871758333d6ed89cf64ad702aef127d0`。
- `/home/cb/IsaacLab/_isaac_sim` 已链接到本机 Isaac Sim 5.1 目录。
- Isaac Sim Python 已可导入:
  - `isaaclab`
  - `isaaclab_tasks`
  - `isaaclab_rl`
  - `rsl_rl`
  - `gymnasium`
  - `onnx`
  - `torch`
  - `warp`

## 依赖告警

`pip check` 仍报告 Isaac Sim 自带环境中的若干告警:

- `typeguard`、`usd-core`、`docstring-parser`、`pyjwt` 缺失。
- `nvidia-srl-usd-to-urdf` 要求 `lxml<5.0.0`，当前为 `5.4.0`。
- `fastapi 0.115.7` 要求 `starlette<0.46.0`，IsaacLab 安装了 `starlette 0.49.1`。

这些告警暂未阻塞 IsaacLab import 和 RSL-RL locomotion 训练入口。若后续工具调用到相关包，再按实际报错修复。

## 处理计划

- 安装 ESP-IDF 到项目外部路径，目标优先使用稳定 release/v5.5 或与 ESP-DL 兼容版本。
- 本项目只提交配置、任务扩展、训练脚本、固件源码和文档，不提交外部大仓库。

## IsaacLab A1 任务

已确认 IsaacLab 内置 A1 manager-based velocity locomotion 任务:

- Flat: `Isaac-Velocity-Flat-Unitree-A1-v0`
- Flat play: `Isaac-Velocity-Flat-Unitree-A1-Play-v0`
- Rough: `Isaac-Velocity-Rough-Unitree-A1-v0`
- Rough play: `Isaac-Velocity-Rough-Unitree-A1-Play-v0`

默认 RSL-RL flat 配置:

- experiment: `unitree_a1_flat`
- max_iterations: `300`
- actor hidden dims: `[128, 128, 128]`
- action: joint position action, scale `0.25`

## 下一阶段验收

- `python3 tools/check_joint_order.py` 通过。
- IsaacLab 环境可导入并能列出 manager-based 任务。
- 内置 A1 flat task 能通过 headless smoke test。
- 训练脚本能启动低速 teacher PPO。

## Smoke Test 记录

命令:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Flat-Unitree-A1-v0 \
  --num_envs 16 \
  --max_iterations 1 \
  --headless
```

结果:

- 通过。
- 场景创建时间: 104.24 s。
- action shape: 12。
- policy observation shape: 48。
- 1 iteration 训练完成，384 timesteps。
- 日志目录: `/home/cb/IsaacLab/logs/rsl_rl/unitree_a1_flat/2026-06-03_01-36-13`

注意:

- 内置 A1 flat task 的 policy observation 包含真实 `base_lin_vel`，因此只适合作为 teacher/baseline。
- 项目最终 student actor 必须改为 47 维 deployable observation: 去掉 `base_lin_vel`，保留 IMU gyro、projected gravity、joint pos、joint vel、last action、velocity command，并增加 gait phase sin/cos。

## Baseline A1 训练记录

命令:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/IsaacLab/scripts/reinforcement_learning/rsl_rl/train.py \
  --task Isaac-Velocity-Flat-Unitree-A1-v0 \
  --num_envs 2048 \
  --max_iterations 300 \
  --headless
```

结果:

- 通过，训练跑满 300 轮。
- 日志目录: `/home/cb/IsaacLab/logs/rsl_rl/unitree_a1_flat/2026-06-03_01-39-17`
- 最终 checkpoint: `model_299.pt`
- 最终 iteration 299 指标:
  - mean reward: `29.84`
  - mean episode length: `990.46`
  - base velocity xy error: `0.2467`
  - base velocity yaw error: `0.4897`
  - termination time_out: `0.9799`
  - termination base_contact: `0.0201`

说明:

- 该 baseline 使用 IsaacLab 内置 A1 flat 任务，actor observation 为 48 维且包含真实 `base_lin_vel`。
- 该结果证明 Isaac Sim 5.1、IsaacLab v2.3.2、RSL-RL、GPU 和 A1 环境链路能完成完整 PPO 训练。
- 该 checkpoint 不作为 ESP32-S3 最终部署模型。

## 项目 Student 任务记录

已实现本项目自定义 IsaacLab task:

- train: `Gogo-A1-Flat-Student-v0`
- play/export: `Gogo-A1-Flat-Student-Play-v0`

自定义 actor/critic 结构:

- policy observation shape: `47`
- critic observation shape: `48`
- action shape: `12`
- actor MLP: `47 -> 128 -> 128 -> 128 -> 12`
- critic MLP: `48 -> 128 -> 128 -> 128 -> 1`
- activation: `ReLU`
- RSL-RL obs groups: `{"policy": ["policy"], "critic": ["critic"]}`

Student smoke test 命令:

```bash
GOGO_NUM_ENVS=16 GOGO_MAX_ITERATIONS=1 ./training/train_teacher.py
```

结果:

- 通过。
- 日志目录: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-48-40`
- checkpoint: `model_0.pt`
- Observation Manager 输出确认:
  - policy terms: projected gravity, base angular velocity, joint position, joint velocity, last action, velocity command, gait phase
  - critic terms: base linear velocity, base angular velocity, projected gravity, velocity command, joint position, joint velocity, last action

## 导出 Smoke Test 记录

命令:

```bash
GOGO_PLAY_STEPS=8 ./training/export_policy.py \
  --checkpoint /home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-48-40/model_0.pt \
  --play-steps 8
```

结果:

- 通过。
- play/export wrapper 能在有限步数后退出，不会无限运行。
- 导出文件:
  - `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-48-40/exported/policy.pt`
  - `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-48-40/exported/policy.onnx`

下一步:

- 启动 `Gogo-A1-Flat-Student-v0` 300 轮训练。
- 使用最终 checkpoint 跑有限步推理并导出最终 ONNX/JIT。
- 生成 ESP32-S3 可用的定点权重和固件工程。

## Student 300 轮训练记录

命令:

```bash
GOGO_NUM_ENVS=2048 GOGO_MAX_ITERATIONS=300 ./training/train_student.py
```

结果:

- 通过，训练跑满 300 轮。
- 日志目录: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-52-21`
- 最终 checkpoint: `model_299.pt`
- 最终 iteration 299 指标:
  - mean reward: `26.59`
  - mean episode length: `976.38`
  - base velocity xy error: `0.3399`
  - base velocity yaw error: `0.4776`
  - termination time_out: `0.9603`
  - termination base_contact: `0.0397`

最终导出命令:

```bash
./training/export_policy.py \
  --checkpoint /home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-52-21/model_299.pt \
  --play-steps 512
```

结果:

- 通过，512 步 headless play/export 正常退出。
- 导出文件:
  - `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-52-21/exported/policy.pt`
  - `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-52-21/exported/policy.onnx`

## INT8 嵌入式模型记录

命令:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/gogo-learn/tools/export_esp32_policy.py \
  --checkpoint /home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-52-21/model_299.pt \
  --out-dir /home/cb/gogo-learn/deployment/esp32s3/models
```

结果:

- 通过。
- 生成:
  - `deployment/esp32s3/models/a1_policy_model.h`
  - `deployment/esp32s3/models/a1_policy_model.c`
  - `deployment/esp32s3/models/policy_int8_report.json`
- policy checksum: `0xed5b2dab`
- 主机随机观测 FP32/INT8 误差:
  - samples: `8192`
  - mean abs error: `0.0130717`
  - p95 abs error: `0.0348747`
  - max abs error: `0.133228`
- C 侧主机编译/运行验证通过:

```bash
gcc -std=c11 -Wall -Wextra -O2 \
  -Ideployment/esp32s3/components/gogo_policy/include \
  -Ideployment/esp32s3/models \
  deployment/esp32s3/components/gogo_policy/gogo_policy.c \
  deployment/esp32s3/models/a1_policy_model.c \
  -x c - -lm -o /tmp/gogo_policy_host_test
```

说明:

- 第一版固件使用项目内手写 INT8 MLP，不依赖 ESP-DL。
- 权重采用 per-output-channel int8，激活采用每层 dynamic int8。
- 固件端输出仍执行 action clamp，后续接真机低层控制时还需要加 rate limit、joint limit、watchdog 和通信保护。

## ESP-IDF 状态

- 目标安装路径: `/home/cb/esp/esp-idf`
- 版本: `ESP-IDF v5.5.4`
- 安装命令:

```bash
mkdir -p /home/cb/esp
git clone --recursive --depth 1 --branch v5.5.4 \
  https://github.com/espressif/esp-idf.git /home/cb/esp/esp-idf
cd /home/cb/esp/esp-idf
./install.sh esp32s3
```

构建命令:

```bash
. /home/cb/esp/esp-idf/export.sh
cd /home/cb/gogo-learn/deployment/esp32s3
idf.py set-target esp32s3
idf.py build
```

构建结果:

- 通过。
- target: `esp32s3`
- app version: `a1-int8-ed5b2dab`
- binary: `deployment/esp32s3/build/gogo_a1_policy.bin`
- binary size: `0x34510`
- flash header size: `16MB`

刷写命令:

```bash
. /home/cb/esp/esp-idf/export.sh
cd /home/cb/gogo-learn/deployment/esp32s3
idf.py -p /dev/ttyACM0 flash
```

刷写结果:

- 通过。
- chip: `ESP32-S3 (QFN56) revision v0.2`
- features: WiFi, BLE, Embedded PSRAM 8MB
- USB mode: USB-Serial/JTAG
- MAC: `98:a3:16:ca:66:bc`

板端运行结果:

- monitor 工具: `idf.py monitor` 需要 TTY；非交互环境下用 `stty` + `cat /dev/ttyACM0` 采集串口日志。
- 启动日志确认:
  - project: `gogo_a1_policy`
  - app version: `a1-int8-ed5b2dab`
  - ESP-IDF: `v5.5.4`
  - boot flash size: `16MB`
  - obs/action: `47/12`
  - policy checksum: `0xed5b2dab`
  - checkpoint: `/home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-52-21/model_299.pt`
- 推理 benchmark:
  - batch: `runs=2000`
  - avg latency: `3474 us`
  - min latency: `3466-3467 us`
  - max latency: `3481 us`

注意:

- 当前固件是策略推理 benchmark，只验证 ESP32-S3 上 INT8 policy inference。
- 尚未接入 A1 电机控制链路；真机控制仍需要独立实现 joint target 输出、限幅、rate limit、watchdog 和急停。

## IsaacLab GUI 遥控记录

### 2026-07-28 推荐 PACE impact GUI

用途: 本机 IsaacSim GUI 查看推荐的 `model_4900.pt`，启用识别电机模型和外力扰动 GUI；不接实机。

固定启动:

```bash
cd /home/cb/gogo-learn
env TERM=xterm DISPLAY=:1 \
  GOGO_DISTURBANCE_GUI=1 GOGO_EPISODE_LENGTH_S=120 \
  ./training/play_a1_pace_teleop.py \
  --task Gogo-A1-PACE-Paper-Flat-Speed-Impact-Play-v0 \
  --checkpoint /home/cb/gogo-learn/logs/rsl_rl/gogo_a1_pace_paper_flat_speed_impact_v0/2026-07-28_03-09-24_pace_foot_resistance_from4496_20260728/model_4900.pt \
  --num_envs 1
```

启动前如怀疑有旧 GUI，检查并按进程组关闭:

```bash
ps -ef | rg -i "isaaclab_teleop_play|play_a1_pace|rsl_rl/play|model_"
ps -o pid,pgid,stat,etime,cmd -p <PID>
kill -TERM -<PGID>
```

坑点: 固定 `TERM=xterm`，否则可能报 `tabs: terminal type 'dumb' cannot reset tabs`。不要直接用 conda/system Python 跑 IsaacLab play，否则可能 `ModuleNotFoundError: No module named 'isaaclab'`。必须显式传 task 和 `model_4900.pt`，避免 wrapper 默认旧模型。窗口打开后先点击 viewport。

控制: Arrow 前后/左右，`Z`/`X` 转向，`L` 清零，`ESC` 退出；`GOGO Disturbance` 面板可手动加外力。

### 本机 FP32 平地走（推荐）

用途:

- 本机直接加载 FP32 checkpoint 做 IsaacLab GUI 闭环推理。
- 不启动 RK3566/TCP policy server。
- 适合临时看平地行走效果和键盘遥控。

已确认可启动配置:

- task: `Gogo-A1-Flat-Fast-Elegant-Play-v1`
- checkpoint: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_flat_fast_elegant_v1/2026-06-06_01-52-10_resume1000_to_amazing/model_6199.pt`
- X11 display: `DISPLAY=:1`

启动命令:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER \
  TERM=xterm DISPLAY=:1 \
  PYTHONPATH=/home/cb/gogo-learn \
  ISAACLAB_PATH=/home/cb/IsaacLab \
  GOGO_TELEOP_VX=0.65 GOGO_TELEOP_VY=0.35 GOGO_TELEOP_WZ=0.9 \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/gogo-learn/training/isaaclab_teleop_play.py \
  --task Gogo-A1-Flat-Fast-Elegant-Play-v1 \
  --num_envs 1 \
  --checkpoint /home/cb/gogo-learn/logs/rsl_rl/gogo_a1_flat_fast_elegant_v1/2026-06-06_01-52-10_resume1000_to_amazing/model_6199.pt \
  --real-time
```

控制:

- 先点击 Isaac Sim viewport 让窗口拿到键盘焦点。
- Arrow Up/Down: 前进/后退。
- Arrow Left/Right: 横移。
- Z/X: 原地旋转。
- L: 清零速度命令。
- ESC 或关闭窗口: 停止 GUI play。

### 早期 student FP32 GUI 记录

目标:

- 在本机 X11 图形会话里拉起 IsaacLab 非 headless 窗口。
- 使用最终 student checkpoint 控制 1 个 A1 环境。
- 用 IsaacLab `Se2Keyboard` 将键盘 SE(2) 速度命令写入 `base_velocity` command term。

启动命令:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm DISPLAY=:1 \
  PYTHONPATH=/home/cb/gogo-learn ISAACLAB_PATH=/home/cb/IsaacLab \
  GOGO_TELEOP_VX=0.65 GOGO_TELEOP_VY=0.35 GOGO_TELEOP_WZ=0.9 \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/gogo-learn/training/isaaclab_teleop_play.py \
  --task Gogo-A1-Flat-Student-Play-v0 \
  --num_envs 1 \
  --checkpoint /home/cb/IsaacLab/logs/rsl_rl/gogo_a1_flat_student/2026-06-03_01-52-21/model_299.pt \
  --real-time
```

控制:

- 先点击 Isaac Sim viewport 让窗口拿到键盘焦点。
- Arrow Up/Down: 前进/后退。
- Arrow Left/Right: 横移。
- Z/X: 原地旋转。
- L: 清零速度命令。
- ESC 或关闭窗口: 停止 GUI play。

## Flat fast robust v2 续训记录

目标:

- 从当前本机 GUI 使用的 FP32 平地模型 `model_6199.pt` 继续训练。
- 提升高速前进、侧移、转向时的灵活性。
- 通过更强姿态/竖向速度惩罚和轻量随机推扰降低摔倒率。

新任务:

- train: `Gogo-A1-Flat-Fast-Robust-v2`
- play: `Gogo-A1-Flat-Fast-Robust-Play-v2`
- checkpoint seed: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_flat_fast_elegant_v1/2026-06-06_01-52-10_resume1000_to_amazing/model_6199.pt`

续训命令:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  PYTHONPATH=/home/cb/gogo-learn ISAACLAB_PATH=/home/cb/IsaacLab \
  GOGO_RUN_NAME=fast_robust_v2_from6199 \
  GOGO_LOAD_OPTIMIZER=0 GOGO_ACTION_STD_SET=0.35 \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/gogo-learn/training/isaaclab_train.py \
  --task Gogo-A1-Flat-Fast-Robust-v2 \
  --num_envs 4096 \
  --max_iterations 1600 \
  --headless \
  --resume \
  --load_run 2026-06-06_01-52-10_resume1000_to_amazing \
  --checkpoint model_6199.pt
```

结果:

- 通过，训练跑满 1600 轮。
- 日志目录: `/home/cb/gogo-learn/logs/rsl_rl/gogo_a1_flat_fast_elegant_v1/2026-06-09_17-41-15_fast_robust_v2_from6199`
- 最新 checkpoint: `model_7798.pt`
- 最终 iteration 7798 指标:
  - mean reward: `42.73`
  - mean episode length: `993.12`
  - base velocity xy error: `0.5968`
  - base velocity yaw error: `0.4881`
  - termination time_out: `0.9990`
  - termination base_contact: `0.0010`

说明:

- v2 训练命令范围更难:
  - `lin_vel_x=(-0.25, 2.35)`
  - `lin_vel_y=(-0.75, 0.75)`
  - `ang_vel_z=(-1.15, 1.15)`
- v2 加入了 6-10s 间隔轻量随机推扰，并扩大摩擦/质量随机化范围。
- 最终摔倒终止率约 `0.0010`，接近 v1 在更简单命令分布下的水平。

GUI 验证命令:

```bash
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER \
  TERM=xterm DISPLAY=:1 \
  PYTHONPATH=/home/cb/gogo-learn \
  ISAACLAB_PATH=/home/cb/IsaacLab \
  GOGO_TELEOP_VX=0.75 GOGO_TELEOP_VY=0.45 GOGO_TELEOP_WZ=1.0 \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/gogo-learn/training/isaaclab_teleop_play.py \
  --task Gogo-A1-Flat-Fast-Robust-Play-v2 \
  --num_envs 1 \
  --checkpoint /home/cb/gogo-learn/logs/rsl_rl/gogo_a1_flat_fast_elegant_v1/2026-06-09_17-41-15_fast_robust_v2_from6199/model_7798.pt \
  --real-time
```
