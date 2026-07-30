# A1_learn 项目导航与常用命令

本文是根目录索引，目标是快速定位三条主线：

- `A1_Base/`: Unitree A1 基础接口、仿真验证、真机低层部署和 RL policy 实机 runtime。
- `gogo-learn/`: IsaacLab / RSL-RL 强化学习训练、评估、导出和嵌入式部署实验。
- `a1_motor_id_flow_20260726_clean/`: A1 关节电机 chirp 采集、PACE 参数辨识、交叉验证和可视化交付包。

## 目录速览

```text
/home/cb/A1_learn/
  A1_Base/
    standard/          A1_Base 标准：坐标系、关节顺序、零位、状态/命令
    conformance/       golden vectors 和适配层一致性检查
    core/              平台无关 C++ FK/IK、轨迹、安全检查
    sdk/               SensorSnapshot、LowState 读取封装、传感器示例
    real/unitree_sdk_rl/
                       Unitree SDK 直连 RL policy runtime
    scripts/           构建、仿真、真机、RL 部署脚本入口
    tools/             WiFi GUI、手机 Web、遥控命令文件等工具
    config/systemd/    机载电脑手机 Web 控制台 systemd service
    docs/              MuJoCo、真机、RL policy 部署说明

  gogo-learn/
    configs/           A1 接口、关节顺序、环境路径配置
    isaaclab_ext/      项目内 IsaacLab A1 locomotion task 扩展
    training/          训练、play、评估、导出脚本
    tools/             joint check、模型导出、RK3566/ESP32 辅助工具
    deployment/        ESP32-S3 / RK3566 部署产物
    logs/              RSL-RL checkpoint 和运行日志
    docs/              架构、执行记录、训练计划

  a1_motor_id_flow_20260726_clean/
    data/raw_csv/      A1 实机 chirp 原始 CSV
    data/converted/    PACE tensor 和转换 manifest
    results/fit/       正式 PACE 拟合结果
    results/crossval/  固定 mean replay 交叉验证和 HTML 可视化
    scripts/           采集、辨识、可视化、RL 集成快照
    pace-sim2real/     本地 PACE 代码、数据和复跑日志快照
    remote_snapshots/  远端快照归档
    docs/              流程、复现命令、结果摘要
```

## 先读哪些文档

```text
A1_Base/README.md
A1_Base/docs/MUJOCO_QUICKSTART.md
A1_Base/docs/REAL_A1_QUICKSTART.md
A1_Base/docs/REAL_A1_RL_POLICY_DEPLOY.md
A1_Base/docs/REAL_A1_RL_INFERENCE_FLOW.md
A1_Base/src_manifest/REQUIRED_TOOLS.md

gogo-learn/README.md
gogo-learn/docs/execution.md
gogo-learn/isaaclab_ext/a1_locomotion/README.md

a1_motor_id_flow_20260726_clean/AGENTS.md
a1_motor_id_flow_20260726_clean/docs/FLOW.md
a1_motor_id_flow_20260726_clean/docs/RESULT_SUMMARY.md
a1_motor_id_flow_20260726_clean/docs/REPRODUCE_COMMANDS.md
a1_motor_id_flow_20260726_clean/docs/RERUN_BIAS_THIRD.md
```

## 关键约定

```text
A1_Base 标准顺序:
FR hip/thigh/calf, FL hip/thigh/calf, RR hip/thigh/calf, RL hip/thigh/calf

PACE motor-ID tensor 顺序:
FL_hip, FR_hip, RL_hip, RR_hip,
FL_thigh, FR_thigh, RL_thigh, RR_thigh,
FL_calf, FR_calf, RL_calf, RR_calf

gogo-learn deployable actor observation:
47D = projected_gravity[3] + gyro[3] + joint_pos[12] + joint_vel[12]
    + last_action[12] + velocity_command[3] + gait_phase_sin_cos[2]
```

注意：

- 真机 execute 前必须先 dry-run，机器人要有物理支撑，现场必须有急停或断电手段。
- `a1_motor_id_flow_20260726_clean` 识别出的 `encoder_bias` 用于 PACE/IsaacLab 仿真 actuator；A1_Base 当前真机 RL runtime 不额外叠加这组 bias。
- 电机辨识质量看 fitted replay 指标和 cross-validation，不要把 raw `command-vs-real` 误当成拟合误差。

## A1_Base 常用命令

基础构建与一致性检查：

```bash
cd /home/cb/A1_learn/A1_Base

# 如果 build 缓存来自旧路径 /home/cb/A1_Base，先刷新一次：
cmake --fresh -S core -B core/build -DA1_BASE_BUILD_TESTS=ON -DA1_BASE_BUILD_EXAMPLES=ON
cmake --fresh -S sdk -B sdk/build -DA1_BASE_SDK_BUILD_TESTS=ON -DA1_BASE_SDK_BUILD_EXAMPLES=ON -DA1_BASE_SDK_BUILD_REALSENSE=OFF

bash scripts/00_build_core.sh
bash scripts/11_build_sdk.sh
python3 conformance/check_golden_vectors.py --golden conformance/golden_vectors.json
```

MuJoCo 依赖与仿真示例：

```bash
cd /home/cb/A1_learn/A1_Base
bash scripts/15_setup_mujoco_venv.sh
source .venv-mujoco/bin/activate
bash scripts/14_run_mujoco_example.sh --walk-sec 3.0 --min-distance 0.01
bash scripts/18_run_mujoco_standup_trot.sh --viewer
```

真机只读检查：

```bash
cd /home/cb/A1_learn/A1_Base
python3 scripts/04_stop_a1_sport.py
bash scripts/05_read_real_lowstate.sh
bash scripts/13_real_sensor_snapshot_demo.sh
```

真机 standup/trot 示例：

```bash
cd /home/cb/A1_learn/A1_Base
bash scripts/19_real_standup_trot_dryrun.sh

A1_CONFIRM_STANDUP_TROT=YES \
bash scripts/20_real_standup_trot_execute.sh
```

RL policy runtime 构建和离线检查：

```bash
cd /home/cb/A1_learn/A1_Base

# 需要先提供 Unitree SDK 和 LCM；当前机器若没有这两个目录，无法从干净 cache 重建。
export UNITREE_LEGGED_SDK_ROOT=/path/to/unitree_legged_sdk
export UNITREE_LCM_ROOT=/path/to/lcm
test -d "$UNITREE_LEGGED_SDK_ROOT"
test -d "$UNITREE_LCM_ROOT"

# 如果 build 缓存来自机载电脑或旧路径，先刷新一次：
cmake --fresh -S real/unitree_sdk_rl -B real/unitree_sdk_rl/build \
  -DUNITREE_LEGGED_SDK_ROOT="$UNITREE_LEGGED_SDK_ROOT" \
  -DUNITREE_LCM_ROOT="$UNITREE_LCM_ROOT" \
  -DGOGO_A1_POLICY_MODEL_DIR=/home/cb/A1_learn/A1_Base/src_manifest/gogo_a1_policy_model_5625

bash scripts/21_build_unitree_sdk_rl.sh
bash scripts/24_check_rl_policy_offline.sh
```

`24_check_rl_policy_offline.sh` 必须在 `21_build_unitree_sdk_rl.sh` 成功后再看；否则可能跑到旧 build 里残留的二进制。

RL 真机 dry-run / execute：

```bash
cd /home/cb/A1_learn/A1_Base
python3 scripts/04_stop_a1_sport.py
bash scripts/25_real_rl_policy_preflight.sh

GOGO_TELEOP_VX=0 GOGO_TELEOP_VY=0 GOGO_TELEOP_WZ=0 \
bash scripts/22_real_rl_policy_dryrun.sh

A1_CONFIRM_RL_POLICY=YES \
GOGO_TELEOP_VX=0 GOGO_TELEOP_VY=0 GOGO_TELEOP_WZ=0 \
A1_RL_KP_SCALE=0.5 A1_RL_KD_SCALE=1.0 \
bash scripts/23_real_rl_policy_execute.sh
```

WiFi / 手机控制入口：

```bash
cd /home/cb/A1_learn/A1_Base
bash scripts/31_a1_rl_wifi_stand_gui.sh

# 机载电脑上启动手机 Web 控制台：
cd /home/unitree/A1_Base-a1-pace
bash scripts/32_a1_rl_mobile_web.sh
# 手机连接 A1 WiFi 后打开 http://192.168.123.161:8088/
```

手机 Web 控制台可选 systemd 安装入口：

```bash
cd /home/unitree/A1_Base-a1-pace
sudo cp config/systemd/a1-rl-mobile-web.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now a1-rl-mobile-web.service
sudo systemctl status a1-rl-mobile-web.service
```

PACE 实机采集相关入口：

```bash
cd /home/cb/A1_learn/A1_Base
bash scripts/28_a1_pace_collector_dryrun.sh /absolute/new/raw_output_sim_dir

A1_PACE_ROBOT_SERIAL=<robot_serial> \
A1_PACE_EVIDENCE_DIR=/absolute/evidence_dir \
bash scripts/29_a1_pace_collector_execute.sh /absolute/new/raw_output_physical_dir

bash scripts/30_a1_pace_finalize_trial.sh \
  --physical /absolute/new/raw_output_physical_dir /absolute/evidence_dir <robot_serial>
```

`29_a1_pace_collector_execute.sh` 必须在交互式 TTY 中运行，并按提示输入 `A1_PACE_COLLECT`。

## gogo-learn 常用命令

接口和测试：

```bash
cd /home/cb/A1_learn/gogo-learn
python3 tools/check_joint_order.py
PYTHONPATH=/home/cb/A1_learn/gogo-learn pytest tests
```

PACE 平地策略训练主线：

```bash
cd /home/cb/A1_learn/gogo-learn
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  A1_MOTOR_ID_ROOT=/home/cb/A1_learn/a1_motor_id_flow_20260726_clean \
  ./training/train_a1_pace_flat.py

env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  A1_MOTOR_ID_ROOT=/home/cb/A1_learn/a1_motor_id_flow_20260726_clean \
  ./training/train_a1_pace_speed.py

env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  A1_MOTOR_ID_ROOT=/home/cb/A1_learn/a1_motor_id_flow_20260726_clean \
  ./training/train_a1_pace_impact.py
```

显式 IsaacLab 训练命令模板：

```bash
cd /home/cb/A1_learn/gogo-learn
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  PYTHONPATH=/home/cb/A1_learn/gogo-learn ISAACLAB_PATH=/home/cb/IsaacLab \
  A1_MOTOR_ID_ROOT=/home/cb/A1_learn/a1_motor_id_flow_20260726_clean \
  GOGO_A1_LATENCY_MODEL=1 GOGO_A1_MAX_COMMAND_DELAY_MS=7.0 GOGO_A1_MAX_SENSOR_DELAY_MS=0.0 \
  GOGO_A1_SENSOR_NOISE_AND_FRICTION=1 GOGO_RUN_NAME=pace_paper_flat \
  /home/cb/IsaacLab/isaaclab.sh -p /home/cb/A1_learn/gogo-learn/training/isaaclab_train.py \
  --task Gogo-A1-PACE-Paper-Flat-v0 \
  --num_envs 4096 \
  --max_iterations 2400 \
  --headless
```

推荐 PACE impact GUI play：

```bash
cd /home/cb/A1_learn/gogo-learn
env TERM=xterm DISPLAY=:1 \
  A1_MOTOR_ID_ROOT=/home/cb/A1_learn/a1_motor_id_flow_20260726_clean \
  GOGO_DISTURBANCE_GUI=1 GOGO_EPISODE_LENGTH_S=120 \
  ./training/play_a1_pace_teleop.py \
  --num_envs 1
```

当前 wrapper 默认 checkpoint 是 `logs/rsl_rl/gogo_a1_pace_paper_flat_speed_impact_v0/2026-07-28_11-38-42_pace_back_posture_lateral_from4900_20260728/model_5075.pt`。

GUI 控制：

```text
点击 Isaac Sim viewport 后：
Arrow Up/Down 前进/后退
Arrow Left/Right 横移
Z/X 转向
L 清零命令
Esc 退出
```

导出 ESP32-S3 INT8 policy：

```bash
cd /home/cb/A1_learn/gogo-learn
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  /home/cb/IsaacLab/isaaclab.sh -p \
  /home/cb/A1_learn/gogo-learn/tools/export_esp32_policy.py \
  --checkpoint /path/to/model.pt \
  --out-dir /home/cb/A1_learn/gogo-learn/deployment/esp32s3/models
```

ESP32-S3 构建刷写：

```bash
. /home/cb/esp/esp-idf/export.sh
cd /home/cb/A1_learn/gogo-learn/deployment/esp32s3
idf.py set-target esp32s3
idf.py build
idf.py -p /dev/ttyACM0 flash monitor
```

当前 ESP32-S3 固件是 policy 推理 benchmark，不会直接给 A1 电机下发关节目标。

## a1motor / 电机辨识常用命令

查看结果：

```bash
cd /home/cb/A1_learn/a1_motor_id_flow_20260726_clean
less docs/RESULT_SUMMARY.md
python3 -m json.tool results/fit/a1_pace_fit_manifest.posthoc.json | less
python3 -m json.tool results/fit/fit_parameters_readable.json | less
```

打开交叉验证 HTML：

```bash
cd /home/cb/A1_learn/a1_motor_id_flow_20260726_clean
xdg-open results/crossval/a1_fixed_mean_crossval_vis_standalone.html
```

重新生成 raw CSV 跟踪图：

```bash
cd /home/cb/A1_learn/a1_motor_id_flow_20260726_clean
python3 scripts/visualization/plot_a1_chirp_joint_tracking.py \
  --csv data/raw_csv/<A1chirp.csv> \
  --out-dir results/raw_tracking_plots
```

转换 CSV 为 PACE tensor 的命令形态：

```bash
cd /home/cb/A1_learn/a1_motor_id_flow_20260726_clean
python3 scripts/identification/a1_convert_wide_chirp.py \
  --input data/raw_csv/<A1chirp.csv> \
  --output data/converted/<name>.pt \
  --manifest-output data/converted/<name>.manifest.json \
  --fixture-pose upside_down_fixed_air \
  --payload-kg 0 \
  --support back_supported_fixed_table_trunk_footprint
```

完整 PACE fit / cross-validation 复跑需要外部 IsaacLab/PACE 环境；直接按：

```text
a1_motor_id_flow_20260726_clean/docs/REPRODUCE_COMMANDS.md
```

当前目录内已经包含 `pace-sim2real/` 代码和 `data/a1_real_wide/` 数据。用本地快照做三分之一 encoder-bias 搜索的 smoke run 形态如下：

```bash
cd /home/cb/A1_learn/a1_motor_id_flow_20260726_clean/pace-sim2real
env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm \
  PYTHONPATH=/home/cb/A1_learn/a1_motor_id_flow_20260726_clean/pace-sim2real/source/pace_sim2real \
  /home/cb/IsaacLab/isaaclab.sh -p scripts/pace/a1_fit_narrow_encoder_bias.py \
  --headless \
  --task Isaac-Pace-A1-v0 \
  --num_envs 8 \
  --max-iteration 1 \
  --save-interval 1 \
  --robot-name a1_bias_third_smoke \
  --bias-scale 0.3333333333333333 \
  --data a1_real_wide/A1chirp_20260726_071950_f0p10-f1p10Hz_d20_r2_Kp25_Kd2_ampHip0p22_ampTh0p38_ampCalf0p38_cH0p10_cFT0p80_cRT1p00_cCalf-1p50_v25_a1600.pt
```

## 常见排查

```text
IsaacLab import 失败:
  用 env -u CONDA_PREFIX -u CONDA_DEFAULT_ENV -u CONDA_PROMPT_MODIFIER TERM=xterm /home/cb/IsaacLab/isaaclab.sh -p ... 启动。
  当前 shell 若带 CONDA_PREFIX，IsaacLab launcher 会优先选 conda Python，可能找不到 isaaclab/torch。

Isaac GUI 启动报 terminal type dumb:
  命令前加 TERM=xterm。

真机 LowState 读不到:
  先确认网络、A1_sport 是否仍占用低层控制、是否只有一个低层客户端。

MuJoCo Python 依赖失败:
  先 bash scripts/15_setup_mujoco_venv.sh，再 source .venv-mujoco/bin/activate。

电机辨识 manifest 里看到 payload_kg: 5.0:
  064152/071554/071950 的该字段是旧转换器元数据，最终假设是 payload_kg=0。
```

## 安全边界

- A1_Base 的 standup/trot 和 RL execute 都是研发验证入口，不是生产级步态控制器。
- 真机执行必须满足：机器人有物理支撑、急停或断电在手边、只有一个低层控制客户端、A1_sport 已停止、只读检查通过、dry-run 通过、现场有人观察。
- 首次 RL execute 使用零速度命令 再逐步提高命令。
