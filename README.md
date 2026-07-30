# A1_Base

A1_Base 是面向 Unitree A1 的仿真到真机一致性开发基础设施。

当前定位：`v0.1.0-alpha / developer preview`。它不是完整运动控制器，也不承诺开箱即用的稳定行走能力。仓库里的 standup/trot 只是低层位置控制示例，用来验证接口、关节零点、IK 和 MotorCmd 链路。

## 核心模型

```text
SensorSnapshot -> 用户算法 -> A1LowCmd
```

- `SensorSnapshot`：单一读取接口，包含 12 关节状态、机身 IMU、足端 FK、足底力、可选 D435i IMU 等数据。
- `A1LowCmd`：单一写入接口，包含 12 个关节的 MIT 风格 `q_des/dq_des/kp/kd/tau_ff/enabled`。
- 用户算法可以依赖 ROS、Gazebo、MuJoCo、Isaac、Unitree SDK 或自研通信。
- A1_Base 不替用户绑定某个平台，只规定状态和命令语义，并提供对齐检查。

## 必读文档

`docs/` 只保留三份开发必读文档：

```text
docs/INTERFACES.md          读接口、写接口、零点对齐和最小检查
docs/MUJOCO_QUICKSTART.md   MuJoCo 示例从零跑通
docs/REAL_A1_QUICKSTART.md  真机低层 MotorCmd 示例流程
```

标准和一致性检查不放进散乱文档，固定在两个目录：

```text
standard/README.md          A1_Base 标准：坐标系、关节顺序、零位、状态/命令
conformance/README.md       用户平台适配层一致性验证
```

## 快速检查

在 Linux / WSL bash 中运行：

```bash
cd /mnt/c/Users/22319/Documents/a1_project/A1_Base
bash scripts/00_build_core.sh
bash scripts/11_build_sdk.sh
python3 conformance/check_golden_vectors.py --golden conformance/golden_vectors.json
```

MuJoCo 示例：

```bash
bash scripts/15_setup_mujoco_venv.sh
source .venv-mujoco/bin/activate
bash scripts/18_run_mujoco_standup_trot.sh --viewer
```

真机示例先看 `docs/REAL_A1_QUICKSTART.md`，不要从 execute 脚本开始。

RL policy 真机部署看：

```text
docs/REAL_A1_RL_POLICY_DEPLOY.md       模型落地、runtime 细节和延迟统计
docs/REAL_A1_RL_INFERENCE_FLOW.md      实机部署和完整推理启动流程
```

## 项目结构

```text
A1_Base/
  standard/      平台无关标准：坐标系、关节顺序、零位、状态/命令
  conformance/   golden vectors、映射模板和适配层审核清单
  core/          平台无关 C++11 FK/IK、轨迹和安全检查
  sdk/           SensorSnapshot、读取接口封装和可选传感器 demo
  examples/      用户平台适配层示例，当前包含 MuJoCo
  scripts/       构建、仿真、真机、遥测、打包入口
  config/        本地运行参数
  docs/          三份必读操作文档
  src_manifest/  外部 ROS/Unitree 依赖和集成说明
```

## 关节零点一致性

这是 A1_Base 最重要的规则。IK 输出的是标准关节角，但仿真和实机底层可能有自己的 raw 顺序、符号、单位和零偏。如果不对齐，同一个 `q_des` 在仿真和真机上会变成不同动作。

固定约定：

```text
关节顺序：FR hip/thigh/calf, FL hip/thigh/calf, RR hip/thigh/calf, RL hip/thigh/calf
坐标系：+x 向前，+y 向左，+z 向上
单位：m, rad, rad/s, s, N, N*m
```

用户平台适配层必须完成：

```text
raw 关节顺序 -> A1_Base 标准顺序
raw 角度单位 -> rad
raw 正负方向 -> A1_Base 标准方向
raw 零位     -> A1_Base 标准零位
```

最小检查看：

```text
conformance/golden_vectors.json
conformance/backend_mapping_template.json
conformance/backend_conformance_checklist.md
```

## 常用脚本

```text
00_build_core.sh                  构建平台无关 core
11_build_sdk.sh                   构建 SDK 示例
12_package_sdk.sh                 打包源码 SDK
18_run_mujoco_standup_trot.sh     MuJoCo 起身 + 原地 trot 示例
19_real_standup_trot_dryrun.sh    真机轨迹 dry-run，不下发位置命令
20_real_standup_trot_execute.sh   真机低层位置控制示例
21_build_unitree_sdk_rl.sh         构建 Unitree SDK 直连 RL policy runtime
22_real_rl_policy_dryrun.sh        真机 LowState + RL policy dry-run，不发位置命令
23_real_rl_policy_execute.sh       真机低层 RL policy execute，需显式确认
24_check_rl_policy_offline.sh      离线检查导出 policy 和 action 解码
25_real_rl_policy_preflight.sh     RL 真机网络、模型和控制权只读预检
31_a1_rl_wifi_stand_gui.sh         停 A1_sport、检查 LowState、站起并打开 WiFi GUI 遥控
32_a1_rl_mobile_web.sh             机载电脑手机 HTML 控制台
tools/a1_rl_wifi_cmd.py            通过 WiFi 向机载电脑下发 RL 速度命令
04_stop_a1_sport.py               停止 A1_sport，释放低层控制权
05_read_real_lowstate.sh          真机 LowState 只读检查
13_real_sensor_snapshot_demo.sh   真机 SensorSnapshot 只读检查
```

## 打包

```bash
bash scripts/12_package_sdk.sh
```

输出：

```text
dist/A1_Base_sdk.tar.gz
```

发布包保留源码、标准、conformance、三份必读文档、示例、脚本和 `src_manifest/`，排除 build、logs 和过程性资料。

## 安全立场

A1_Base 是算法开发平台，不替代物理机器人安全流程。真机执行必须满足：机器人被支撑、低层控制权唯一、LowState 新鲜有效、仿真与真机零点已经对齐、dry-run 通过，并且现场有人能立即急停或断电。

`20_real_standup_trot_execute.sh` 是低层位置控制示例，不是生产级步态控制器。它没有姿态闭环、力控、落足修正和跌倒恢复。
