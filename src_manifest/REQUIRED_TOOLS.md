# 必需工具和源码位置

`A1_Base` 是算法开发平台，不完整复制外部 ROS/Unitree 工程。仿真和真机 backend 依赖共享工作区中的下列源码。

## ROS 工作区

```text
noetic_ws/
  src/
    unitree_ros/
    unitree_guide/
    unitree_legged_msgs/
```

## 官方 A1 ROS/URDF

```text
noetic_ws/src/unitree_ros/robots/a1_description/xacro/const.xacro
noetic_ws/src/unitree_ros/robots/a1_description/xacro/leg.xacro
```

重要几何参数：

```text
thigh_offset = 0.0838
thigh_length = 0.2
calf_length = 0.2
leg_offset_x = 0.1805
leg_offset_y = 0.047
```

## FK/IK 对照实现

```text
noetic_ws/src/unitree_guide/unitree_guide/include/common/unitreeLeg.h
noetic_ws/src/unitree_guide/unitree_guide/src/common/unitreeLeg.cpp
noetic_ws/src/unitree_guide/unitree_guide/src/common/unitreeRobot.cpp
```

`A1Leg` 使用与官方 URDF 一致的 A1 几何：

```text
abad = 0.0838
hipLinkLength = 0.2
kneeLinkLength = 0.2
```

## 已验证可执行文件

构建输出位置：

```text
noetic_ws/devel/lib/unitree_guide/
```

需要的可执行文件：

```text
a1_ik_fk_motorcmd_sim_probe
a1_real_read_probe
a1_ik_stand_real_probe
a1_height_sine_damping_real_probe
a1_standup_trot_real_probe
a1_sensor_snapshot_real_demo
a1_telemetry_stream
```

发布包还会在下面目录包含部分 Unitree backend 工具源码：

```text
src_manifest/unitree_guide_tools/
```

这样可以在不复制整个 `unitree_guide` 的情况下，保留最小可审核外部工具源码。

## 可选 RealSense

SDK 包含可选 RealSense demo。它们需要 `librealsense2` 和相机硬件。

```bash
A1_BASE_SDK_BUILD_REALSENSE=ON bash A1_Base/scripts/11_build_sdk.sh
```

构建出的示例：

```text
d435_depth_demo
d435i_imu_demo
```

D435 有深度和彩色，但没有 IMU。需要 gyro/accelerometer 时使用 D435i。

## 诊断工具

有用诊断工具：

```text
a1_joint_response_scan
a1_fr_ik_fk_real_probe
a1_lowlevel_damping_probe
```

这些工具适合专家诊断，不是普通开发者主入口。

## Gogo A1 RL policy runtime

当前仓库还包含一个不依赖 ROS 的 Unitree low-level SDK 直连 runtime：

```text
real/unitree_sdk_rl/
```

依赖外部 SDK：

```text
/home/cb/A1/third_party/unitree_legged_sdk
```

构建：

```bash
bash scripts/21_build_unitree_sdk_rl.sh
bash scripts/24_check_rl_policy_offline.sh
```

模型资产：

```text
src_manifest/gogo_a1_policy_model_3897/
```

真机流程：

```bash
bash scripts/25_real_rl_policy_preflight.sh
bash scripts/22_real_rl_policy_dryrun.sh
A1_CONFIRM_RL_POLICY=YES bash scripts/23_real_rl_policy_execute.sh
```

`25_real_rl_policy_preflight.sh` 只做模型、网络和 SSH 状态检查，不停止程序。执行前仍必须停止 `A1_sport` 并完成 `docs/REAL_A1_QUICKSTART.md` 中的只读检查。

## 构建模式

仿真：

```bash
catkin_make -DROBOT_TYPE=A1 -DSIMULATION=ON -DREAL_ROBOT=OFF -DPLATFORM=amd64
```

真机：

```bash
catkin_make -DROBOT_TYPE=A1 -DSIMULATION=OFF -DREAL_ROBOT=ON -DPLATFORM=amd64
```
