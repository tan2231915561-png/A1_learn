# 需求与架构审核记录

日期: 2026-06-03

## 结论

需求文档和架构文档整体一致，可以开始执行。

核心决策一致:

- 使用 IsaacLab manager-based workflow 和 RSL-RL。
- Unitree A1 12 DOF。
- 最终 actor 只使用部署端可获得 observation。
- policy 输出 12 维关节位置 residual，不输出 torque。
- gait phase 作为 trot 节律先验，不作为硬轨迹控制器。
- student actor 需要 INT8 闭环验证后再进入 ESP32-S3 部署。
- 真机测试按速度逐级解锁，不直接挑战 3 m/s。

## 已修正的执行边界

- 固定基础 student observation 为 47 维。
- 固定项目 canonical joint order 为 Unitree ROS lowCmd / A1 URDF 顺序:
  `FR, FL, RR, RL`，每条腿顺序为 `hip, thigh, calf`。
- 将 joint order、限位、默认站姿、action scale、PD 参数写入
  `configs/a1_interface.toml`，作为训练和部署共用接口契约。
- 增加 `tools/check_joint_order.py`，用于从 URDF 验证关节顺序、限位和足端 link。

## 风险与待确认项

- 当前 Python 环境未安装 IsaacLab，尚不能启动 PPO 训练。
- `configs/a1_interface.toml` 中 PD 参数来自 Unitree ROS 参考控制代码，应在真实硬件接口确认后调整。
- action scale 是第一版保守初值，需要在低速仿真中调参。
- ESP32-S3 后端优先 ESP-DL，但具体模型转换链路需在 student 网络结构固定后验证。

## 第一阶段执行项

阶段 0/1 先做接口和模型校验:

- 校验 A1 URDF 12 个转动关节和足端 link。
- 校验 joint order 与训练、导出、固件一致。
- 校验 nominal posture 在 URDF joint limits 内。
- 实现 position residual action 后处理。
- 接入 IsaacLab 后先做默认站姿 smoke test，再启动低速 trot teacher。
