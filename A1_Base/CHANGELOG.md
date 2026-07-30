# 变更记录

## 0.1.0-alpha

- 增加 `standard/` A1_Base 先行标准，明确关节顺序、坐标系、零位、单位、状态/命令和 backend 契约。
- 增加 `conformance/` golden vectors 和 backend 审核清单，用于仿真到实机迁移的一致性验证。
- 扩展 `A1LowStateCapability`，让 C++ 参考实现覆盖标准状态中的 motor q/dq/tau 和 IMU gyro/acc 能力标志。
- 增加平台无关 A1 FK/IK core。
- 增加轨迹和安全检查。
- 增加 SDK `SensorSnapshot` 层。
- 增加离线 FK/IK 和高度运动示例。
- 增加可选 RealSense D435/D435i 示例。
- 增加真机 LowState、遥测和传感器快照脚本。
- 增加 MuJoCo standup/trot 示例，用于验证起身和原地对角踏步轨迹。
- 增加 Unitree A1 真机 standup/trot 低层 MotorCmd 示例，包含 dry-run、关节范围、奇异值检查和阻尼退出。
- 增加开发者文档和 SDK 打包脚本。
