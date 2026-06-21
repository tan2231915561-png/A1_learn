# A1_Base 标准目录

本目录是 A1_Base 的标准层。这里的文档只描述接口、单位、坐标系、零位、关节顺序和 backend 责任，不绑定 ROS、WSL、Gazebo、Unitree SDK、RealSense 或某个操作系统。

优先阅读：

```text
A1_BASE_STANDARD_v0_1.md
joint_order.md
coordinate_frames.md
zero_position.md
state_command.md
backend_contract.md
conformance_tests.md
```

实现规则：

- 平台无关算法核心只依赖 A1_Base 标准状态和标准命令；
- backend 负责把仿真或真机原始状态转换到标准状态；
- backend 负责把标准命令转换回平台原始命令；
- `conformance/golden_vectors.json` 是不同 backend 对齐的最低数值基准。
