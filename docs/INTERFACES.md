# A1_Base 最小接口

开发者先记住两个对象：

```text
SensorSnapshot   读取机器人和传感器状态
A1LowCmd         下发 12 个关节命令
```

最小控制循环：

```cpp
a1_base_sdk::SensorSnapshot sensor = user_adapter.read();
if (!sensor.ready_for_control) {
  return a1_base::make_disabled_command();
}
a1_base::A1LowCmd cmd = controller(sensor);
user_adapter.write(cmd);
```

用户平台适配层可以连接 Gazebo、MuJoCo、Isaac、Webots、Unitree SDK、ROS 或自研通信。A1_Base 不替用户实现所有平台适配，只要求用户适配层对外给出同一种 `SensorSnapshot`，并接收同一种 `A1LowCmd`。

## 输入：SensorSnapshot

头文件：

```text
sdk/include/a1_base_sdk/sensor_snapshot.hpp
```

用途：

```text
low_state    12 个关节状态、机器人 IMU、tick、timestamp
feet_body    FK 计算出的四足端位置
foot_force   FR, FL, RR, RL 顺序足底力
camera_imu   可选 D435i IMU
has_*        数据是否真实存在
valid        关节位置是否完整有效
ready_for_control  是否可以进入闭环控制
```

最小读取规则：

```text
没有 ready_for_control，就不要下发位置控制。
has_* 只表示某类数据存在，不表示整帧可控。
foot_force_valid[i] 表示单只脚的足底力是否真实存在。
```

## 输出：A1LowCmd

头文件：

```text
core/include/a1_base/types.hpp
core/include/a1_base/command.hpp
```

每个关节一条 MIT 风格命令：

```text
q_des     目标角度 rad
dq_des    目标角速度 rad/s
kp        位置刚度 N*m/rad
kd        速度阻尼 N*m/(rad/s)
tau_ff    前馈力矩 N*m
enabled   是否启用该关节命令
```

推荐用命令工厂生成默认命令：

```cpp
a1_base::make_disabled_command();
a1_base::make_damping_command(kd);
a1_base::make_position_command(q_des, kp, kd);
```

`enabled == false` 表示该关节命令不应被平台适配层转换成危险位置目标。平台适配层必须把它映射为安全默认行为，例如零力矩、阻尼或平台停止占位值。

关节顺序固定：

```text
FR hip/thigh/calf,
FL hip/thigh/calf,
RR hip/thigh/calf,
RL hip/thigh/calf
```

## 关节零点

关节零点必须统一。原因很简单：IK 输出的是“标准关节角”，但仿真和实机底层可能有自己的 raw 零位、符号和顺序。如果不对齐，同一个 `q_des` 会在仿真和实机上变成不同动作。

A1_Base 标准零位：

```text
q_leg = [0, 0, 0]
thigh 和 calf 在模型中向下伸展
足端在 hip 下方 0.4 m
```

注意：这是数学零位，不是真机安全站姿。A1 calf 的真机命令范围不包含 0，不能把 12 关节全零直接下发。

## 如何对齐

用户平台适配层必须做四件事：

```text
1. raw 关节顺序 -> A1_Base 标准顺序
2. raw 角度单位 -> rad
3. raw 正负方向 -> A1_Base 标准方向
4. raw 零位 -> A1_Base 标准零位
```

推荐填写：

```text
conformance/backend_mapping_template.json
```

## 如何检查

最小检查：

```text
1. 数学零位 FK
   q_leg = [0,0,0] 时足端必须匹配 golden_vectors.json 的 zero_pose。

2. 正常站立 IK/FK
   normal_stand 足端目标 -> IK -> FK，必须回到同一足端位置。

3. 非零 FK oracle
   用 golden_vectors.json 的 fk_oracles 检查左右、前后、符号和零偏。

4. 单关节小幅动作
   每次只动一个关节，确认响应关节、运动方向和 A1_Base 定义一致。

5. 真机只读对齐
   先读 LowState，不下发位置命令，检查 12 个 q 是否在合理范围内，FK 足端位置是否符合当前姿态。
```

标准数据：

```text
conformance/golden_vectors.json
```

标准数据自检：

```bash
python3 conformance/check_golden_vectors.py --golden conformance/golden_vectors.json
```
