# 标准状态与命令

## 状态

标准状态按 A1_Base 关节顺序表达：

```cpp
struct A1State {
  double q[12];
  double dq[12];
  double tau_est[12];
  double imu_quat[4];
  double imu_gyro[3];
  double imu_acc[3];
  double imu_rpy[3];
  double foot_force[4];
  uint64_t tick;
  double timestamp_sec;
  A1StateCapability capability;
};
```

C++ 参考实现当前使用 `a1_base::A1LowState` 表达同一语义：

```text
A1LowState.motor[i].q       -> q[i]
A1LowState.motor[i].dq      -> dq[i]
A1LowState.motor[i].tau_est -> tau_est[i]
```

其中 `i` 必须遵守标准 12 关节顺序。

`imu_quat` 顺序为：

```text
w, x, y, z
```

`foot_force` 顺序为：

```text
FR, FL, RR, RL
```

## 命令

标准命令：

```cpp
struct A1Command {
  double q_des[12];
  double dq_des[12];
  double kp[12];
  double kd[12];
  double tau_ff[12];
  bool enable[12];
};
```

C++ 参考实现当前使用 `a1_base::A1LowCmd` 表达同一语义：

```text
A1LowCmd.motor[i].q_des   -> q_des[i]
A1LowCmd.motor[i].dq_des  -> dq_des[i]
A1LowCmd.motor[i].kp      -> kp[i]
A1LowCmd.motor[i].kd      -> kd[i]
A1LowCmd.motor[i].tau_ff  -> tau_ff[i]
A1LowCmd.motor[i].enabled -> enable[i]
```

命令单位：

```text
q_des   rad
dq_des  rad/s
kp      N*m/rad 等效关节位置刚度
kd      N*m/(rad/s) 等效关节速度阻尼
tau_ff  N*m
```

如果底层平台的增益不是上述 SI 语义，用户平台适配层必须在内部转换或在适配层文档中声明等效关系和限制。

用户平台适配层必须保证 disabled joint 不会输出危险命令，并在 conformance 记录中声明 disabled command 映射为零力矩、阻尼还是平台停止占位值。
