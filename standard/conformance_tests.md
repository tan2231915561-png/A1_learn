# 合规测试

每个 backend 接入 A1_Base 前，应通过本文件描述的测试。

## 1. Joint Order Test

对 12 个关节逐个施加小幅命令，确认只有目标关节响应。

目标：

```text
验证 backend 关节重排正确
```

## 2. Sign Test

对 hip、thigh、calf 分别施加正方向小角度，确认仿真和实机方向与 A1_Base FK/IK 约定一致。

目标：

```text
验证符号修正正确
```

## 3. Zero Pose Test

使用标准 `q = 0` 做 FK，结果必须匹配 `golden_vectors.json`。

注意：真机不应直接命令全零姿态。这个测试用于数学和映射检查。

## 4. Normal Stand Test

标准站立足端目标经 IK 得到的关节角必须匹配 golden vectors，FK round trip 必须回到足端目标。

## 5. State Normalization Test

给 backend raw state，归一化后的 A1_Base state 必须满足：

```text
顺序正确
单位正确
符号正确
零位正确
capability 正确
```

还必须检查：

- `timestamp_sec` 单调或 backend 明确说明 tick/timestamp 语义；
- stale state 不会继续进入位置控制；
- NaN/Inf 被拒绝；
- capability 缺失时不能用数值 0 伪装有效数据。

## 6. Command Normalization Test

给 A1_Base command，backend 原始命令必须满足：

```text
顺序正确
符号正确
零位偏置正确
单位正确
```

命令检查必须覆盖：

- standard -> raw -> standard round-trip；
- `q_des/dq_des/tau_ff` 的单位；
- `kp` 的等效单位为 `N*m/rad`；
- `kd` 的等效单位为 `N*m/(rad/s)`；
- NaN/Inf 被拒绝；
- 超出关节范围的命令被拒绝或被明确限幅并记录。

## 7. Disabled Command Safety Test

当 `A1MotorCmd.enabled == false` 时，平台适配层不得发送危险位置命令。必须映射到该平台的安全默认值。

平台适配层文档必须写明每个平台的 disabled raw 命令具体是什么，例如零力矩、阻尼或停止占位值。

## 8. Round-trip Test

构造一组包含零位、正常站立、非零 FK oracle 的标准状态和命令，验证：

```text
standard state -> raw state fixture -> standard state
standard command -> raw command -> standard command
```

round-trip 误差必须小于 backend 声明容差。

## 通过标准

backend 应记录：

- 测试平台；
- backend 名称；
- 标准版本；
- golden vector 版本；
- 测试日期；
- 通过/失败项。
