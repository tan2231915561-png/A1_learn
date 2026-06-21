# Backend 契约

backend 是 A1_Base 标准和具体平台之间的适配层。

## 必须提供的能力

backend 必须能完成：

```text
原始状态 -> A1_Base 标准状态
A1_Base 标准命令 -> 原始命令
```

最低接口形态：

```cpp
class A1Backend {
public:
  virtual bool read(A1State& state) = 0;
  virtual bool write(const A1Command& command) = 0;
};
```

在当前 C++ 参考实现中，可用 `a1_base::A1LowState` 和 `a1_base::A1LowCmd` 作为 `A1State` 和 `A1Command` 的具体承载结构。

## 必须处理的转换

backend 必须处理：

- 关节顺序；
- 正负方向；
- 零位偏置；
- 单位；
- 时间戳；
- valid/capability；
- disabled command 的安全默认值。

这些转换不能留给用户算法处理。

## 不允许的行为

backend 不应：

- 暴露原始仿真或 SDK 关节顺序；
- 把 degree 或 mm 暴露给标准层；
- 用数值 0 表示数据不可用；
- 在未启用关节时发送未初始化命令；
- 在状态过期时静默继续执行位置控制。
