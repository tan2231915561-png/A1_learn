# 标准零位

A1_Base 标准零位来自官方 URDF / `unitree_guide` 数学零位，但发布后以本目录文档和 `conformance/golden_vectors.json` 中冻结的数值为规范。

单腿 `q = [0, 0, 0]`：

```text
hip   = 0
thigh = 0
calf  = 0
```

含义：

- thigh 在模型中竖直向下；
- calf 继续竖直向下；
- 足端在 hip 下方 0.4 m。

数学零位 FK：

```text
FR [ 0.1805, -0.1308, -0.4000]
FL [ 0.1805,  0.1308, -0.4000]
RR [-0.1805, -0.1308, -0.4000]
RL [-0.1805,  0.1308, -0.4000]
```

注意：A1 calf 的物理命令范围不包含 0，因此数学零位不是可直接下发的真机站姿。

用户平台适配层必须把自己的原始零位转换成 A1_Base 标准零位。

## 为什么必须检查

IK 输出的是标准关节角，但不同平台的 raw 关节顺序、符号和零位可能不同。如果零点没有对齐，同一个 `q_des` 会在仿真和实机上产生不同姿态。

## 最小检查

```text
1. q_leg = [0,0,0] 做 FK，足端必须匹配 conformance/golden_vectors.json 的 zero_pose。
2. normal_stand 足端目标做 IK/FK round-trip，结果必须匹配 golden vectors。
3. fk_oracles 的非零角度必须逐项匹配，用来发现符号、左右腿和零偏错误。
4. 仿真或真机每次只动一个关节小角度，确认关节编号和运动方向正确。
```
