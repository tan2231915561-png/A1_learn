# 标准关节顺序

本文档是 `A1_BASE_STANDARD_v0_1.md` 的拆分说明。权威顺序如下：

```text
0  FR_hip
1  FR_thigh
2  FR_calf
3  FL_hip
4  FL_thigh
5  FL_calf
6  RR_hip
7  RR_thigh
8  RR_calf
9  RL_hip
10 RL_thigh
11 RL_calf
```

腿数组顺序：

```text
FR, FL, RR, RL
```

每条腿关节顺序：

```text
hip, thigh, calf
```

backend 内部可以有自己的顺序，但对外必须转换成上面的 A1_Base 顺序。

推荐在代码中使用枚举和 `joint_index(LegId, JointId)`，不要使用散落的裸数字。
