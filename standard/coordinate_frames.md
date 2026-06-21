# 标准坐标系

A1_Base 标准机身坐标系：

```text
+x 向前
+y 向左
+z 向上
```

该坐标系来自已验证的 A1 URDF/control 约定。发布后以后文数值和 `conformance/golden_vectors.json` 为规范，backend 不需要依赖 URDF 或 ROS 才能实现。

足端位置默认在 body frame 中表示。其它坐标系必须在字段名或函数名中明确标出。

hip frame 相对 body frame 的平移：

```text
FR [ 0.1805, -0.0470, 0.0]
FL [ 0.1805,  0.0470, 0.0]
RR [-0.1805, -0.0470, 0.0]
RL [-0.1805,  0.0470, 0.0]
```

RealSense 或其它外部传感器必须记录相对 body frame 的外参，不能直接把相机坐标当成 A1 body frame。
