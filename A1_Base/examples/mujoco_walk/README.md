# MuJoCo 用户平台适配层示例

这个示例用于验证外部开发者能否照着 A1_Base 的读/写接口开发。

它不是正式步态算法，也不是 A1_Base 对 MuJoCo 的官方绑定。它只是演示：

```text
MuJoCo 原始状态 -> 用户平台适配层 -> SensorSnapshot 语义
A1LowCmd 语义 -> 用户平台适配层 -> MuJoCo position actuator
```

## 安装依赖

推荐：

```bash
bash scripts/15_setup_mujoco_venv.sh
source .venv-mujoco/bin/activate
```

不要优先使用 `pip install --user`。部分 Ubuntu / WSL Python 会启用 PEP 668 externally-managed 规则，导致 `--user` 安装失败。

## 运行

从 A1_Base 根目录运行：

```bash
bash scripts/14_run_mujoco_example.sh --walk-sec 3.0 --min-distance 0.01
```

期望输出：

```text
MUJOCO_WALK_RESULT forward_distance_m ...
PASS mujoco position walk moved forward
```

如果失败，先检查：

- MuJoCo 是否安装；
- 关节顺序是否保持 A1_Base 顺序；
- normal stand 初始角是否能稳定站住；
- 位置控制增益是否过大或过小；
- 足端接触和摩擦是否正常。
