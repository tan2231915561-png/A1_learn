# MuJoCo 从零跑通

本页用于验证外部用户能否照 A1_Base 文档跑通一个用户平台适配层示例。

## 运行环境

推荐在 WSL / Linux bash 中运行：

```bash
cd /mnt/c/Users/22319/Documents/a1_project/A1_Base
```

不要在 Windows PowerShell 里直接运行 `python3 ...`。Windows 可能命中 Store Python 别名，导致命令失败。

如果在 PowerShell 阅读中文文档出现乱码，先执行：

```powershell
chcp 65001
```

或者直接用 VS Code / 浏览器 / WSL `less` 阅读 Markdown。

## 安装 MuJoCo 依赖

推荐使用 venv：

```bash
bash scripts/15_setup_mujoco_venv.sh
```

激活：

```bash
source .venv-mujoco/bin/activate
```

如果系统缺少 `python3-venv`，先安装：

```bash
sudo apt update
sudo apt install -y python3-venv
```

不要优先使用 `pip install --user`。部分 Ubuntu / WSL Python 会启用 PEP 668 externally-managed 规则，`--user` 也可能失败。

## 运行检查

```bash
bash scripts/00_build_core.sh
bash scripts/11_build_sdk.sh
python3 conformance/check_golden_vectors.py --golden conformance/golden_vectors.json
bash scripts/14_run_mujoco_example.sh --walk-sec 3.0 --min-distance 0.01
bash scripts/18_run_mujoco_standup_trot.sh --max-abs-distance 0.35
```

期望输出：

```text
A1_Base golden vectors passed
MUJOCO_WALK_RESULT forward_distance_m 0.02526 base_height_m 0.33456
PASS mujoco position walk moved forward
```

距离数值会因 MuJoCo / Python / CPU 有轻微差异。重点是：

```text
forward_distance_m > 0.01
base_height_m > 0.18
```

## 查看 standup/trot GUI

在支持 WSLg / Linux GUI 的环境中运行：

```bash
bash scripts/18_run_mujoco_standup_trot.sh --viewer
```

动作流程：

```text
3.0s 起身到 30cm
0.5s 保持
5.0s 原地高频对角踏步
结束后回到站立保持
```

当前示例参数：

```text
step_sec = 0.25
lift = 0.04 m
stand_height = 0.30 m
```

这个 MuJoCo 示例用于验证接口和 IK 轨迹，不是正式步态控制器。

## 如果失败

先查：

```text
1. 是否在 WSL / Linux bash 中运行。
2. 是否激活 .venv-mujoco。
3. python3 -c "import mujoco, numpy" 是否成功。
4. conformance/check_golden_vectors.py 是否通过。
5. MuJoCo 输出的 base_height_m 是否过低。
```

如果 `Clock skew detected` 出现在 WSL 构建中，通常是 Windows 和 WSL 文件时间戳不同步。测试通过时可以继续；若反复出现，重新运行构建脚本或重启 WSL。
