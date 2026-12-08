# gogo2 工作区

[无相位监督预训练、选定模型和键盘推理](docs/gogo2-dreamwaq-supervised.md)

工作区分支：`codex/gogo2`。打开同目录的 `gogo2.code-workspace`，实际 Isaac Lab 工程位于 `gogo-learn/`。

这是用户提供的自定义小型四足，不是 Unitree Go2：12 个可动关节，17 个刚体，总质量约 **0.66907344 kg**。原始 `inspection_modified_final.usd` 原样保存在 `gogo-learn/assets/gogo2/`，SHA256 为 `1ec7a057f0c2cccf3139861d5fe2c726d87484bf5250929444aa400501512c51`。

`gogo2.usda` 相对引用原模型，修正四个足端刚体的坐标原点，并同步其子几何、质心和固定关节锚点。不改变世界几何、关节限位或质量；不变性测试涵盖这些属性。零关节角沿用 CAD 导出零位，不能填入 A1 的默认膝关节角。

## 驱动

用户给定最大力矩 **7.5 kgf·cm = 0.73549875 N·m**，已通过 `effort_limit_sim` 写入真实 PhysX 关节上限。适配 USD 中保留的 10 N·m/100/0 是原输入文件的原始值，运行时配置覆盖它们。

Kp/Kd 尚未确定；预览临时取 **5 N·m/rad、0.1 N·m·s/rad**，不是实机辨识结果。启动时可调整。关节目标被限制在 USD 关节范围的中间 90%，每个关节使用自己的限位。

## 模型预览

在本工作区根目录的 PowerShell 执行：

```powershell
& .\preview_gogo2.ps1 -TerrainPreset flat -Device cpu -Kp 5 -Kd 0.1
```

将 `flat` 改为 `rough` 可看厘米以下起伏地面。默认打开图形窗口、保持 CAD 零位；关闭窗口结束。这是默认姿态 PD 预览，**没有加载已训练步态策略**，因此不是 WASD 运动推理。

所有模型预览均关闭训练用的机身触地和回合超时自动重置，方便调节 Kp/Kd 并观察落地姿态。训练环境自己的终止配置仍由任务配置决定。只用 `-Kp 0 -Kd 0` 也能查看零 PD 驱动的自然下沉，且不会因机身触地自动重置。

默认预览的电机处于使能状态：零动作代表维持零位，不代表关节失能。查看无电机支撑时的趴下姿态，请明确使用失能模式：

```powershell
& .\preview_gogo2.ps1 -TerrainPreset flat -Device cpu -Passive
```

`-Passive` 将真实 PhysX 驱动刚度、阻尼和最大驱动力全部置零，并关闭碰地/超时自动重置，以便观察自然落地后的姿态；保留 USD 的机械限位。用户已确认髋关节 −14°～30° 为实机机械限位，本次不放宽。此模式会覆盖启动时的 Kp/Kd 参数。原始 USD 自带的驱动是使能状态（刚度 100、最大力矩 10 N·m），直接在 Isaac Sim 打开它也不会自动失能。

无窗口加载检查：

```powershell
& .\preview_gogo2.ps1 -TerrainPreset flat -Headless -Steps 100 -Kp 5 -Kd 0.1
```

## 查看与修改碰撞体

红色半透明叠加显示真实碰撞体：

```powershell
& .\preview_gogo2.ps1 -TerrainPreset flat -Device cpu -ShowCollisions
```

只看碰撞体，用 `-CollisionOnly` 替换 `-ShowCollisions`。两种显示模式都不改变物理几何；共 13 个盒体和 4 个足端球。

足端碰撞球当前半径约 9.088 mm，底部比可视脚底低约 1.874 mm；可视脚宽约 17.4 mm、高约 15.5 mm。当前球基本包住整个可视脚，是包络近似；球形橡胶脚可以使用球体，但这个包络差会影响接触高度。对照图和数据在工作区 `docs/gogo2_collision_audit.png/json`，灰色为可视网格投影、红色为碰撞体。图中的球按真实半径画出，没有把旋转后的外接盒误当球的尺寸。

试调四个脚的半径与球心（下面是预览示例，尚未确认实物尺寸）：

```powershell
& .\preview_gogo2.ps1 -TerrainPreset flat -Device cpu -ShowCollisions -FootRadiusMm 8.7 -FootOffsetMm 0,0,1.5
```

`FootRadiusMm` 为毫米；`FootOffsetMm` 是相对每只脚原始球心、沿该足端 CAD 零位局部 XYZ 轴的绝对偏移，正 Z 在零位朝上。参数仅改碰撞球，不改外观、质量和关节。默认创建临时预览图层，不累加偏移、不保存到模型；要持久保存这组修改，在命令后加 `-SaveCollisionEdits`。保存前会备份旧图层到本次 `gogo-learn/outputs/collision_edits/<run_id>/`。

如需恢复备份，把 `previous_gogo2_collisions.usda` 复制回 `assets/gogo2/gogo2_collisions.usda` 再打开；备份内的相对引用按该资产目录解析。

当前模型读取 `gogo-learn/assets/gogo2/gogo2_collisions.usda`。该文件是可编辑碰撞图层，相对引用 `gogo2.usda`，初始值与原模型一致。在 Isaac Sim 中打开它，可选择各刚体下的 `sf_collision_1` 修改盒体/球体尺寸和变换并保存；原始二进制 USD 原样保留。盒体的尺寸由 `size` 与局部矩阵的缩放共同决定。足端球的 `radius` 使用米。

重新生成离线核查图：

```powershell
& D:/NVIDIA/env_isaaclab/Scripts/python.exe .\gogo-learn\tools\inspect_gogo2_collisions.py --output-dir docs
```

## 环境接入

任务名：`Gogo2-DreamWaQ-Flat-v0`、`Gogo2-DreamWaQ-Rough-v0`。任务注册已接入本副本的标准训练、播放和 teleop 入口。网络使用相同 DreamWaQ 实现，当前帧 45 维、5 帧过去历史，总输入 270；critic 125 维，包含真实速度和局部地形扫描。新日志命名空间为 `gogo2_dreamwaq`。

此次没有启动训练，没有复用 A1 检查点或 AMP 专家数据。新机器人的几何、关节零位与 A1 不同，尚未准备 gogo2 的 AMP 数据。flat/rough 为模型接入起点，不代表已调好的运动训练配方。

后续训练策略的推理仍保留 WASD/QE、初始速度 0、速度上限参数、地形选择和 heading P/D 参数；提供检查点时应限定 gogo2 本轮精确目录。此阶段请使用上面的模型预览命令。

## 验证与依赖

Python：`D:/NVIDIA/env_isaaclab/Scripts/python.exe`；Isaac Lab：`D:/NVIDIA/IsaacLab`。预览显式优先使用现有 RSL-RL 3.0.1 runtime，不修改全局 pip 环境；可以通过 `GOGO2_RSL_RL_PATH` 指定兼容路径。

```powershell
& D:/NVIDIA/env_isaaclab/Scripts/python.exe -m pytest gogo-learn/tests/test_gogo2_asset.py -q
```

机器可读报告在 `docs/gogo2_validation.json`，源复制清单在 `docs/gogo2_source_snapshot.json`。真实仿真检查核对质量、12 关节限位、四足端位置、PhysX 力矩上限、极端动作限幅、网络前向、观测与奖励有限；不执行任何优化器更新。100 步短测用于确认接入，不用于证明学会行走。
