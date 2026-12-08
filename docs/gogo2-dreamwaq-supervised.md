# GoGoBot DreamWaQ 无相位监督预训练

交付模型为 2026-12-08 均衡起步续训的第 10 轮，文件为 [gogo2_dreamwaq_phase_free_epoch10.pt](../gogo-learn/assets/gogo2/models/gogo2_dreamwaq_phase_free_epoch10.pt)。原始训练检查点的 SHA-256 为 `4e25a5a2055f6c80db424e371f28a8c383c0a95316d0b76d4292346eb725a86e`。默认推理入口直接加载这个文件。

## 环境准备

已验证的环境为 Windows PowerShell、Isaac Sim 5.1.0、Isaac Lab 2.3.2 和 RSL-RL 3.0.1。先按 Isaac Lab 的安装流程创建可运行 Isaac Sim 的 Python 环境，然后用下列变量指向本机的实际路径。可将 RSL-RL 安装到当前环境，也可用独立目录保留现有环境中的 RSL-RL 版本。以下命令采用独立目录。

```powershell
$env:ISAACLAB_PATH = 'D:\NVIDIA\IsaacLab'
$env:GOGO_ISAACLAB_PYTHON = 'D:\NVIDIA\env_isaaclab\Scripts\python.exe'
$env:GOGO_RSL_RL_RUNTIME = Join-Path $PWD 'gogo-learn\outputs\runtime-rsl-3.0.1'
& $env:GOGO_ISAACLAB_PYTHON -m pip install --no-deps --target $env:GOGO_RSL_RL_RUNTIME 'rsl-rl-lib==3.0.1' 'cmaes==0.13.0'
```

训练需要兼容的 NVIDIA GPU，以及 Isaac Lab Python 环境中的 TensorBoard。模型、参考表、机器人 USD 和 BAM 参数随 Git 分支下载。

## 推理

在仓库根目录运行 PowerShell，启动时速度为零。W/S 前后，A/D 转向，Q/E 横移，Space 停车，R 复位。默认 CPU 计算，可选 `-Device cuda:0`。地形参数接受 `flat` 和 `rough`，下文的结果来自平地。线速度上限可用 `-MinX`、`-MaxX` 和 `-MaxY` 调整，转向上限用 `-MaxYaw`。

```powershell
& .\gogo-learn\training\gogo2_supervised\Play.ps1 -TerrainPreset flat
```

用 `-Headless -Steps 15` 可做无窗口加载检查。给 `-Checkpoint` 传入一个训练目录会自动选择该目录内编号最大的 `model_*.pt`。组合键按步态表的联合速度范围做等比限幅。每个策略周期由 `env.step()` 推进物理，界面刷新调用 Isaac Lab 的 `sim.render()`。

## 数据和训练流程

1. **参考表在仿真中充当老师。** [supervised_reference.npz](../gogo-learn/assets/gogo2/supervised_reference.npz) 使用 GoGoBot 的几何和关节顺序，速度上限为纵向 0.12 m/s、横向 0.048 m/s、转向 0.50 rad/s。先把指令按各轴上限归一化，混合时保持绝对值之和至多为 1。老师按速度和自身步态时钟对六个有符号方向进行插值，给出 12 个关节目标，转成 Isaac Lab 的归一化关节动作。
2. **训练样本来自真实的仿真交互。** 状态包含当前观测和五帧历史，每帧 45 维，包含指令、机身角速度、投影重力、关节位置、关节速度和上一动作。老师的时钟只在采集时使用，Actor 的相位输入维数是 0。Actor 用动作均方误差学习参考目标，CENet 用仿真的真实速度和下一帧观测训练。仿真使用 BAM M2 执行器、约 1 kg 的训练资产、0.11 m 复位高度、0.10 m 奖励基准高度和 50 Hz 策略频率。
3. **依次扩大覆盖范围。** 无相位初训加入启停和反向，再扩展至各方向 5%–100% 的速度档。随后加入双轴与三轴的不同比例组合、运行时加轴和减轴。均衡起步轮从混合指令阶段的 `model_65.pt` 接续，每批 2,048 条样本中有 1,331 条来自全范围采样、717 条来自专项采样。全范围池有 307,200 帧，专项池有 230,400 帧。专项提高低速、静止起步、停后重启的比例，在部分环境里让当前策略短时接管，再用老师动作标注这些状态，补充停滞后的恢复样本。
4. **用闭环结果选模型。** 训练期 TensorBoard 记录 Actor 和 CENet 损失、全范围与起步验证集的关节目标 RMSE。训练后独立回放单轴、混合指令、起步和重启。起步评估要求实测速率在起步后的两个时间窗中都达到同向指令速度的 50%。PPO 是后续阶段，这个检查点可作为 Actor 的初始化。

## 选轮证据

| 平地闭环指标 | 续训前 | 第 10 轮 | 第 40 轮 |
| --- | ---: | ---: | ---: |
| 起步和重启后持续行走 | 121/192 | 154/192 | 142/192 |
| 5%–15% 上限下持续行走 | 14/72 | 40/72 | 32/72 |
| 满速前进起步持续行走 | 0/4 | 2/4 | 0/4 |
| 单轴全速度段平均误差 | 41.8% | 29.9% | 27.4% |
| 不同比例混合平均误差 | 18.1% | 11.3% | 14.6% |
| 等比例混合平均误差 | 12.1% | 13.5% | 12.6% |

第 10 轮优先兼顾起步、低速和不同比例混合。满速前进起步仍有失败，等比例混合相较续训前有小幅退化。这些数据对应 Isaac Lab 平地仿真。

## PPO 实验与步态退化

下面的 PPO 试验使用显式相位探索阶段的监督检查点。当前发布的无相位第 10 轮来自之后的监督续训，已经完成平地闭环评估。

### 首次更新的对照

历史对照在同一个监督起点上评估站立和六个单轴方向，每条指令重复 6 次。仿真记录 8 秒，速度误差使用 2.5–8.0 秒的稳态窗口。两组 PPO 都固定采样动作标准差为 0.025，熵奖励系数为 0，并先做 Critic 预热。确定性评估使用策略均值动作。

| 配置 | 固定指令速度误差 | 机身倾角 RMS | 站立与六个方向重置次数 |
| --- | ---: | ---: | ---: |
| 监督起点 | 17.6% | 1.34° | 0 |
| 初始学习率 `1e-3`，自适应调度，首轮 PPO | 109.1% | 71.10° | 34 |
| 固定学习率 `1e-5`，首轮 PPO | 19.5% | 1.25° | 0 |

该对照同时改变了初始学习率和调度方式，结果支持先控制 PPO 初期的更新幅度。另一次比较将环境数从 256 增至 1024，并分别固定动作标准差为 0.025 和 0.20。在当时的 `1e-3` 自适应配置下，四组的首轮固定指令误差都从约 18.0% 升至 84.3%–132.1%。环境更多能增加轨迹数量，但采样分布仍由当前策略和噪声决定。固定标准差和关闭熵奖励是这些诊断实验的控制条件。

固定 `1e-5` 的较长试验中，固定指令速度误差从监督基线的 18.0% 升到第 201 次更新的 40.8%，两者都没有发生重置。只看是否摔倒会漏掉这种逐渐出现的速度追踪退化。

### 调整过的代码和设置

- **Critic 预热。** 监督优化集中在 Actor 和 CENet。切到 PPO 时先用当前策略采样，只更新价值网络，再用价值估计计算优势。GoGoBot 的监督任务配置为 8 次 rollout，每次每个环境 128 步。[Runner](../gogo-learn/gogo_learn/dreamwaq/runner.py)
- **自适应学习率。** 高斯 KL 的标准差项从 `log(σ_new / σ_old + 1e-5)` 改成 `log(σ_new) - log(σ_old)`，去掉新旧分布相同时由常数项引入的偏移。将上下界做成配置，历史扩速对照用初始 `1e-5`，边界 `[3e-6, 3e-5]`。KL 反映相邻策略分布的变化，连续多次小更新仍会使策略偏离监督起点。[PPO 实现](../gogo-learn/gogo_learn/dreamwaq/rsl_rl.py)
- **分开看不同指标。** `mean_std` 是采样动作分布的平均标准差。`error_vel_xy` 和 `error_vel_yaw` 分别反映当前采样指令下的平面速度和偏航角速度跟踪误差。`extended_speed_error_pct` 是扩展速度指令集上的离线相对误差，适合在同一组固定指令上对照。历史扩速试验中，线速度组的该项从 39.0% 升到 67.3%，转向组从 61.3% 降到 54.1%。试验同时涉及速度范围、奖励权重和调度变化。
- **识别推理入口造成的假问题。** 长按 S 后几步停住曾由界面刷新额外推进物理引起。修正到每周期由 `env.step()` 推进，渲染使用 `sim.render()` 后，同一模型在该回放末段达到 −0.127 m/s，目标 −0.12 m/s。组合键超出参考表速度范围的问题用归一化联合限幅解决。核对这两项后再用起步、方向跟踪、持续步态和机身姿态判断是否发生训练退化。

复盘数据来自本地实验归档的 `gogo2_supervised_ablation_20261208`、`gogo2_ppo_startup_smoke_20261207_115650`、`ppo_env_noise_20261207_112844`、`gogo2_ppo_low_lr_continue150_20261207_134133` 和 `gogo2_ppo_expanded_speed_20261207_151346`。

## 训练与离线评估入口

`gogo-learn/training/gogo2_supervised/` 存放均衡起步配方和三个离线评估入口。训练需要 Isaac Lab 和兼容的 RSL-RL 3.0.1，可通过环境变量 `ISAACLAB_PATH`、`GOGO_RSL_RL_RUNTIME` 和 `GOGO_ISAACLAB_PYTHON` 指定路径。训练使用 CUDA。下面从已交付模型启动一个新的实验。要重新跑历史上的这轮实验，将 `$origin` 设为当时混合指令阶段的 `model_65.pt`。历史中间检查点保存在各自的实验目录。

```powershell
$workflow = '.\gogo-learn\training\gogo2_supervised\Run.ps1'
$origin = '.\gogo-learn\assets\gogo2\models\gogo2_dreamwaq_phase_free_epoch10.pt'
$run = '.\gogo-learn\outputs\gogo2_supervised_experiment'
& $workflow -Stage train -RunDirectory $run -Origin $origin
& $workflow -Stage startup_probe -RunDirectory $run -Origin $origin -Epochs 10,20,40
& $workflow -Stage evaluate -RunDirectory $run -Origin $origin -Epochs 10,20,40
& $workflow -Stage mixed_command_probe -RunDirectory $run -Origin $origin -Epochs 10,20,40 -Unequal
```

用 `-TrainEpochs 1` 可验收一轮训练并生成 `model_1.pt`，完整配方默认 40 轮。训练产物和 TensorBoard 事件保存在 `-RunDirectory`。如需从头做基础查表监督再进入 PPO，可用仓库根目录的 [start_dreamwaq_supervised.ps1](../start_dreamwaq_supervised.ps1)。该入口同时保留显式相位和零相位的实验模式，当前交付使用无相位任务 `Gogo2-DreamWaQ-Supervised-Flat-v0`。
