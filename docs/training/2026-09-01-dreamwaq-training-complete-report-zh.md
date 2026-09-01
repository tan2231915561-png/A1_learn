# DreamWaQ 四足强化学习训练入门教程

> 目标读者：第一次接触四足机器人强化学习的实习生。
> 目标：学会搭建一个可运行、可评估、可排错、可复现的 DreamWaQ/PPO 训练闭环，而不是只会启动一次训练。

## 0. 阅读方式与证据级别

文中每个结论都带有证据级别：

- **论文事实**：来自 DreamWaQ 论文；
- **公开代码事实**：来自公开实现或 Isaac Lab 通用接口；
- **案例观察**：本项目实际实验得到的结果，只用于演示方法；
- **待验证假设**：合理但尚未被 A/B 实验证明，不能当作结论。

正文只使用相对路径和变量名，不绑定某台电脑、某个盘符或某个操作系统。案例的日志目录、模型编号和完整数值放在文末，便于核对但不影响迁移。

整套训练遵循一个闭环：

```text
提出假设
  -> 只修改一个主要变量
  -> 2 轮 smoke
  -> 固定条件基线评估
  -> 20~50 轮短试验
  -> 能力/安全门槛
  -> 允许长训
  -> 回归评估与 GUI 复核
```

任何一步失败，都回到上一步找证据；不要用“再训练久一点”替代排错。

## 0.1 四个主题组成的学习骨架

建议按下面顺序学习。外部论文负责解释“为什么这样设计”，仓库代码负责说明“这个项目具体怎么落地”。

| 学习主题 | 先读什么 | 重点问题 | 仓库内对应内容 |
|---|---|---|---|
| DreamWaQ 模型 | [论文 PDF](https://arxiv.org/pdf/2301.10602) | 为什么 Actor 只看本体历史，而 Critic 可以看特权状态？CENet 和 AdaBoot 解决什么问题？ | `gogo-learn/gogo_learn/dreamwaq/model.py`、`rsl_rl.py`、`storage.py`、`isaaclab_ext/a1_locomotion/pace_dreamwaq_env_cfg.py` |
| DreamWaQ 入门解析 | [中文博客](https://zhuanlan.zhihu.com/p/2019468787099911584) | 先建立观测、动作、奖励、PPO、sim-to-real 的直觉 | 本教程第 1～7 节；博客是二级解释材料，公式和实现以论文/代码为准 |
| PACE sim-to-real | [PACE 论文](https://arxiv.org/pdf/2509.06342)、[PACE 文档](https://pace.filipbjelonic.com/) | 如何用 actuator 建模、系统辨识和能量模型减少 sim-to-real gap？ | `gogo-learn/isaaclab_ext/a1_locomotion/pace_actuator_cfg.py`、`pace_manifest_actuator_cfg.py`、`actuators/servo.py`、`env_cfg.py` |
| AMP 风格学习 | [AMP 入门解析](https://www.robotsfan.com/posts/1742892a.html)、[AMP 论文](https://arxiv.org/pdf/2104.02180) | 判别器如何从状态转移学习动作风格？为什么数据契约和判别器稳定性重要？ | `gogo-learn/gogo_learn/dreamwaq/amp_motion.py`、`amp_style.py`、`amp_rsl_rl.py`、`training/convert_*amp*.py` |

### 推荐阅读顺序

1. 先看中文博客，建立名词直觉；
2. 再看 DreamWaQ 论文的 Fig.1、Fig.2、式(1)～(8)和 Table I；
3. 对照 `model.py` 和 `rsl_rl.py`，找出每个论文模块在代码中的入口；
4. 读 PACE 文档和论文的 actuator、system identification、learning environment 章节，再看 `pace_actuator_cfg.py`；
5. 最后读 AMP 论文第 5 节和本项目 AMP 文件，理解为什么先审数据再做 pilot。

### 四个主题之间的关系

```text
DreamWaQ：解决“只用本体传感器如何适应未知地形”
      |
      v
PACE：让仿真中的电机/延迟/能量行为更接近真实机器人
      |
      v
PPO：在任务奖励下学习速度、姿态和安全策略
      |
      v
AMP（可选）：在任务目标之外约束动作风格，不负责修复基础环境错误
```

这四者不是四个可以随意叠加的奖励包：DreamWaQ 是策略与估计器结构，PACE 是仿真到现实的建模/校准链路，PPO 是优化算法，AMP 是可选的风格先验。

### 四个主题各自要学会什么

**DreamWaQ。** 论文把任务写成部分可观测决策过程：Actor 输入时间窗口内的本体观测，Critic 输入训练时可用的完整状态；CENet 同时估计机体速度和环境上下文，并重建下一时刻观测；AdaBoot 根据不同环境的回报波动调节估计速度的使用比例。学习重点是“为什么特权 Critic 能帮助部署端的本体 Actor”，而不是背网络层数。代码阅读顺序为 `model.py -> storage.py -> rsl_rl.py -> env_cfg.py`。

**中文入门解析。** 博客适合先建立“观测、动作、奖励、策略、仿真到现实”的直觉。阅读博客中的代码或公式时，要回到论文确认定义，再回到本项目的 observation/reward manager 检查实际维度和开关。它是学习辅助材料，不是实现的唯一依据。

**PACE。** PACE 的核心不是一个奖励函数，而是一条 sim-to-real 校准链路：用固定基座激励采集数据，识别执行器和系统参数，再把物理可解释的执行器模型、延迟、限位和能量项接入学习环境。论文强调用速度追踪、能量、碰撞和足端触地速度四类紧凑项完成 locomotion 目标；本项目只复用了其中与 A1/PACE 运行时相容的部分，不能声称已复现整套 PACE 实验。

**AMP。** AMP 把“任务要做什么”和“动作应该像什么”分开：判别器区分专家与策略产生的状态转移，得到 style reward；它不要求逐帧相位同步，也不自动修复错误的关节顺序、控制周期或仿真动力学。学习重点是数据契约、状态特征、判别器稳定性和任务奖励之间的权衡。

## 1. 系统概念：策略到底在学什么

### 1.1 强化学习闭环

机器人在时刻 `t` 获得观测 `o_t`，策略输出动作 `a_t`，仿真推进后返回奖励 `r_t` 和下一观测 `o_{t+1}`。PPO 通过一段 rollout 估计优势函数，再更新策略，使高回报动作的概率增加。

四足任务的奖励通常包含四类目标：

1. **任务目标**：跟踪线速度和角速度命令；
2. **稳定性**：保持身体高度、姿态和垂向速度；
3. **执行质量**：动作平滑、关节加速度小、功率不过大；
4. **安全约束**：避免关节软限位、身体撞地和明显滑移。

奖励只是优化信号，不是验收标准。机器人可能用低速、拖脚或偏载荷的方式获得正奖励，所以必须另写评估指标。

### 1.2 DreamWaQ 的信息分工

DreamWaQ 的关键是“训练时看得更多，部署时只使用可获得信息”：

- **Actor**：使用本体观测历史和 CENet 的估计结果；
- **CENet**：从历史本体观测估计机体速度及环境上下文；
- **Critic**：训练时可以读取真实速度、地形高度等 privileged information；
- **部署**：不依赖训练时的真实速度或地形真值。

案例配置使用 5 帧历史、单帧 45 维、历史输入 225 维，CENet 输出 3 维速度和 16 维上下文。这些是**案例配置**，不是 DreamWaQ 的通用常数。换项目时必须从 observation group 实际打印维度。

### 1.3 CENet 和 PPO 的梯度边界

普通 DreamWaQ 基线可以采用 PPO/CENet 联合更新，也可以通过 detach 或独立 optimizer 改成隔离更新。两者是不同实验，不能混称为“论文规定”。建议用以下方法检查：

1. 记录 CENet 参数的梯度范数；
2. 列出 PPO optimizer 和 CENet optimizer 的参数集合；
3. 检查集合交集是否符合设计；
4. 用一个固定 batch 做 backward，确认预期分支有梯度、禁止分支梯度为零。

AMP 分支采用独立判别器 optimizer，并将 style reward 和 anchor KL detach；普通 PPO/CENet 是否隔离则由具体配置决定。

## 2. 环境契约：先让数据和动作对得上

训练最难排查的错误，往往不是算法，而是坐标系、关节顺序、动作缩放或历史排列不一致。

### 2.1 必须固定的契约

在训练前写一份 `environment_contract.yaml`，至少包括：

```yaml
joint_order: [FL_hip, FL_thigh, FL_calf, FR_hip, ...]
action_scale: ...
control_dt: ...
physics_dt: ...
decimation: ...
observation_terms: ...
history_length: ...
body_frame_definition: ...
nominal_joint_pose: ...
```

动作顺序必须显式定义，不能依赖 actuator 内部排序。外部数据按腿分块、当前电机按关节类型分组时，必须做重排。

### 2.2 自动体检

在训练脚本启动阶段打印并断言：

- action、policy observation、critic observation 的 shape；
- 每个 observation term 的名称和维度；
- 关节名称到索引的映射；
- `physics_dt * decimation` 是否等于控制周期；
- action scale、关节软限位和默认姿态；
- 所有张量的 device、dtype 和 finite 状态。

案例中物理步长为 `0.002 s`、`decimation=10`，控制周期约 `0.02 s`。换运行时后不能凭记忆复用这些数字。

## 3. 最小可运行实验

### 3.1 先做 2-step 检查

启动一个环境，执行：

```text
env = make_env(task, num_envs=1)
obs = env.reset()
assert finite(obs)
for _ in range(2):
    obs, reward, done, info = env.step(zero_action)
    assert finite(obs, reward)
```

这里不验证策略能力，只验证 reset、step、动作维度和物理引擎没有立刻出错。

### 3.2 16/128 环境 smoke

用 16 或 128 个环境运行 1～2 个 PPO iteration，检查：

- rollout 长度正确；
- episode reset 正常；
- policy、value、CENet loss 为有限值；
- checkpoint 能保存并重新加载；
- 如果续训，optimizer、normalizer 和 CENet 状态确实恢复。

通过条件是“程序完整跑完并保存模型”，不是 reward 变高。

### 3.3 启动器的通用就绪协议

`READY` 字符串和 heartbeat 不是 Isaac Lab 标准，而是启动器应自行设计的协议。可靠启动器至少应有：

1. 就绪标志：环境、模型和渲染窗口全部初始化；
2. step 心跳：仿真步数持续增加；
3. 超时：超过固定时间没有就绪或心跳就退出并打印日志；
4. 所有者清理：只清理自己启动的进程树；
5. 状态查询：能区分“进程存在”和“仿真正在运行”。

## 4. 从平地基线开始

### 4.1 奖励配置

DreamWaQ 论文表格常见的 12 项奖励可以作为起点：

| 类别 | 项目 | 案例权重 | 说明 |
|---|---|---:|---|
| 任务 | 平面速度追踪 | `+1.0` | 线速度误差的指数奖励 |
| 任务 | yaw 速度追踪 | `+0.5` | 角速度误差的指数奖励 |
| 稳定 | 垂向速度 | `-2.0` | 抑制上下弹跳 |
| 稳定 | 横滚/俯仰角速度 | `-0.05` | 抑制快速晃动 |
| 稳定 | 身体朝向 | `-0.2` | 保持身体水平 |
| 执行 | 关节加速度 | `-2.5e-7` | 抑制高频动作 |
| 执行 | 关节功率 | `-2e-5` | 抑制能耗和大扭矩 |
| 稳定 | 身体高度 | `-1.0` | 案例目标约 `0.36 m` |
| 执行 | 足端离地高度 | `-0.01` | 弱离地高度项 |
| 执行 | 动作变化率 | `-0.01` | 抑制突变 |
| 执行 | 平滑性 | `-0.01` | 抑制不连续动作 |
| 执行 | 功率分布 | `-1e-5` | 避免功率集中 |

表中权重是**案例配置**，应以实际代码和 reward manager 输出为准。foot clearance 不是相位标签，也不是 foot slide 检测；它只能弱化低抬脚行为。

### 4.2 命令分布

先用小范围命令建立基线，例如：

```text
前进/后退：[-0.30, 0.65] m/s
横移：[-0.25, 0.25] m/s
yaw：[-0.60, 0.60] rad/s
```

随后按“前后 -> 横移 -> yaw -> 混合命令”逐项扩展。每次只改一个主要因素，并保留父模型做对照。

命令重采样周期与课程判据有关。案例从 `(4,7)s` 改成固定 `10s` 后，实际位移更容易反映命令方向，课程升级/降级更稳定；这不是普遍最佳值，换 episode 长度或课程阈值时需要重新测。

### 4.3 平地基线验收

固定 seed、固定命令、固定地形，记录：

- `mean_abs_velocity_error`、RMSE、bias；
- CENet 速度 MSE；
- episode length 和异常终止数；
- 关节限位危险区比例；
- 前后/左右足端载荷；
- 站宽 P05 和中心线交叉率。

至少测试零速、低速、中速、后退、横移和纯 yaw。单独报告 `base_vx_mean` 不够，因为“平均走了多快”不是“是否追上命令”。

## 5. PPO 训练控制：批量、归一化和续训

### 5.1 并行环境不是神奇常数

每次 PPO 更新的数据量近似为：

```text
batch_size = num_envs × horizon
```

增大 `num_envs` 通常提高吞吐和样本多样性，但增加显存和单步开销；增大 `horizon` 增加时间上下文，但会延迟更新。4096/6144 只是案例取值，不是必须配置。

### 5.2 RMS normalizer

Online RMS 让观测和目标维度处在较稳定的尺度。部署时必须加载训练得到的 normalizer 统计量；只加载网络权重而忘记 normalizer，会造成看似“同一个模型”却输出完全不同。

### 5.3 续训和重置 optimizer

- 同一任务、同一奖励、同一命令范围继续训练：通常保留 optimizer；
- 修改奖励、地形、命令范围或网络结构：建议重置 optimizer，或至少做保留/重置 A/B；
- 无论哪种选择，都要在实验记录中写明，并保存 optimizer state。

`model_编号`只表示保存时的迭代编号，不能单独表示训练时长或模型质量。

### 5.4 为什么损失不会一直变小

PPO 优化的是期望回报，不是让所有 loss 单调下降。课程等级、命令分布和奖励缩放变化时，loss 的绝对值也会变化。判断是否进步，应看同一固定评估条件下的行为指标趋势。

## 6. 逐因素扩展到混合地形

### 6.1 地形采样方式

公开实现通常把地形划分为多个独立地形块，让并行环境同时分布在不同块上；所有环境的 rollout 混合后更新同一个策略。不是一只机器人在一个 episode 内依次走平地、楼梯和斜坡。

案例混合地形包括正/反向楼梯、箱体障碍、随机粗糙地面和正/反向斜坡，比例由 terrain generator 配置。复用公开地形生成器的好处是减少自定义几何和碰撞错误。

### 6.2 课程学习和随机化的区别

- **随机化**：在同一训练阶段随机改变摩擦、质量、外力、地形或命令，使策略具备泛化性；
- **课程学习**：根据表现调整任务难度，使策略从容易任务逐步进入困难任务。

训练环境可以同时使用二者；Play/评估环境应固定或可控，否则无法比较两个模型。

### 6.3 课程升级/降级的设计

课程函数应明确：

```text
达到足够位移且未摔倒 -> 升级
实际位移明显不足或频繁失败 -> 降级
第一次 reset 跳过判断 -> 防止初始位置被误判
```

升级阈值必须和地形块尺寸、命令周期、episode 长度一致。案例直接从最高等级开始，出现保命式低速和蹲伏；改为从低等级开始后课程才逐步上升。

### 6.4 扩展顺序

推荐顺序：

1. 平地、小命令范围；
2. 平地、完整命令范围；
3. 低等级混合地形；
4. 课程升到中等级；
5. 增加并行环境和长训轮数；
6. 最后才加风格或模仿奖励。

每一步都要有父模型、唯一配置差异、短试验和固定评估。

## 7. 评估：把“看起来不好”变成数据

### 7.1 评估矩阵

不要只测一个平地前进命令。至少按以下维度分桶：

| 维度 | 建议分组 |
|---|---|
| 方向 | 前进、后退、左/右横移、左/右 yaw、混合命令 |
| 速度 | 零速、低速、中速、训练上限附近 |
| 地形 | 平地、楼梯、斜坡、箱体、随机粗糙 |
| 难度 | 低、中、高课程等级 |
| 随机性 | 至少 3 个 seed；正式报告给均值和标准差 |

案例曾使用 64 环境、600 steps、固定 seed 的平地评估作为快速回归；它适合发现退化，不足以证明完整地形能力。

### 7.2 指标定义和常见误读

- **速度误差**：报告绝对误差、RMSE 和 bias；`base_vx_mean` 只是平均速度。
- **CENet MSE**：估计速度与真实速度的均方误差；下降不保证策略一定变好。
- **足端载荷**：统计接触力的前/后和左/右分配。动态加速时载荷转移是正常现象，不能强行要求始终 `0.5/0.5`。
- **COM 代理指标**：案例中的 `com_to_support_center_body_xy` 实际是载荷加权中心相对全身质心的偏移，不是支撑多边形几何中心，也没有证明质心位于凸包内。四足接触不足或总载荷过小时该样本应标记为无效。
- **站宽 P05**：比平均站宽更能发现偶发严重内收。
- **中心线交叉率**：判断足端是否越过机体中心线，可发现“四脚排成一条线”。
- **joint violation**：进入软限位危险区的样本比例，必须记录阈值。
- **foot clearance**：足端高度指标，不等价于摆动相位或 foot slide。

### 7.3 评估脚本的工程检查

评估脚本在输出指标前应检查：

1. 所有张量 device 一致；
2. shape、dtype 正确；
3. 没有 NaN/Inf；
4. 接触力、质量和坐标系使用同一参考系；
5. reset 后的前若干步不计入稳定统计。

案例曾因质量张量在 CPU、质心张量在 GPU 而提前退出；这类问题应在指标计算前直接报出清晰错误。

## 8. 失败案例实验室

统一模板：**现象 -> 证据 -> 原因 -> 修复 -> 副作用 -> 下次怎么做**。

### 8.1 GUI 启动后反复 reset

- **证据**：窗口出现但 step 不增长，进程仍在反复初始化。
- **原因**：把“进程存在”误当成“仿真已就绪”，且没有统一管理进程树。
- **修复**：加入就绪标志、step heartbeat、超时和进程所有权。
- **副作用**：启动器更复杂，但能区分启动失败和策略行为异常。
- **经验**：先证明仿真稳定运行，再观察动作。

### 8.2 评估脚本没有结果

- **证据**：日志在 COM 指标前结束。
- **原因**：CPU/GPU 张量 device 不一致。
- **修复**：统一 device，并在入口处断言。
- **经验**：评估链路和训练链路一样需要 smoke test。

### 8.3 初始地形太难

- **证据**：初始等级 5 时速度低、身体下蹲、base contact 高；初始等级 0 时稳定性改善。
- **原因**：经验主要用于避免摔倒，策略没有足够平地样本学习速度任务。
- **修复**：从低等级开始，用课程逐步升级。
- **经验**：课程的起点要匹配当前策略能力。

### 8.4 命令切换过快

- **证据**：地形课程长期不上升，实际位移很小。
- **原因**：4～7 秒内反复换方向，位移相互抵消。
- **修复**：案例固定为 10 秒，并重新检查课程阈值。
- **副作用**：单个命令持续更久，转向响应可能变慢。
- **经验**：命令周期不是越短越好，必须与课程判据配套。

### 8.5 关节动作很大、频繁进软限位

- **证据**：某阶段 fixed eval 的危险区比例约 87%。
- **原因**：速度能力提升先于关节安全约束，策略发现了大动作解。
- **修复**：加入软限位缩放和越界惩罚，后续阶段约降至 1%～4%。
- **因果边界**：这是顺序实验，期间还改变了训练轮数和配置；不能写成严格 A/B 证明。要证明因果，需同父模型、同 seed、只改 joint limit 的短 A/B。
- **经验**：先测安全指标，再扩大速度和地形。

### 8.6 内八、站宽坍缩

- **证据**：GUI 中足端向中心线收拢，站宽 P05 变小，中心线交叉率上升。
- **原因**：原奖励未直接约束站宽，内收是低成本解。
- **修复**：先增加站宽/中心线评估，再做小权重髋关节 A/B。
- **副作用**：髋关节惩罚过大时动作僵硬、速度下降。
- **经验**：风格奖励必须小步增加，且与速度、能耗和限位一起验收。

### 8.7 后腿拖地或无命令抬脚

- **证据**：足端高度低，但单次画面不能说明接触相位。
- **可能原因**：弱 foot clearance、接触检测阈值、动作缩放、命令切换或步态自组织，而不一定是相位逻辑错误。
- **修复**：同时记录足端高度、足端速度、接触力和滑移速度；暂不凭视觉直接加入相位奖励。
- **经验**：先建立接触事件定义，再讨论相位奖励。

### 8.8 前进前倾、后退后倾

- **证据**：前后载荷和 COM 代理在特定命令下偏移。
- **原因**：动态载荷转移、姿态奖励、速度追踪和身体高度之间的权衡。
- **修复**：按命令方向和速度分桶，联合看载荷、COM 代理、姿态角和摔倒率。
- **经验**：不能把所有前后载荷变化都当成错误，也不能只看平均载荷。

## 9. AMP：可选的高级章节

AMP 不是四足任务的必需步骤。只有当基础 PPO/DreamWaQ 已经稳定，而任务仍需要明确的动作风格时，才考虑加入。

### 9.1 参考动作的数据契约

专家数据至少要固定：

```text
关节顺序、默认姿态、坐标系、采样频率、控制周期、动作缩放
joint_pos、joint_vel、foot_pos_body、base_ang_vel、接触定义
```

外部数据必须经过：

1. 关节重排和默认姿态重定向；
2. 统一采样频率；
3. 当前机器人正向运动学回放；
4. 足端穿地、中心线交叉、硬限位和有限值审查；
5. 生成带版本号和哈希的 manifest。

### 9.2 状态和判别器

案例最终使用 27 维 AMP state：`joint_pos(12) + foot_pos_body(12) + base_ang_vel(3)`。早期 39D/42D 试验不可与 27D 直接比较。判别器准确率接近 100% 往往意味着分布差异过大或判别器学会了数据域捷径，不是成功标准。

### 9.3 AMP 的安全实现

- 判别器使用独立 optimizer；
- style reward 进入 PPO 前 detach；
- anchor policy 固定参考策略，KL 项不向 CENet 反传；
- checkpoint 同时保存判别器、replay、anchor 和 manifest hash；
- 先做 1～2 轮 smoke，再做 20～50 轮 pilot；
- 速度误差、CENet MSE、站宽、joint violation 任一明显恶化就停止。

案例中旧外部 AMP 数据回放存在穿地和中心线交叉，未直接长训；重新生成的 MPC 数据通过物理审查，但 50 轮 AMP pilot 使速度下降约 18%、CENet MSE 增加约 132%，能力门槛未通过，因此没有继续长训。这是一个“数据质量合格但任务能力仍退化”的重要反例。

## 10. 实验记录模板

每次实验复制下面模板，保存为 `experiments/<experiment_id>.yaml`：

```yaml
experiment_id: B2_terrain_level0
hypothesis: "降低初始地形难度可以减少保命式低速"
parent_checkpoint: "logs/.../model_x.pt"
changed_variables:
  - "terrain.max_init_level: 5 -> 0"
unchanged_variables:
  - "seed: 42"
  - "command_ranges: ..."
  - "reward_weights: ..."
runtime:
  num_envs: 4096
  iterations: 100
  horizon: 32
  optimizer: "reset|resume"
evaluation:
  seeds: [0, 1, 2]
  commands: ["stand", "forward", "backward", "lateral", "yaw"]
  terrains: ["flat", "stairs", "slope", "rough"]
metrics:
  - "velocity_rmse"
  - "cenet_velocity_mse"
  - "joint_limit_violation"
  - "front_rear_load_ratio"
  - "stance_width_p05"
  - "centerline_cross_fraction"
decision: "pass_short_pilot|stop|allow_long_train"
reason: ""
```

实验名称要表达“唯一配置差异”，不要只写 `run500` 或 `model_2000`。

## 11. 故障排查决策树

```text
程序是否能 reset/step？
  否 -> 查导入、任务注册、USD、device、shape、checkpoint
  是
step 是否持续增加？
  否 -> 查启动器就绪协议、进程树、渲染/物理初始化
  是
指标是否为有限值？
  否 -> 查张量 device/dtype、normalizer、接触力和质量
  是
速度是否跟踪？
  否 -> 查命令分布、CENet MSE、动作缩放、奖励权重
  是
是否频繁摔倒或进限位？
  是 -> 降低课程难度，先做安全约束和短 A/B
  否
站宽/载荷/COM 是否异常？
  是 -> 先增加评估指标，再加入轻量风格或姿态约束
  否
允许进入长训和 GUI 验收
```

## 12. 案例实验摘要（仅用于教学）

以下结果来自一个具体案例，目的是演示“如何读实验”，不是通用最优配置。

| 实验代号 | 唯一变化 | 训练结果 | 教学结论 |
|---|---|---|---|
| B0 | 平地论文奖励 | 得到可运行基线 | 先建立可测量基线 |
| B1 | 初始混合地形等级 5 | 速度约 0.13 m/s，接触率高 | 起点过难会学成保命策略 |
| B2 | 初始等级 0 | 稳定性改善，速度仍不足 | 课程应从能力范围内开始 |
| B3 | 命令范围扩大 | 追踪误差和接触风险上升 | 范围扩大必须配套评估 |
| B4 | 命令周期固定 10 秒并长训 | 地形等级逐步上升 | 课程判据需要持续位移 |
| B5 | joint limit 约束 | 危险区比例由约 87% 降至约 1%～4% | 安全约束有效，但因果需 A/B |
| B6 | 轻量髋约束 | 前后载荷更接近，但速度有取舍 | 风格奖励会消耗任务能力 |
| B7 | AMP pilot | 判别器可训练，但速度下降、CENet MSE 上升 | AMP 不能只看判别器准确率 |

案例日志和模型均位于项目相对目录 `logs/rsl_rl/`；每个运行目录还应查看 `env.yaml`、`agent.yaml`、seed 和父模型记录。模型编号不是唯一实验标识。

### 12.1 固定评估的最终效果

统一条件：64 个评估环境、600 个控制步、固定 seed、平地、前向命令 `0.35 m/s`。这些数字是**案例观察**，用于展示如何比较模型，不能外推到所有速度和地形。

| 案例版本 | 平均前向速度 | 前/后载荷 | 身体高度 | 前向 COM 载荷代理 P95 | CENet MSE | 软限位危险区 | 读法 |
|---|---:|---:|---:|---:|---:|---:|---|
| B1：初始地形等级 5 | 0.130 m/s | 0.595/0.405 | 0.326 m | 0.088 m | 0.00101 | 0.016% | 速度低，表现像保命策略 |
| B2：初始地形等级 0 | 0.142 m/s | 0.577/0.423 | 0.320 m | 0.122 m | 0.00128 | 0.008% | 稳定性改善，但能力未成熟 |
| B4：固定命令周期长训 | 0.140 m/s | 0.536/0.464 | 0.398 m | 0.090 m | 0.00125 | 未记录 | 载荷更均衡，仍需扩大评估 |
| B5：无 joint limit 约束 | 0.263 m/s | 0.510/0.490 | 0.418 m | 0.140 m | 0.00165 | 87.34% | 速度较好，但结构风险不可接受 |
| B5：加入 joint limit | 0.237 m/s | 0.474/0.526 | 0.396 m | 0.122 m | 0.00124 | 1.42% | 安全性显著改善，速度有小幅取舍 |
| B6：轻量髋约束 | 0.203 m/s | 0.499/0.501 | 0.424 m | 0.104 m | 0.000834 | 1.64% | 载荷/CENet 较好，但速度回退 |
| B7：髋约束加大 | 0.228 m/s | 0.492/0.508 | 0.406 m | 0.129 m | 0.000971 | 3.88% | 最新版本，不是所有指标都最好 |

这张表体现了三个重要结论：

1. 速度最高的版本不一定安全；
2. 载荷最平衡的版本不一定速度最好；
3. 新增奖励带来的改善通常伴随代价，必须用多指标和父模型对照判断。

## 13. 复现清单

### 开始训练前

- [ ] 环境契约文件已生成；
- [ ] 任务、USD、关节顺序和动作缩放已打印；
- [ ] reset/step 2-step 检查通过；
- [ ] 16/128 环境 smoke 通过；
- [ ] 父 checkpoint、seed、optimizer 策略已记录；
- [ ] 固定评估脚本可以输出全部指标。

### 短试验后

- [ ] 速度误差没有超过基线门槛；
- [ ] CENet MSE 没有明显恶化；
- [ ] 没有新的摔倒和接触异常；
- [ ] joint violation、站宽和中心线交叉率可接受；
- [ ] 每个新增奖励的副作用已经记录。

### 进入长训前

- [ ] 唯一配置差异已确认；
- [ ] 至少一个父模型对照已保留；
- [ ] 多方向、多速度评估已完成；
- [ ] 课程升级/降级趋势合理；
- [ ] 训练日志、配置、checkpoint 和评估 JSON 已归档。

### 进入 GUI/部署前

- [ ] 固定评估通过；
- [ ] GUI 就绪标志和 heartbeat 正常；
- [ ] 前进、后退、横移、yaw 和混合命令均已观察；
- [ ] 关节限位、扭矩峰值、足端拖地和站宽没有异常；
- [ ] 明确记录“该模型仍未验证”的地形和速度范围。

## 14. 最终经验

1. 强化学习项目首先是实验设计问题，其次才是网络和奖励问题。
2. 每次只改一个主要变量，才能知道为什么变好或变坏。
3. 训练 reward、PPO loss、CENet MSE、GUI 观感都只是证据的一部分，不能单独作为结论。
4. 任何本体动作异常，都应转化为速度、接触、载荷、COM 代理、站宽或关节限位指标。
5. 先建立低难度、可复现的基线，再引入速度、地形和风格复杂度。
6. 安全约束要先测量后加入；权重过大同样会破坏任务能力。
7. AMP 是可选的高级工具，不是修复基础 PPO 问题的快捷方式。
8. 一个好的训练系统，必须让后来者能回答：改了什么、为什么改、结果怎样、代价是什么、下一步如何回退。

## 15. 参考资料和项目内入口

- DreamWaQ 论文：<https://arxiv.org/abs/2301.10602>
- DreamWaQ 社区实现：<https://github.com/Manaro-Alpha/DreamWaQ>
- AMP for hardware 社区实现：<https://github.com/escontra/AMP_for_hardware>
- 训练入口：`gogo-learn/training/train.py`
- 固定评估：`gogo-learn/training/evaluate_dreamwaq_locomotion.py`
- 混合地形配置：`gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_mixed_terrain_env_cfg.py`
- DreamWaQ 模型：`gogo-learn/gogo_learn/dreamwaq/model.py`
- DreamWaQ PPO：`gogo-learn/gogo_learn/dreamwaq/rsl_rl.py`
- AMP PPO：`gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`
- AMP 数据审查：`outputs/amp_reviews/`

### 按主题查代码

#### DreamWaQ

- 网络结构、历史观测和 Actor/Critic 输入：`gogo-learn/gogo_learn/dreamwaq/model.py`
- PPO、CENet 辅助损失和 AdaBoot 训练路径：`gogo-learn/gogo_learn/dreamwaq/rsl_rl.py`
- 下一观测存储：`gogo-learn/gogo_learn/dreamwaq/storage.py`
- 任务观测/奖励配置：`gogo-learn/isaaclab_ext/a1_locomotion/pace_dreamwaq_env_cfg.py`
- 配置审计和 smoke：`gogo-learn/training/audit_dreamwaq_config.py`、`gogo-learn/training/smoke_dreamwaq.py`

#### PACE

- PACE actuator 和拟合参数入口：`gogo-learn/isaaclab_ext/a1_locomotion/pace_actuator_cfg.py`
- manifest 驱动的 actuator 加载：`gogo-learn/isaaclab_ext/a1_locomotion/pace_manifest_actuator_cfg.py`
- 延迟、增益和执行器行为：`gogo-learn/isaaclab_ext/a1_locomotion/actuators/servo.py`
- 能量、功率分布、碰撞和触地相关项：`gogo-learn/isaaclab_ext/a1_locomotion/env_cfg.py`、`mdp.py`
- 运行时参数审计：`gogo-learn/training/audit_dreamwaq_runtime.py`

#### AMP

- 数据格式、关节重定向、重采样和 27D 状态：`gogo-learn/gogo_learn/dreamwaq/amp_motion.py`
- 判别器、replay、style reward 和门控：`gogo-learn/gogo_learn/dreamwaq/amp_style.py`
- 独立 discriminator optimizer、anchor KL 和 checkpoint：`gogo-learn/gogo_learn/dreamwaq/amp_rsl_rl.py`
- 旧数据转换：`gogo-learn/training/convert_a1_amp_motions.py`
- MPC 专家数据转换：`gogo-learn/training/convert_mpc_amp_experts.py`
- 当前 A1/PACE 物理回放审查：`gogo-learn/training/replay_a1_amp_motions.py`
- AMP 相关单元测试：`gogo-learn/tests/test_amp_motion_dataset.py`、`test_amp_motion_replay_metrics.py`、`test_dreamwaq_amp.py`、`test_dreamwaq_amp_cfg.py`

#### 运行、训练和评估

- 训练入口：`gogo-learn/training/train.py`
- DreamWaQ 固定评估：`gogo-learn/training/evaluate_dreamwaq_locomotion.py`
- GUI/训练进程管理：`gogo-learn/runtime_control.ps1`
- 站宽、载荷和 COM 代理指标：`gogo-learn/gogo_learn/dreamwaq/evaluation_metrics.py`

### 外部资料的使用边界

- DreamWaQ 论文是模型结构、CENet、AdaBoot 和论文奖励的主要依据；
- 中文博客适合入门，但不替代论文、代码和实验记录；
- PACE 论文/文档是 actuator 建模、系统辨识和 sim-to-real 的依据，不等于“加入一个 PACE 类就自动解决现实差距”；
- AMP 论文说明风格先验的原理，但 AMP 能否改善某个具体四足策略，必须由当前机器人的数据回放和能力门槛决定；
- 社区实现可能与论文版本、Isaac Lab 版本和本项目配置不同，引用时要注明来源和版本。

这份教程的重点不是复述某次训练的所有日志，而是把日志转化为可以迁移的判断方法。实习生按照第 3、4、6、7、13 节执行，就能从一个最小 smoke 开始，逐步建立自己的实验、评估和排错能力。
