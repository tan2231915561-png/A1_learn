# AMP 系数 A/B 实验报告

## 实验目的

验证按参考 IsaacGym 语义加入 running normalizer 后，AMP reward coefficient 从 `0.5` 提高到 `1.0` 是否能改善策略的专家风格和运动能力。

## 固定条件

- 起点：同一 checkpoint `model_17643.pt`
- 随机种子：`42`
- 训练环境：`4096`
- 训练轮数：`100`
- 保存间隔：`100`
- 训练命令：`vx=0.35, vy=0, yaw=0`
- 地形生成 difficulty：`0.0～0.0`
- 评估环境：`100` 个标称环境、`600` 步、`12` 秒
- 评估任务：`Gogo-A1-PACE-DreamWaQ-AMP-Play-v0`
- 评估动力学：标称动力学，关闭执行器增益随机化
- 两组均重置 AMP normalizer，并使用相同的代码版本

说明：训练阶段仍保留原任务的课程等级更新，因此日志中的
`Curriculum/terrain_levels` 会随表现变化；本实验固定的是地形生成器的
difficulty 参数，而不是禁止课程换行。两组使用完全相同的课程过程，故系数
A/B 仍是配对比较。最终 Play 评估关闭了课程，只在 difficulty `0.0` 的标称
环境中比较。

## 训练侧结果

| 指标 | AMP 系数 0.5 | AMP 系数 1.0 | 解释 |
|---|---:|---:|---|
| 最终 AMP reward | 0.00409 | 0.00852 | 近似按系数翻倍 |
| 最近窗口 policy accuracy | 约 99.3% | 约 99.9% | 没有向 50% 靠近 |
| 最近窗口 expert accuracy | 约 99.9% | 100% | 判别器容易识别专家 |
| 最终 policy logit | -0.541 | -0.522 | 1.0 略有靠近，但仍明显为负 |
| 最终 expert logit | 0.537 | 0.519 | 两组都接近正类目标 |
| 最终 reward 标准差 | 0.00171 | 0.00309 | 1.0 只放大信号幅度 |
| 最终动作噪声标准差 | 0.42 | 未见塌缩 | 无 NaN/Inf |

两组 checkpoint 均通过 `audit_amp_checkpoint.py`：模型、PPO optimizer、CENet optimizer、AMP 状态、normalizer 和地形状态全部有限，optimizer 分组及 manifest hash 正确。

## 固定条件评估结果

| 指标 | AMP 系数 0.5 | AMP 系数 1.0 | 结论 |
|---|---:|---:|---|
| 平均前向速度 | 0.2331 m/s | 0.2010 m/s | 0.5 更好 |
| 前向速度目标 | 0.35 m/s | 0.35 m/s | 两组相同 |
| CENet 速度 MSE | 0.000358 | 0.000294 | 1.0 略好 |
| 前腿载荷比例 | 48.83% | 47.11% | 1.0 后腿偏载更明显 |
| 后腿载荷比例 | 51.17% | 52.89% | 1.0 更偏后腿 |
| 前足站宽 P05 | 0.2089 m | 0.2230 m | 1.0 略宽 |
| 后足站宽 P05 | 0.2210 m | 0.2152 m | 1.0 略窄 |
| 质心到支撑中心均值 | (0.0053,-0.0006) m | (0.0060,-0.0003) m | 基本相当 |
| 横向绝对漂移 | 0.1866 m | 0.1915 m | 1.0 略差 |
| base roll 平均绝对值 | 0.0701 rad | 0.0387 rad | 1.0 较好 |
| base pitch 平均绝对值 | 0.0581 rad | 0.0575 rad | 基本相当 |
| 首次终止环境数 | 1/100 | 2/100 | 1.0 略差 |
| 足端越中线率 | 0.013% | 0.082% | 1.0 略差 |

详细原始结果：

- A 组日志：[train_20260907_135828.out.log](train_20260907_135828.out.log)
- A 组模型：[model_17742.pt](../../logs/rsl_rl/gogo_a1_pace_dreamwaq_amp_continuation_v0/2026-09-07_13-58-38_amp_coef05_fixed_d0_from17643_100it/model_17742.pt)
- A 组评估：[amp_coef05_eval.json](amp_coef05_eval.json)
- B 组日志：[train_20260907_140811.out.log](train_20260907_140811.out.log)
- B 组模型：[model_17742.pt](../../logs/rsl_rl/gogo_a1_pace_dreamwaq_amp_continuation_v0/2026-09-07_14-08-25_amp_coef10_fixed_d0_from17643_100it/model_17742.pt)
- B 组评估：[amp_coef10_eval.json](amp_coef10_eval.json)

## 结论

1. running normalizer 修正是有效的：相较旧固定专家统计量，AMP reward 从约 `0.0012` 提升到 `0.004～0.008`，policy logit 也从约 `-0.89` 移到 `-0.5` 附近。
2. 仅把 AMP 系数从 `0.5` 提到 `1.0` 没有解决分布差异；判别准确率仍接近 `100%`。
3. `1.0` 主要放大了 AMP 信号，同时牺牲了一部分前向速度和生存性，不应直接作为默认配置。
4. 当前首要问题仍是专家/策略 transition 分布不匹配，而不是 AMP 系数不够大。专家数据主要来自平地 MPC，训练策略包含地形和不同动力学扰动，判别器可以利用这些差异。

## 决策

- 默认 AMP 系数保持 `0.5`。
- 保留 running normalizer 和新增诊断指标。
- 暂不启动新的长训，也不把准确率 50% 作为硬约束。
- 下一步应在同一平地、同一动力学下做专家/策略 transition 分布审计；之后再决定是否加入更丰富的专家轨迹或采用分地形的 AMP 训练策略。
