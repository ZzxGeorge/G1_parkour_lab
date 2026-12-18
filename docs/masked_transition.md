# 统一 PPO 的距离切换和奖励

阶段 3 高程图 PPO 与阶段 5 深度图 PPO 共用 [Masked Transition 环境](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_ppo_cfg.py) 和[状态切换逻辑](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_utils.py)。阶段 4 也复用环境，优化目标为教师动作模仿。各阶段命令见[训练指南](training_pipeline.md)。

## 分组与参考对齐

阶段 3 至 5 默认使用 `loco_env_fraction = 0.50`，纯 Loco 和 Transition 各占 50%。纯 Loco 组沿用 OmniLoco 的指令范围，每 10 秒重采样，静止指令概率为 0.30。Transition 从接近箱子到到达目标始终使用 `[1, 0, 0]`。训练和回放均可用 `--loco_env_fraction` 覆盖比例。回放若读取了旧的环境配置，可显式传入 `--loco_env_fraction 0.50`。

设 `s = dot(pelvis - box_center, forward) + box_thickness / 2`。箱体前侧面为零，前方为负，沿穿越方向为正。入口和出口由 [TransitionMotion](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_motion.py) 从所选 NPZ 计算。运行 `python scripts/tools/inspect_masked_transition.py` 可检查当前数据。

| 位置 | Clip 02 依据 | s | 切换结果 |
| --- | --- | ---: | --- |
| 箱前 | 363 帧、60 Hz 的完整片段进度 12%，即 0.726 秒 | −0.987830 m | 进入 climb，启动参考时钟 |
| 箱后 | 最后一帧，6.033333 秒 | +1.226418 m | 切回 loco |
| 目标 | 从末帧沿前进方向再走 2 m | +3.226418 m | 到达且满足落地条件时结束回合 |

Transition 的掩码按 `loco → climb → loco` 单向切换。进入 climb 前参考停在 12%，进入后参考随控制时间前进。若从动作中段重置，则从采样时刻继续。参考播完后保持末帧直到跨过空间出口或触发终止条件。纯 Loco 环境始终使用 loco 掩码。阶段、目标和参考数据供环境及特权 critic 使用，部署 actor 只接收自身的策略观测。

## 重置

以下是 Transition **组内**的抽样概率，取自 `G1MaskedTransitionPpoEnvCfg`。配置顺序与 `reset_stage_weights` 一致。

| 阶段 | 概率 | 初始化范围 |
| --- | ---: | --- |
| 接近 | 40% | 入口前再退 0.5 到 1.5 m，默认站姿 |
| 翻越 | 40% | 采样动作进度 12% 到 90%，恢复参考姿态和速度 |
| 离开 | 20% | 出口后 0.05 到 0.65 m，默认站姿 |
| 接近目标 | 0% | 预留目标前 0.45 到 0.9 m 的重置方式 |

箱体水平位置扰动为 ±0.1 m，偏航扰动为 ±0.05 rad，站立重置横向扰动为 ±0.04 m。箱体、参考和目标共用同一个坐标变换。Play 默认关闭重置扰动，让 Transition 从箱前开始。纯 Loco 的重置沿用行走环境。

## 奖励与终止

loco 掩码使用行走奖励，`loco_stand_still` 权重为 −1.0。在[深度 PPO 配置](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_depth_ppo_cfg.py)中，`loco_flat_orientation_l2` 和 `loco_ang_vel_xy_l2` 分别为 −5.0、−0.2。单独针对 torso 的两项奖励当前未启用。

| climb 跟踪项 | 权重 | 标准差 |
| --- | ---: | ---: |
| 骨盆位置 | 1 | 0.3 m |
| 骨盆姿态 | 1 | 0.4 rad |
| 关节位置 | 1 | 0.3 rad |
| 关键刚体位置 | 1 | 0.3 m |
| 关键刚体姿态 | 0.5 | 0.4 rad |
| 骨盆线速度 | 0.5 | 1 m/s |

climb 还保留动作变化率和关节限位惩罚。整个 Transition 过程有 `0.5 × exp(-距离 / 2)` 接近奖励、一次性到达奖励 +10 和失败惩罚 −5。成功与失败两项在函数内除以控制步长，抵消奖励管理器的时间积分。

成功要求已离开 climb、距目标小于 0.3 m、根部接近正常站高且基本直立、有足部支撑，并通过关节速度和非法接触检查。成功即结束回合。普通回合上限为 20 秒，climb 最长 10 秒。loco 掩码检查非法身体接触，Transition 另检查跌倒、关节超速和横向越界。阶段 5 的[动作保持约束](action_keep.md)作用于训练损失。
