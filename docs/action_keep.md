# 深度 PPO 的 DAgger 动作保持约束

阶段 5 使用 [ActionKeepPPO](../source/instinct_rl/instinct_rl/algorithms/action_keep_ppo.py)。它让 PPO 在翻越时参考阶段 4 的动作，行走时保持自由探索。训练启动和续训命令见[五阶段训练指南](training_pipeline.md)。

## 初始化和预热

1. `--init_checkpoint` 加载深度 DAgger 的 actor、CNN 和策略归一化统计。critic、优化器和探索标准差重新初始化。
2. [Runner](../source/instinct_rl/instinct_rl/runners/on_policy_runner.py)保存初始化策略及归一化器的冻结副本。参考动作由这份副本在 PPO 当前访问的状态上推理得到。
3. [CriticWarmupPPO](../source/instinct_rl/instinct_rl/algorithms/critic_warmup_ppo.py) 默认先预热 500 轮。冻结 actor、CNN、探索标准差和策略归一化统计，以 `1e-4` 学习率拟合 critic。预热期间跳过参考推理和动作保持更新。
4. 预热完成后保留 critic，恢复完整 PPO 和 KL 自适应学习率，初始学习率为 `1e-5`。策略归一化统计继续冻结。

## 计算方法

PPO 和冻结参考使用相同的原始本体、深度图及历史观测。采样时只为 climb 状态计算冻结参考动作，保存动作目标和阶段权重，更新时与 PPO 样本同步打乱。比较的是施加 PD 目标变换前、未采样噪声的 29 维动作均值。

```text
mse = mean_over_joints((mu_ppo - mu_dagger)^2)
weight = early_weight + action_keep_late_weight * late_weight
loss_keep = mean_over_full_minibatch(weight * mse)
loss = loss_ppo + action_keep_coef * loss_keep
```

分母包含整个 minibatch，因此翻越样本占比会改变约束的实际强度。两类环境中属于 loco 的样本权重均为零。actor 和 CNN 的参数由所有样本共享，翻越更新仍可能间接影响行走。该项不参与 critic 的回报计算。

## 分段和调参

[阶段权重](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_utils.py)由 climb 掩码及跟踪奖励使用的参考时间计算。`action_keep` 观测组只传给训练算法，部署时无需提供。

```text
split_time = action_keep_split_fraction * motion.duration
late = clamp((reference_time - split_time) / action_keep_blend_s + 0.5, 0, 1)
early_weight = climb_mask * (1 - late)
late_weight = climb_mask * late
```

[环境配置](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/masked_transition_depth_ppo_cfg.py)默认按完整动作时长的 80% 分段。Clip 02 的分界为 4.84 秒，过渡宽度为 0.2 秒。宽度为零时直接切换。前后段等权时，分界仅影响分段统计。一旦离开 climb，两项权重均变为零。

| [算法参数](../source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/agents/instinct_rl_masked_transition_depth_ppo_cfg.py) | 默认值 | 控制内容 |
| --- | ---: | --- |
| `action_keep_coef` | 1.0 | 新训练的全局约束系数，设为零可关闭 |
| `action_keep_late_weight` | 1.0 | 后段相对前段的系数 |
| `action_keep_late_weight_on_resume` | 1.0 | 续训加载 checkpoint 后覆盖后段系数，设为 `None` 可沿用存档 |

新 checkpoint 中的 `action_keep_reference` 保存冻结参考、归一化器和系数。正常续训直接恢复它。覆盖后段系数不会打开全局系数为零的约束。分界进度和过渡宽度由本次运行的环境配置决定。

## 如何判断效果

同时检查 `action_keep_early_fraction`、`action_keep_late_fraction` 和对应的动作均值误差。阶段内无样本时误差可能显示为零。结合 `ActionKeep/early_root_error_m`、`ActionKeep/late_root_error_m`、分段关节 RMSE、行走稳定性及成功率判断姿态和根节点跟踪。环境统计在 step 后采集，自动重置时可能包含下一回合的初始状态。

[CPU 测试](../scripts/tests/test_action_keep_ppo.py)覆盖权重、梯度、预热、冻结参考及恢复。实际动作质量还需在 Play 中对照参考骨架检查。
