# Stage 3A · 自然行走与 Climb58 上下台衔接

## 使用方法

在训练服务器仓库根目录、已激活的 Isaac Lab 环境中执行。选择已训练的 Composable Stage 2 学生单文件，首次预算 3000 轮，包含 300 轮 Critic 预热。预热期间只更新 Critic，冻结 Actor 和探索标准差，仍按标准差 0.10 随机采样动作，不累计课程晋级窗口。续训沿用检查点中保存的预热总轮数和已完成轮数。

```bash
TASK=Instinct-Composable-Transition-PPO-995D-G1-v0
read -r -p 'Stage 2 学生 model_N.pt 路径 > ' STUDENT
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --init_checkpoint "$STUDENT" --max_iterations 3000
```

也可设置 `STAGE3_STUDENT_CHECKPOINT` 并省略 `--init_checkpoint`。不需要两位教师的权重、AMP 数据或旧的 YAML。默认写入 `logs/instinct_rl/g1_composable_transition_ppo_995d/` 下的独立运行目录，每 250 轮保存，并保留最后一轮。

续训时指定 Stage 3A 文件，以下命令追加 1000 轮。加载原始冻结学生、当前 Actor/Critic、两套归一化统计、探索参数、优化器、预热进度、两个课程窗口及选模记录。按恢复的等级重新开始物理回合。

```bash
TASK=Instinct-Composable-Transition-PPO-995D-G1-v0
read -r -p 'Stage 3A model_N.pt 的绝对路径 > ' MODEL
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$MODEL")" \
  --checkpoint "$(basename "$MODEL")" --max_iterations 1000
```

在有 MuJoCo 的环境中单独回放。`--checkpoint` 接受文件或运行目录，省略则显示 Stage 2 / 3A 菜单。运行目录默认取编号最大的 `model_N.pt`，选模权重需直接指定 `best_natural.pt`。

```bash
read -r -p '希望回放的 Stage 3A 权重路径 > ' MODEL
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" --spawn platform --speed 0.8
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" --spawn ground --speed 0.8
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" --spawn platform \
  --headless --warmup 0.5 --command 0.8 0 0 --seconds 6
```

先按 T 在台面起步，按住 W 看减速、出边、落地后续走。再按 G 回到地面，按住 W 上台，分别试续走、空格停车、Q/E 转向后沿侧边下台。WASD 平移，L 调速，P 暂停，R 复位。先测 0.8 m/s，再覆盖 0.4–1.2 m/s。回放只用当前 Actor 和 policy RMS，全程手动换令。重复相同初态与指令仅用于复现。

## 训练实现

- 复用 Stage 2 的真实 527 点扫描、当前 3 维指令、逐项排列的五帧本体与实发动作。Actor 为 995 → 256 → 128 → 128 → 29，ELU，50 Hz，标称 PD 和单位动作缩放。Critic 用 623 维单帧加 16 维训练信息，包括基座速度、边缘位置与朝向、足部载荷、阶段、任务组和剩余时间。换令不清历史。
- 固定 20% 行走保持、35% 上台、45% 下台。3 × 3 m，原片台高约 0.585843 m。行走保持按 50/25/25 抽平地、台面内部、临边。台面指令按实际朝向和可行空间投影，临边无向外速度。技能组不沿用 0.55 m 截断，走近时保持前进意图。
- 上下台独立抽 natural / near / ref，三级比例为 50/25/25、70/15/15、85/5/10。自然起步先站 0.3–0.6 s。仅 ref 在复位时写入原动作或镜像的 44.4 / 250 源帧。每方向收齐 256 个当前等级、已结束的自然回合，按完整成功率 40% 和 65% 升级。预热期间不推进。可在首次训练命令后附加 `env.transition.fixed_levels=[0,0]` 固定等级，−1 表示自动。
- 准备区始于上台前 1.10 m、下台前 0.85 m。对原动作和镜像共 146 个候选进行局部软匹配。距离、速度、姿态、踝位置、足速、支撑误差权重为 0.20/0.15/0.15/0.25/0.10/0.15。`S = Σ softmax(−D/0.2) exp(−D)`。入区时建一次基准，只计历史最好值的增量。`env.entry_match_enabled=false` 可关闭。匹配分不参与判定、动作下发或复位。
- 每步在自动复位前推进一次事件。足底碰撞球和竖直载荷区分地面、台面和墙。手膝用每个碰撞网格 26 个方向极值点及接触力近似判面。骨盆或躯干历史接触力达 30 N 计跌倒。下台需有上层支撑并受控越过指定出口，越边速度上限 1.65 m/s，连续腾空超过 0.34 s 不计恢复。
- 恢复要求直立、辅助支撑卸载、目标面有效承重。允许连续 3 拍双支撑，或两脚先后踏到目标面且连续 8 拍有支撑。下一拍才换令。上台后继续走、停、左转、右转概率为 50/25/12.5/12.5%，下台后保持前进。行走、上台、下台期限分别为 8/10/9 s，恢复后保证走停 1.2 s 或转向 1.8 s。
- 完整成功要求无跌倒或错误出边，最后 0.5 s 至少半数采样仍有直立承重，无需持续双支撑。前进均速达到目标一半且恢复后前移，停车平均水平速率 ≤ 0.2 m/s，转向累计同向 ≥ 60°，另记 90°。末拍失败优先。速度上限、腾空和承重窗口是首版判定参数，需结合实训观察。

## 回报与优化

| 类别 | 首轮配置 |
|---|---|
| 连续项，每秒 | 线速度 1.0、偏航速度 0.5，误差高斯核宽度 0.5。走近按有效前进和朝向门控，准备区渐降至 20%，核心段 0，恢复后 0.4 s 加回。准备和核心段时间成本 −0.15 |
| 正则，每秒 | 动作变化平方和 −0.01，关节超限 −2，关节功率范数 −0.0005 |
| 有界增量 | 接近 +1，软匹配 +1.5，上台骨盆抬升 +1.5 |
| 一次性事件 | 上台首次有效触顶 +0.5，首足承重 +1。下台越边 +0.25，首足落地 +0.75。共同恢复 +3，完整成功 +4，跌倒或错误出边 −5 |

连续项按 0.02 s 积分，净回报除以 dt 交给 RewardManager，管理器乘回 dt。事件不重复发放。两个动作保持列互斥，可靠行走权重 1，可信参考起步片段 0.25。自然接近、准备调步、恢复和失败时关闭约束。可追加 `agent.algorithm.action_keep_coef=0.0` 关闭。

冻结初始学生副本与 policy RMS。预热学习率 1e−4，之后固定 3e−5，2048 × 24，3 epochs × 4 mini-batches，clip 0.15，γ 0.99，λ 0.95，梯度上限 1，熵系数 0.0005，探索标准差初始 0.10、下限 0.03。

## TensorBoard 判读

预热和联合 PPO 阶段均记录两条 Critic 曲线。建议对照 `Train/critic_warmup_remaining` 查看预热末期的趋势。

- `Critic/explained_variance` 在更新前用整轮采样计算 `1 − Var(GAE 回报目标 − 采样时价值预测) / Var(GAE 回报目标)`。接近 1 表示解释了大部分回报波动，负数表示残差方差超过目标方差。目标方差 ≤ 1e−8 时记 0。
- `Critic/value_loss` 与 `Loss/value_loss` 使用同一优化损失。预热时为均方误差，联合 PPO 时启用价值裁剪。预热末期若解释方差仍明显上升且损失持续下降，可考虑延长。若解释方差长期为负，先检查奖励尺度和价值估计。

| 观察点 | 标签 |
|---|---|
| 主结果 | `Transition/{up,down}/last_window_success`、`window_attempts`、`windows`、`level`。首个完整窗口前 0 不代表已测成功率 |
| 分解失败 | `Transition/{up,down}/{natural,near,ref}/{attempts,reach_rate,recovery_rate,success_rate,fall_rate,wrong_edge_rate,timeout_rate,tracking_miss_rate}`。当轮无完成回合时只记尝试数 |
| 进入与恢复 | `Transition/{up,down}/natural_entry/` 的入口速度和左右支撑。`Transition/up/natural/touch_without_recovery_rate`、`Transition/down/natural/` 下的 `refusal_rate`、`crossed_without_recovery_rate`、`landing_to_load_s` |
| 保持能力 | `Transition/loco/ground/error_xy`、`Transition/loco/edge/unexpected_exit_rate`、`Transition/post/{walk,stop,left,right}/success_rate`、转向的 `yaw_deg` 与 `turn_90_rate` |
| 更新与选模 | `Train/critic_warmup_remaining`、`Transition/reward/*` 每步贡献、`Loss/action_keep`、`Transition/keep/{walk_loss,ref_loss}`、`Transition/selection/{natural_min,best_min,flat_error}` |

两个方向都有新窗口后，用自然完整成功率较低的一项选模。该值超过历史最佳且平地误差未超过首对窗口基准 0.10 m/s 时，保存更新前的 `best_natural.pt`。两方向最低分仍为零时可能只有周期存档。训练含探索噪声，MuJoCo 确定性效果单独记录。

## 修改范围与 CPU 验证

- `source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1/` 新增 `composable_transition_cfg.py`、`agents/instinct_rl_composable_transition_cfg.py`，在 `__init__.py` 注册独立任务。
- `source/instinct_rl/instinct_rl/` 新增 `composable_parkour/transition_{sampling,match,stage3,metrics}.py`、`algorithms/composable_transition_ppo.py`。扩展 `algorithms/__init__.py`、`utils/student_checkpoint.py`、`runners/on_policy_runner.py`。原路线继续走原校验和存盘路径。
- `scripts/instinct_rl/train.py` 更新参数说明。`scripts/sim2sim/play_height_995.py`、`policy.py` 识别两种 995D 权重。
- `scripts/tests/` 新增 `test_transition_{env,match,stage3,metrics,ppo}.py`，更新 `test_sim2sim_height_995.py` 菜单检查。

10 项新增 CPU 测试、2 项回放控制检查和 30 项已有 PPO 回归测试通过。使用真实 Climb58 缓存、模拟环境接口与合成权重，覆盖 160 行复位和指令、坐标匹配、一次性事件、恢复换令、独立晋级、权重迁移、预热中及预热后续训、选模及回放动作一致性。`scripts/check_repo.py` 检查通过，共 41 个任务注册。未启动 Isaac Sim、正式训练或真实模型 MuJoCo 效果验证。
