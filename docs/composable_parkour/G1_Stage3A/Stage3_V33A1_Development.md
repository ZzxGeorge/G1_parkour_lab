# Stage 3 V3.3-A.1 直行航向稳定性

2026-12-29 · 基于 V3.2.1 完整 checkpoint 微调，新增训练任务与无障碍平地开环评测。

本轮希望减小持续直行时的单向漂移，同时保持上下台和复合指令能力。训练只增加直行时的累计偏航惩罚，并调整 Ground 回合开头的指令分布。部署沿用 995D 观测、五帧历史、原始 Actor、RMS、动作缩放及 PD。没有加入航向观测、对称性损失、镜像样本、航向控制器或翻越进度奖励。

## 1. 训练配置和迁移

| 项目 | 默认值或处理 |
|---|---|
| Gym 任务 | `Instinct-Composable-Stage3-V33A1-PPO-995D-G1-v0` |
| 目录 | `logs/instinct_rl/g1_composable_stage3_v33a1_ppo_995d/` |
| LOCO / UP / DOWN | 40% / 30% / 30%，推荐单卡 2048 环境 |
| 学习率 | 固定 `1e-5`，保留 Adam 动量 |
| Critic warmup | 0，首轮即更新策略 |
| 首训轮数 / 定期保存 | 1000 / 100 |
| 首次迁移 | `--finetune_from_v321`，要求完整 V3.2.1 存档且成功动作池已冻结、非空 |
| 同版续训 | `--resume` 读取标记 `stage3_v33a1_version=1` 的完整存档，恢复本版参数和轮数 |

迁移保留 Actor、Critic、优化器、归一化统计、冻结的 Stage 2 和 Fusion 教师、AMP 判别器及其优化器、成功动作池、课程等级及有效步态基线。记录源路径和迭代号。新实验从 0 计轮，清空晋级窗口、历史最佳值及仿真中的在途回合。若源存档使用旧字段 `yaw_atom_probability`，按单侧概率乘二还原总满幅概率。继续使用原有 CORE 三维指令、圆弧接近、Replay 增强、Walk/Skill BC、AMP、动作跟踪、地形和物理恢复逻辑。同版续训无需再次提供源权重，仍需相同的 Fusion 动作数据。

## 2. 直行奖励

对每个有效的控制间隔，使用实际世界系骨盆航向 `heading_w`。每个窗口独立结算。设控制间隔为 $dt$，$n_T=\mathrm{round}(T/dt)$，新增的单步回报为

$$
\Delta_T=\mathrm{atan2}(\sin(\psi_t-\psi_{t-n_T}),\cos(\psi_t-\psi_{t-n_T})),\qquad
r_t=-dt\sum_T I_T\,w_T\left[1-\exp\left(-(\Delta_T/\sigma_T)^2\right)\right].
$$

| `env.v3.drift` 下的字段 | 默认值 | 含义 |
|---|---|---|
| `enabled` | `true` | 关闭时保留诊断 |
| `windows_s` | `[1.0,2.0]` | 50 Hz 下分别需要连续 50 和 100 次有效动作 |
| `sigma_deg` | `[5.0,8.0]` | 建立缓冲区时转为弧度 |
| `weights` | `[0.25,0.25]` | 单位时间的惩罚权重 |
| `min_vx` | `0.30` | 前向指令 ≥ 该值 |
| `max_abs_vy` | `0.05` | 横移指令绝对值 ≤ 该值 |
| `max_abs_wz` | `1e-6` | 偏航指令绝对值严格小于该值 |

- $I_T$ 要求整个窗口都满足速度门控，且动作起止均为有效行走。沿用 V3 的支撑与姿态判定，排除摔倒、Edge LOCO 和 CORE。允许 Ground、Platform、APPROACH 及恢复后的有效直行。发生物理恢复的那一拍仍归 CORE。
- 环境复位、换段、进入 CORE 或门控中断会让对应环境重新计时。首次有效动作使用执行前的实际姿态作为锚点。LOCO 即使新段抽到相同速度也会重建窗口。平台同一计划的逐帧坐标重投影不视作换段，实际发布的指令仍要通过门控。
- 环形缓存以控制步推进，保存连续解包的相对航向，跨 PPO rollout 保持。2048 环境的 10 秒 FP32 历史约 3.91 MiB。只给奖励的窗口差值做角度回绕。原瞬时偏航速度跟踪保留。新增项直接加到单步回报，不乘 Fusion 的 0.70。已有 `transition_reward` 先除以 `dt`，Isaac RewardManager 再乘回 `dt`，最终仅缩放一次。50 Hz 下两项合计惩罚幅度上限为每步 0.01。
- Platform 原本仅保持 0.8–1.3 秒，普通恢复后跟随约 1.2 秒。保留这些时长，短片段可能只形成 1 秒窗口，较长窗口的样本主要来自 Ground。

## 3. Ground 指令

仅在 Ground 回合开头进行一次分配。原有 16 秒时限足以容纳最长 14 秒的特殊序列。以整控制步预留预算，先选转向时长，再选可完整执行的直行时长。若调整时限后最短序列也放不下，则使用原采样。特殊段结束后继续原有普通采样和可重复触发的 A–E 序列。指令切换不复位机器人，也不清空策略观测或历史动作。

| `env.v3.long_straight` 下的字段 | 默认值 | 含义 |
|---|---|---|
| `probabilities` | `[0.7,0.2,0.1]` | 原分布、长直行、转向后长直行 |
| `duration_s` / `speed` | `[6,12]` / `[0.4,1.2]` | 直行时长与 vx 范围，vy 和 wz 均为 0 |
| `anchor_fraction` / `anchors` | `0.5` / `[0.5,0.8,1.0,1.2]` | 半数速度在范围内均匀采样，半数在四档中等概率抽取 |
| `turn_s` / `turn_rate` | `[1,2]` / `[0.3,1.57]` | 转向时长与角速度幅值，正负各半 |
| `forward_turn_fraction` | `0.5` | 转向中半数附带随后直行的前向速度，其余原地转向 |

## 4. 训练日志

保留原有 UP、DOWN、恢复率、BC、AMP 和课程指标。新增 W&B 分组 `V33A1/`。

| 组内字段 | 统计口径 |
|---|---|
| `heading_drift_{1,2,5,10}s_deg` 与 `signed_heading_drift_{T}s_deg` | 本 rollout 内每个有效滚动窗口的绝对值均值与有符号均值，单位为度 |
| `signed_heading_drift_deg` / `mean_abs_heading_drift_deg` | 每个有效控制步相对当前直行起点的累计偏航，分别统计有符号和绝对值均值 |
| `mean_signed_yaw_rate` / `mean_abs_yaw_rate` | 世界竖直轴角速度，有符号和绝对值均值，rad/s |
| `lateral_deviation_{5,10}m` 与 `signed_lateral_deviation_{D}m` | 以直行起点和初始航向建立水平坐标系，前向投影首次越过实际 5 或 10 m 时线性插值横移，单位 m。左正右负，每段每个距离只计一次 |
| `heading_drift_{T}s_samples`、`lateral_deviation_{D}m_samples`、`straight_samples`、`yaw_rate_samples` | 各自有效样本数。无样本时不写对应误差均值 |
| `drift_reward_{1,2}s` 及同名 `_per_step` | 乘过 dt 的实际负奖励，分别按有效窗口数和全部环境控制步数平均 |
| `long_straight_sample_fraction` / `turn_to_straight_sample_fraction` | 特殊回合首个实际动作数占 Ground 回合起点数的比例，同时记录 `ground_start_count`、`long_straight_count`、`turn_to_straight_count` |

训练的滚动窗口有重叠。评测以每段开始为固定零点，宜用评测报告判断是否达标。长距离指标应同时看样本数、跟速误差和摔倒率，低速短段可能根本到不了 10 m。

## 5. 服务器运行

在 Isaac Lab 环境的仓库根目录执行。以下命令共用同一 Bash 会话的变量。

```bash
cd /root/gpufree-data/climb/instinct_xu
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
TASK=Instinct-Composable-Stage3-V33A1-PPO-995D-G1-v0
V321="$PWD/logs/instinct_rl/g1_composable_stage3_v321_ppo_995d/20261229_005058_Stage3V321_995D_finetune/model_8000.pt"
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --finetune_from_v321 "$V321" --max_iterations 1000 --logger wandb
```

首次微调可在末尾追加 `env.v3.drift.enabled=false` 关闭新奖励，或追加 `'env.v3.long_straight.probabilities=[1.0,0.0,0.0]'` 恢复原 Ground 采样。调整权重可用 `'env.v3.drift.weights=[0.25,0.0]'` 只保留短窗。

同版续训示例追加 500 轮。`--max_iterations` 是本次追加量。读取存档后从已有迭代号继续，恢复保存的本版实验配置。

```bash
read -r -p 'V3.3-A.1 完整 .pt 路径 > ' V33
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$V33")" --checkpoint "$(basename "$V33")" \
  --max_iterations 500 --logger wandb
```

## 6. Python MuJoCo

使用 `scripts/sim2sim/requirements.txt` 中的依赖。如跳过续训，请先设置 `V33` 为实际 V3.3-A.1 存档或运行目录。打开交互窗口后，按住 W 前进，Q/E 转向，空格停车，R 复位，L 调整限速。用 `--spawn ground` 或 `--spawn platform` 检查箱体过渡。

```bash
python scripts/sim2sim/play_height_995.py --checkpoint "$V33" \
  --spawn flat --speed 0.8 --yaw-rate 1.57
```

单模型评测和相同初始条件下的两模型对比均为无窗口运行。

```bash
python scripts/sim2sim/eval_heading.py --checkpoint "$V33" --labels V33A1
python scripts/sim2sim/eval_heading.py --checkpoint "$V321" "$V33" \
  --labels V321 V33A1 --output-dir logs/heading_eval
```

也可对比所有目标版本。先列 995D 模型，最后列使用原生观测和 RMS 的 368D Fusion。

```bash
read -r -p 'Stage 2 checkpoint > ' S2
read -r -p 'V3.1 checkpoint > ' V31
read -r -p 'Stage 1A Fusion checkpoint > ' FUSION
python scripts/sim2sim/eval_heading.py --checkpoint "$S2" "$V31" "$V321" "$V33" \
  --fusion-checkpoint "$FUSION" --labels Stage2 V31 V321 V33A1 Fusion
```

每个模型默认 12 次平地测试，四档速度 0.5、0.8、1.0、1.2 m/s 分别执行直接直行、左转后直行、右转后直行。从相同初始位姿静立 0.4 s，转向组先执行 ±1 rad/s 原地转向 1.5 s，然后持续直行 25 s。可用 `--turn-speed 0.6` 测试前进转向，或修改 `--turn-rate`、`--turn-seconds`、`--seconds`。直行时长至少 25 秒，摔倒提前结束。段间没有复位、反馈修正或参考接管。

每次新建 `logs/heading_eval/<时间戳>/`。

- `trajectories.csv` 保存世界 XY、连续解包的骨盆航向、期望与实际速度、直行局部位移及阶段。
- `summary.csv`、`summary.json`、`summary.md` 记录 1、2、5、10、20 s 累计偏航，5、10 m 横移，平均有符号和绝对偏航角速度、vx 跟踪 MAE 与摔倒情况。评测表中 `heading_drift_*` 和 `lateral_deviation_*` 是带符号值，CSV/JSON 另列 `abs_*`。摔倒帧保留在轨迹里，未达到时间或距离的结果留空。JSON 记录实验参数和模型路径。
- `figures/` 生成等比例 XY 轨迹、世界航向、期望与实际偏航角速度、分速度的累计偏航对比图，均输出 PNG 和 PDF。

训练后另行复测泛化实验六和七。以下实验七固定使用示范等高组合。

```bash
python scripts/sim2sim/eval_generalization.py --checkpoint "$V33" \
  --experiments 6 --trials 20 --seed 42 --workers 4
python scripts/sim2sim/eval_generalization.py --checkpoint "$V33" \
  --experiments 7 --up-heights 0.585843026638031 --down-heights 0.585843026638031 \
  --trials 20 --seed 42 --workers 4
```

验收目标为 5 / 10 秒偏航绝对值分别不超过 5° / 8°，5 / 10 米横移绝对值分别不超过 0.3 / 0.6 m。实验六完整成功率目标为 90% 以上，实验七示范等高组合为 70% 以上。以上均待正式训练后测量。

## 7. 代码与验证

| 位置 | 改动 |
|---|---|
| `scripts/instinct_rl/train.py`、`instinct_rl/runners/on_policy_runner.py` | 迁移参数、首训和同版续训分流 |
| `instinctlab/tasks/shadowing/perceptive/config/g1/` | `__init__.py` 注册任务，新增 `composable_v33a1_cfg.py`、`composable_v33a1_velocity.py`、`agents/instinct_rl_composable_v33a1_cfg.py` |
| `instinct_rl/algorithms/` | 导出 `composable_v33a1_ppo.py`，复用 V3.2.1 算法和损失 |
| `instinct_rl/composable_parkour/` | `v33a1_stage3.py`、`v33a1_drift.py`、`v33a1_commands.py` 实现行走门控、双窗口奖励与日志。`v32_checkpoint.py` 扩展迁移，`v32_commands.py` 区分普通与独立定时段的统计 |
| `scripts/sim2sim/` | 新增 `eval_heading.py`、`heading_report.py`，`play_height_995.py` 和 `policy.py` 识别新目录与 1.2 m/s 前向上限 |
| `scripts/tests/` | 新增 `test_v33a1_drift.py`、`test_v33a1_commands.py`、`test_v33a1_checkpoint.py`、`test_sim2sim_heading.py` |

CPU 共通过 41 个测试，其中新增 11 个。未启动 Isaac Sim 或正式训练，未使用服务器实际权重。测试覆盖范围如下。

- 4 项偏航测试覆盖 50/100 步生效、跨 rollout、跨 ±π、多周解包、局部复位、同值换段、速度边界、距离插值、真实 Climb58 缓存下的模式门控和 dt 缩放。
- 6 项指令测试含 10 万条 Ground 起点、速度锚点、左右转、时长预算、非 Ground 隔离与原序列重复触发。
- 6 项训练状态测试含小模型的完整 V3.2.1 迁移、首次 PPO 更新、删除源文件后的独立续训与旧版回归。
- 13 项播放器和评测测试含真实 MuJoCo 无窗口运行。以合成的 Stage 2、V3.3-A.1、Fusion 权重各执行三种直行计划，检查多模型输出、报表和图表。另用合成轨迹检查长时间偏转与未完成窗口。
- 12 项 V3.2.1 指令、指标及 MuJoCo 回归测试。另通过 21 组 CLI 参数组合检查和 `scripts/check_repo.py` 的 475 个 Python 文件、47 个 Gym 注册及资源检查。
