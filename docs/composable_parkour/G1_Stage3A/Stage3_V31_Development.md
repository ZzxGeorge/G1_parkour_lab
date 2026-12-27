# G1 Composable Parkour · Stage 3 V3.1 开发记录

本版针对 [V3](Stage3_V3_Development.md) 在 PPO 更新后上台恢复率下降、双手支撑后右膝卡在台沿的现象。独立任务为 `Instinct-Composable-Stage3-V31-PPO-995D-G1-v0`，输出到 `logs/instinct_rl/g1_composable_stage3_v31_ppo_995d/`。首轮使用原始 Stage 2 的 995D 学生权重，V3 的 `model_4500.pt` 留作对照。

## 服务器运行

在已激活 Isaac Lab 环境的仓库根目录执行。首训输入 Stage 2 模型文件路径。Fusion 默认路径与 V3 相同，若服务器另有存放位置，修改下方环境变量。示例启用 W&B，使用 TensorBoard 时将 `--logger wandb` 换为 `--logger tensorboard`。

```bash
TASK=Instinct-Composable-Stage3-V31-PPO-995D-G1-v0
read -r -p 'Stage 2 学生模型文件路径 > ' STUDENT
export STAGE3A_FUSION_CHECKPOINT="$PWD/logs/instinct_rl/g1_unified_omni_loco_amp_fusion/20261223_104834_G1OmniLocoAMP_Fusion_v1_fusion_v1_from20261223_000405/model_31000.pt"
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --init_checkpoint "$STUDENT" --max_iterations 1500 --logger wandb
```

续训示例追加 500 轮。若从第 1000 轮恢复，结束时累计 1500 轮。只接受 `stage3_v31_version=1`。启动时先恢复环境和算法选项，再加载 PPO、冻结教师、归一化、预热计数、课程、判别器及优化器、正式回放池。与 V3 一样，仿真回合和 AMP 负样本池重新开始。预热中断时保留已经确认的成功数据，丢弃未完成的临时轨迹。

```bash
TASK=Instinct-Composable-Stage3-V31-PPO-995D-G1-v0
read -r -p 'V3.1 模型文件绝对路径 > ' MODEL
export G1_FUSION_MANIFEST="$PWD/data/amp_fusion/v1/manifest.json"
bash train.sh --task "$TASK" --headless --num_envs 2048 \
  --resume --load_run "$(dirname "$MODEL")" --checkpoint "$(basename "$MODEL")" \
  --max_iterations 500 --logger wandb
```

MuJoCo 仅用学生 Actor 和 policy RMS。省略 `--checkpoint` 可交互选择。G / T 切换地面与台面，R 复位，WASD 平移，QE 转向，空格停车，L 调整速度上限。

```bash
read -r -p 'V3.1 模型文件或运行目录 > ' MODEL
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" --spawn ground --speed 0.8
python scripts/sim2sim/play_height_995.py --checkpoint "$MODEL" --spawn platform --speed 0.8
```

## 配置与消融

沿用单策略、995D 观测、29 维动作、原始 Climb58 示范、50 Hz 时钟、LOCOMOTION / CORE、CORE 扰动、恢复后实时接管。LOCO / UP / DOWN 保持 35% / 30% / 35%，保留原课程、地形、Fusion AMP 和行走物理奖励。每轮 24 步，PPO 每轮 3 × 4 个 minibatch，学习率 3e-5。默认 2048 环境、1500 轮，含 300 轮 Critic Warmup，每 250 轮存档。

| Hydra 参数 | 默认值 | 用途 |
|---|---:|---|
| `env.v3.up_core_timeout_enabled` | `true` | UP 停滞时真实终止 |
| `env.v3.up_core_grace_s` | 0.5 | 参考尾帧之后允许恢复的秒数 |
| `env.v3.reference.up_edge_tracking_enabled` | `true` | UP 腕、右膝、踝加入入口边缘 x/z 约束 |
| `env.v3.reference.up_edge_tracking_alpha` | 0.5 | 边缘误差混合比例 |
| `env.v3.up_early_entry` | `false` | 同时切换 UP 触发距离和 CORE 参考起点 |
| `agent.algorithm.split_skill_bc` | `true` | UP 和 DOWN 各自按有效样本平均 |
| `agent.algorithm.walk_bc_coef` | 1.0 | 沿用 Fusion 行走监督 |
| `agent.algorithm.up_bc_coef` | 0.50 | 分方向 UP BC |
| `agent.algorithm.down_bc_coef` | 0.25 | 分方向 DOWN BC |
| `agent.algorithm.skill_keep_coef` | 0.25 | 仅合并 BC 消融使用 |
| `agent.algorithm.replay_enabled` | `true` | 成功回放池总开关 |
| `agent.algorithm.replay_capacity` | 16384 | 正式池的动作样本数 |
| `agent.algorithm.replay_batch_size` | 256 | 每个 PPO minibatch 的回放样本数 |
| `agent.algorithm.replay_coef` | 0.25 | 回放 MSE 权重 |
| `agent.algorithm.replay_collect_during_warmup` | `true` | 只在预热期间收集，关闭后不新建成功样本 |

消融从相同 Stage 2 模型初始化，把对应选项直接附在首训命令末尾。续训以存档设置为准。

| 实验 | 追加参数 |
|---|---|
| 恢复 V3 全局截止机制 | `env.v3.up_core_timeout_enabled=false` |
| 恢复 V3 合并 Skill BC | `agent.algorithm.split_skill_bc=false` |
| 完全关闭成功回放 | `agent.algorithm.replay_enabled=false` |
| 只收集回放，禁用回放梯度 | `agent.algorithm.replay_coef=0.0` |
| 恢复原相对骨盆跟踪 | `env.v3.reference.up_edge_tracking_enabled=false` |
| 提前开始上台 | `env.v3.up_early_entry=true` |

## 训练时序和目标

- **UP 截止**。默认 0.40 m 触发，60 Hz 源帧 [90, 250] 映射到 50 Hz 缓存 [75, 208]，133 步参考加 25 步宽限，最迟在第 158 步判定。提前组为 0.58 m、[78, 250]、缓存 [65, 208]。两组均保留 REF 初始化帧，改变的是 CORE 触发点。DOWN 固定 0.20 m、[290, 350]。参考末端之后不再计算跟踪和在线 Skill BC。每步先判定真实物理恢复，末拍恢复仍得 +1。跌倒、错误越边、UP 未恢复超期合并为一次 −1 的终止事件，不乘 dt，不做超时价值回填。跌倒或错边与恢复重合时判失败。启动前停车、撤回、LOCO 和 DOWN 不触发新增截止。
- **动作监督**。学生始终接收实时指令。冻结 Stage 2 使用相同的原始扫描和历史，仅在独立副本中将三维指令换成入场指令，再用教师 RMS。在线 CORE 保留原有三维骨盆误差 <0.35 m、关节 RMSE <0.45 rad 和参考时间限制。每个 minibatch 先对 29 个动作维度取 MSE，再在各自有效样本内求均值，空组为 0。默认总目标为 `L_PPO + L_walk + 0.5 L_up + 0.25 L_down + 0.25 L_replay`。PPO 更新器对各项只加权一次。
- **成功回放**。预热保留探索，冻结 Actor 和探索标准差。UP REF 每拍暂存原始 995D 学生输入、Stage 2 确定性均值及 CORE 时钟，覆盖参考有效步，不受在线可信掩码影响。跨 rollout 等待首次物理恢复，包括宽限期内恢复，成功即入池，无需通过后续指令窗口。失败清空临时轨迹。固定容量 GPU 环形池在预热结束后冻结，按参考时刻排序后分层抽样。每次从原始回放输入出发只过一次学生 RMS，直接计算 Actor 均值梯度，不改变 PPO 当前分布。回放不进入 ratio、GAE、Critic 或 AMP。FP32 正式池约 64 MiB，预热暂存仅分配给 UP 环境，默认约 320 MiB，预热后释放。池为空时跳过回放损失。
- **边缘几何**。实测和参考均在真实入口局部系内，参考已包含目标高度修正。对双腕、右膝、双踝，将相对骨盆位置残差加上骨盆位置残差得到边缘残差，只取 x 和 z。各组使用 `exp(-((1-α) MSE_pelvis + α MSE_edge_xz) / σ²)`。原膝部相对项仍看双膝。腕、膝、踝尺度依次为 0.20、0.15、0.15 m。骨盆、重力、踝、腕、膝、关节、速度七组权重保持 0.15 / 0.15 / 0.20 / 0.15 / 0.10 / 0.20 / 0.05，跟踪率 1.5/s，每步上限 0.030。DOWN 沿用 V3 公式。未引入接触进度奖励、EREM 或镜像选择。

## 首轮诊断

1. 预热观察 `V31/replay/{buffer_size,successful_episodes,reference_phase_distribution/*}` 和 `Transition/up/ref/recovery_rate`。三个时段是 [0, 0.5)、[0.5, 1.5)、[1.5, 结束) 秒。预热结束后样本量与分布应固定，关注 `replay_mse` 和 `replay_weighted_loss`。
2. 分别看 `V31/up/{natural,near,ref}/`。`hand_contact_rate`、`right_knee_contact_rate`、`foot_on_platform_rate` 和 `core_timeout_rate` 以已结束、要求跨越且进入 CORE 的回合为分母。按真实接触与台面承重首次出现顺序锁存，`hand_to_knee_rate`、`knee_to_foot_rate`、`foot_to_recovery_rate` 各自以前一事件发生的回合为分母，允许同拍。无分母不报告对应条件概率。原 `timeout_rate` 只看原截止，需结合新指标。
3. 手撑住但膝未过时，联合观察 `hand_to_knee_rate`、`V31/up/tracking/edge_right_knee_error` 及同组 `edge_wrist_error`、`edge_ankle_error`，误差为有效跟踪帧 x/z RMS 的平均值，单位 m。恢复后查看 `post_support_failure_rate`、`post_response_failure_rate`、`post_both_failure_rate`、`post_fall_rate`、`post_wrong_edge_rate`。支撑和指令失败可能重叠，分母为已恢复且结束的回合。
4. `V31/bc/{up,down}/` 记录 `valid_samples`、`valid_fraction`、`root_error`、`joint_rmse`。UP 额外记录 `{early,middle,late}_valid_fraction`。可信率分母含已耗尽参考的 CORE，距离误差只统计有效参考时段。PPO 开始后记录各方向 minibatch 的平均 `mse` 和 `weighted_loss`。每 50 轮保留 `V3/bc` 梯度诊断，并分别报告上下台和回放的 `grad_norm_ratio`、`grad_cosine`。在线 BC 对比同一有效子集的 PPO 策略梯度，回放与当前整批策略梯度比较。

## 文件和验证范围

- `composable_v31_cfg.py`、`instinct_rl_composable_v31_cfg.py`、任务注册、`train.py` 和 `joint_config.py` 负责独立入口与恢复配置。`v31_stage3.py`、`v31_reference.py`、`v31_metrics.py`、`v31_replay.py` 和 `composable_v31_ppo.py` 实现新增行为。V3 及 Joint 共享模块只抽取复用接口，保留原任务默认值和原 checkpoint 标识。
- `scripts/sim2sim/play_height_995.py` 和 `policy.py` 接入菜单与版本。`scripts/tests/test_v31_*.py` 新增 16 项 CPU 测试，另有 24 项相关回归通过。涵盖真实 Climb58 缓存、边缘高度和坐标、超时优先级、分方向损失、跨 rollout 回放、冻结与恢复、PPO 梯度和 MuJoCo 加载器输出一致性。`scripts/check_repo.py` 识别 44 个任务，Runner 默认配置验证通过。
- CPU 集成测试使用合成权重和简化环境。未启动 Isaac Sim、正式训练或实机权重的可视回放。实际成功率、收集覆盖、GPU 峰值显存和训练吞吐需服务器验证。
