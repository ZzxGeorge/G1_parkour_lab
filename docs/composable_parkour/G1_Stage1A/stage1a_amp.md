# Composable Parkour · Stage 1A 全向 AMP 行走教师

本阶段只训练 G1 29DoF 平地教师。原五阶段命令见[基线指南](../../training_pipeline.md)，实现细节、数据覆盖、完整奖励表和验证记录见[开发报告](stage1a_amp_report.md)。跨仿真器验证见 [MuJoCo 键盘回放](stage1a_sim2sim.md)。

| 路线 | 训练 ID | Play ID | logs/instinct_rl 下的独立目录 |
| --- | --- | --- | --- |
| Baseline | `Instinct-Unified-OmniLoco-G1-v0` | `Instinct-Unified-OmniLoco-G1-Play-v0` | `g1_unified_omni_loco` |
| Composable Parkour | `Instinct-Unified-OmniLoco-AMP-G1-v0` | `Instinct-Unified-OmniLoco-AMP-G1-Play-v0` | `g1_unified_omni_loco_amp` |

AMP 训练与回放均使用独立的 `G1OmniLocoAmpEnv` 和 25 项行走奖励。当前版本保留原 `torso_link` 挂点、躯干航向和高度基准，只扫描前方 0～1.5 m、左右各 0.8 m，包含中线。步距 0.1 m，扫描点数为 16 × 17 = 272。Actor 输入为 272 维高程和 96 维指令与本体，输出 29 维动作。

训练默认对每个重置的环境独立以 50% 概率执行参考状态初始化（RSI）。命中 RSI 后，纯后退、纯左移、纯右移指令会分别匹配同方向的持续动作帧，其他指令在所选动作库中按帧均匀抽样。恢复全身姿态和速度，保留随机水平位置与偏航扰动。其余环境沿用原随机重置。训练按 TienKung-Lab 的行走配置使用最小二乘判别器（LSGAN）。单步奖励为 0.7 × 任务奖励 + 0.09 × 有界风格分数。Play 和评测沿用原来的初始状态分布，均不读取动作库。

当前奖励以天工的 24 项非周期行走奖励为基础，加上原有抬脚奖励。没有步态时钟或相位输入。G1 分别约束躯干和骨盆，直行和站立时允许横向踝距在 15–25 cm 内自由变化，侧移和明显转向时解除这项限制。静止指令下的膝关节奖励目标约为 0.281 rad。初始化、关节动作零点和运动中的膝关节自由度保持不变。具体权重和适配依据见[开发报告第 6 节](stage1a_amp_report.md#6-amp-独立行走奖励)。

`foot_clearance_reward` 权重保持 0.5。单脚支撑时，摆动脚相对支撑脚水平移动、两踝高度差接近 8 cm 可得分。无移动指令、双脚着地或双脚腾空时为零。查看 TensorBoard 的 `Episode_Reward/foot_clearance_reward/sum`，同时回放确认左右脚交替落地。该项不强制交替。

**切换动作库时从头训练。** 同库续训请再次指定相同的 `--amp_dataset`。采用相同混合库和 TK24 奖励的 CmdV3 可以续训到 CmdV4。恢复课程进度后保留新场景中已匹配的首条指令和 RSI 姿态。判别器输入为 140 维，使用在线统计和联合 Adam。旧版 BCE 权重只能用相同 368 维 Actor 的 Play 和评测入口加载，不能直接续训。旧全图 623 维 Actor 与本版不兼容。恢复时明确指定本版运行目录与 checkpoint。

## 1. 训练机与数据

下面的 Bash 命令从 Linux 仓库根目录执行。先检查 `git status -sb`，确认在 `main` 且本地工作区可以更新，再执行快进拉取。Git 归档的 117 条动作全部参与训练，权重仍由每台训练机独立保管。

```bash
conda activate isaaclab
git status -sb
git pull --ff-only origin main
git log -1 --oneline
nvidia-smi
python -P scripts/check_install.py
python scripts/check_repo.py
python scripts/instinct_rl/check_amp_configs.py --headless
```

`-P` 适用于训练机 Python 3.11，避免 `scripts/instinct_rl` 在安装检查时掩盖源码包。配置检查会启动 AppLauncher 并依次实例化两条路线的配置，不建场景。检查会先创建 AMP 配置并确认不会加载旧配置，再验证原 PPO 的指令、终止、执行器和策略接口不受影响，分别核验两条路线的奖励和扫描网格。AMP 的 272 个局部坐标应逐行对应原 527 点网格中 x ≥ 0 的部分。

### 随仓库拉取的动作

用 `--amp_dataset` 选择[动作库](../../../data/amp_locomotion/README.md)。训练和离线审计共用同一选项。判别器按所选库中的片段等概率预载，RSI 也只从这个库抽取姿态。

| 选项 | 训练启动输出 `formats` | 帧数 | 片内帧对 | 时长 |
| --- | --- | ---: | ---: | ---: |
| `mixed`（默认） | `{'php': 100, 'walkandrun': 17}` | 78,459 | 78,342 | 1,566.84 s |
| `walkandrun` | `{'walkandrun': 17}` | 7,417 | 7,400 | 148.00 s |

两种模式下 `rsi_candidates` 均为后退 1,245 帧、左移 487 帧、右移 484 帧。这三组候选都来自 WalkandRun。混合库下 PHP 占判别器专家片段的 85.47%，占全部 RSI 的约 72.44%。单库模式不读取 PHP。

```bash
MOTIONS="$PWD/data/amp_locomotion"
DATASET=walkandrun  # 改为 mixed 使用混合库
AMP_MOTION_DIR="$MOTIONS" python scripts/tools/audit_amp_motions.py --amp_dataset "$DATASET"
AMP_MOTION_DIR="$MOTIONS" python -B -m unittest discover -s scripts/tests
```

未设置 `AMP_MOTION_DIR` 时默认读取 `data/amp_locomotion`。旧命令若将路径设为 `WalkandRun/`，仍按其父目录定位数据，具体来源由 `--amp_dataset` 选择。训练只检查所选子目录的文件数量和格式，拒绝缺失来源或分号多路径。完整单元测试需两组原始数据。PHP 的 2,606 帧超限踝角在内存中按 Rev10 硬限位处理，再计算关节速度与末端位置。显式 `--path` 可单独审计原始文件。原始 PHP 资源和授权说明见[资产文档](../../assets.md)。

### CmdV4 指令课程

- 机体系纵向范围 −0.5～1.5 m/s，横移 ±0.5 m/s，偏航 ±1.5 rad/s。重置和到期换令都按八类抽样。站立 15%、纯前进 20%、原地转向 15%、低速微调 10%、全向混合 20%、纯后退 10%、纯左移 5%、纯右移 5%。
- 三类新增指令只设置一个平移轴，偏航为零。速度幅值有 75% 在 0.15～0.50 m/s 内均匀抽取，25% 取评测点 0.50 m/s。仅重置时执行 RSI，定时换令保留当前机器人状态。
- 计划总长为每个环境 492,000 个控制步，即 20,500 轮 × 24 步。换令时限从 5～10 s 线性过渡到 2～5 s。可在训练命令末尾用 `env.commands.base_velocity.curriculum_steps=492000` 指定基准。单次 `--max_iterations` 只控制运行轮数。续训保持相同基准。
- 查看 `Train/Commands/steps`、`progress`、`hold_min_s`、`hold_max_s`。同前缀下 `reset_count` 和 `timed_count` 分别统计重置及定时换令。`reset/*` 与 `timed/*` 是各类计数，`sent/*` 按实际控制步统计。短窗口的换令次数与指令持续时间不同，类别占比应汇总多轮计数再计算。

## 2. 单卡冒烟与基线保护

选择空闲物理卡。以下命令假设物理卡 0 可用，进程内将其映射为 `cuda:0`。若已由调度器分配单卡，沿用它设置的可见设备，不覆盖调度器的分配。不要开启 `--distributed`。下面的命令按顺序单独运行。

```bash
GPU=0
TRAIN=Instinct-Unified-OmniLoco-AMP-G1-v0
PLAY=Instinct-Unified-OmniLoco-AMP-G1-Play-v0
ROOT="$PWD/logs/instinct_rl/g1_unified_omni_loco_amp"

CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --amp_dataset "$DATASET" --headless --num_envs 32 --max_iterations 20 --run_name smoke_amp
```

检查 `[A1 PASS] G1 AMP teacher policy=368, front_rays=272`、动作库计数、`Train/amp_updates`、D 两类输出和有限损失。20 轮产生 `model_20.pt` 及同目录的 `params/agent.yaml`、`params/env.yaml`。此权重仅供链路测试。将下面的目录名换成实际值。原加载器使用正则前缀匹配，因此对默认只含字母、数字和下划线的目录与模型名加结束锚点。自定义名称含正则特殊字符时需转义。

默认启动应打印 `[AMP] LSGAN RSI=0.5, style coefficient=0.3, task lerp=0.7`。有效策略帧对进入回放池后，`Train/amp_updates` 每轮为 20，`Train/AMP/replay_size` 上限为 100,000。对比 `Step/AMP/task_weighted` 与 `Step/AMP/style_weighted`，二者之和应等于 `Step/AMP/mixed_reward`。训练入口原生的任务奖励日志不含风格项。汇总多轮 `Train/AMP/rsi_count` 除以 `Train/AMP/reset_count` 应接近 0.5。同前缀下分别汇总 `rsi_backward_count`、`rsi_side_left_count`、`rsi_side_right_count`，各除以汇总的 `rsi_count`。按动作帧标签计，混合库预期约为 11.29%、5.52%、5.51%，单库预期约为 23.63%、10.35%、10.39%，含均匀采样时抽中的帧。结合 `Train/Commands/sent/` 下的 `backward`、`side_left`、`side_right` 观察实际指令占比，并比较各方向跟踪误差及早期摔倒率。

```bash
SMOKE_RUN="$ROOT/<实际冒烟目录名>"
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --amp_dataset "$DATASET" --headless --num_envs 32 --resume \
  --load_run "${SMOKE_RUN}$" --checkpoint 'model_20\.pt$' --max_iterations 2 --run_name smoke_resume
```

续训应在新目录得到 `model_22.pt`。读取 `model_20.pt` 时应提示 `[AMP commands] restored step 480/492000`，两轮后为 528 步。还可在独立目录回归旧任务，确认不需要 AMP 数据。旧任务烟测不必与 AMP 并行。

```bash
env -u AMP_MOTION_DIR CUDA_VISIBLE_DEVICES="$GPU" bash train.sh \
  --task Instinct-Unified-OmniLoco-G1-v0 --headless --num_envs 32 --max_iterations 2 \
  --logroot "$PWD/logs/amp_checks/baseline" --run_name baseline_smoke
```

## 3. 正式训练与续训

以下为后续手动启动的预算命令。本次未启动。先完成单卡冒烟、短续训和旧任务回归。4096 个环境如显存不足，先降到 2048 或 1024，记录实际并行数。降低并行数会改变每轮样本数。

```bash
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --amp_dataset "$DATASET" --headless --num_envs 4096 --max_iterations 20500 --seed 42
```

首次训练不传 `--resume` 或 `--init_checkpoint`。每轮 24 步，保存间隔 500 轮，并在退出循环时保存最终权重。混合库新运行默认位于 `$ROOT/<时间戳>_G1OmniLocoAMP_TK24_Front_CmdV4_Clearance_RSI_amp_obs368_scale1_php100_walk17_lsgan/`。单库后缀为 `amp_obs368_scale1_walk17_lsgan`。自定义 `--run_name` 时仍可在 `params/agent.yaml` 的 `algorithm.amp_dataset` 核对数据源。原纯 PPO 仍使用原 ID 和原实验目录。

对照实验分别在上述命令末尾选择一组参数，保持种子和并行数相同。

- 保持任务混合权重为 0.7，只将风格上限减半至 0.045，追加 `--run_name lsgan_half_style agent.algorithm.discriminator_reward_coef=0.15`。
- 关闭 RSI，保留默认的 0.09 风格上限，追加 `--run_name lsgan_no_rsi env.rsi_probability=0.0`。
- 提高任务混合权重至 0.8，风格上限相应变为 0.06，追加 `--run_name lsgan_task80 agent.algorithm.amp_task_reward_lerp=0.8`。
- 恢复静止时的原默认腿姿目标，追加 `--run_name default_idle_legs env.rewards.joint_deviation_legs.params.pose_scale=1.0`。
- 关闭横向踝距限制并保留三维最小间距，追加 `--run_name free_width env.rewards.feet_y_distance.weight=0.0`。
- 关闭抬脚奖励，追加 `--run_name no_clearance env.rewards.foot_clearance_reward.weight=0.0`。
- 关闭风格项和 RSI，追加 `--run_name amp_zero agent.algorithm.discriminator_reward_coef=0.0`。此时完整保留任务奖励，跳过动作库和判别器，沿用 AMP 配置的 Adam 和 0.005 熵系数。

仅改变系数无法复现旧版 BCE 实验。对照时使用同一套 Play 评测指令、相同的随机种子和并行数，单独记录早期摔倒率、稳态速度误差与支撑腿膝角。

恢复时指定相同版本的 LSGAN 运行和模型，核对 `params/agent.yaml` 的数据源和 `params/env.yaml` 的奖励配置，保持奖励、动作库及判别器结构一致。联合优化器、在线统计和指令课程会恢复，策略回放池重新积累。以下示例追加 1000 轮，写入新目录。若训练机重开终端，先重新设置上面的路径、任务及 `DATASET` 变量。

```bash
AMP_RUN="$ROOT/<实际正式训练目录名>"
CUDA_VISIBLE_DEVICES="$GPU" AMP_MOTION_DIR="$MOTIONS" bash train.sh \
  --task "$TRAIN" --amp_dataset "$DATASET" --headless --num_envs 4096 --resume \
  --load_run "${AMP_RUN}$" --checkpoint 'model_20500\.pt$' --max_iterations 1000
```

## 4. 回放、评测、支撑状态采集

AMP Play 使用 PPO 推理加载器，默认关闭策略观测噪声与随机推扰，无需动作库。使用 Play 的 Python 配置，省略 `--agent_cfg`、`--env_cfg`，以免重新加载训练专用配置。示例轮数只用于定位文件。

```bash
CUDA_VISIBLE_DEVICES="$GPU" bash play.sh --task "$PLAY" \
  --load_run "${AMP_RUN}$" --checkpoint 'model_20500\.pt$' --num_envs 4
```

定量评测在同一协议下分别运行两次。评测会校验实验名称，并用通用 `TeacherAdapter` 对比同一批输入的归一化和动作均值。JSON 的 `stage2_adapter` 应报告 AMP 的 `policy_dim=368`、`height_scan_dim=272` 或 Baseline 的 `policy_dim=623`、`height_scan_dim=527`。先用小副本数测试冒烟权重时，将 `CKPT` 设为 `"$SMOKE_RUN/model_20.pt"`，使用不同的输出目录和 `--replicas 2`。正式对照时按下例使用 32 个副本。旧权重须来自原 OmniLoco 行走实验。

```bash
CKPT="$AMP_RUN/model_20500.pt"
PPO_CKPT="$PWD/logs/instinct_rl/g1_unified_omni_loco/<原教师目录名>/model_20500.pt"
OUT="$PWD/logs/amp_eval/$(date +%Y%m%d_%H%M%S)"
SRC="$PWD/source/instinctlab:$PWD/source/instinct_rl${PYTHONPATH:+:$PYTHONPATH}"

CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$SRC" python scripts/instinct_rl/eval_amp_loco.py \
  --headless --task "$PLAY" --checkpoint "$CKPT" --seed 42 --replicas 32 \
  --output "$OUT/amp.json" --states "$OUT/amp_walk.npz"

CUDA_VISIBLE_DEVICES="$GPU" PYTHONPATH="$SRC" python scripts/instinct_rl/eval_amp_loco.py \
  --headless --task Instinct-Unified-OmniLoco-G1-Play-v0 --checkpoint "$PPO_CKPT" \
  --seed 42 --replicas 32 --output "$OUT/ppo.json"
```

输出文件使用独占新建。两份报告先核对 `initial_state_sha256`、`push_delta_v_xy_world` 和副本数，再分别比较站稳、低速、前后左右、原地转向、组合指令、停走、急减速、左右 90° 转弯、受推恢复。关注摔倒率和完整回合数，避免只看幸存样本误差。多个种子应各用独立输出目录。JSON 的 `task_reward` 记录当前评测环境的奖励类与权重。`task_return` 不含风格项，且两条路线的计算公式不同，不能据此给新旧策略排名。跨路线比较应看相同的速度误差、摔倒率、足滑、动作变化、停车和恢复指标。

`--states` 可省略。采集文件只保留前进组成功轨迹中的支撑候选。按 `support` 区分左单支撑 1、右单支撑 2、双支撑 3。保留了环境相对位置、世界系 wxyz 姿态、质心与骨盆原点速度、角速度、关节状态与顺序、动作、指令、触地力、步号、副本和来源权重。以后用于过渡研究前，仍需核验落足与可靠性。本轮没有添加越障监督。

## 5. 后续教师接口

保留精确的 `model_*.pt`、`params/agent.yaml` 和 `params/env.yaml`。原 [Stage 2 Hist5](../../training_pipeline.md) 仍要求 623 维行走教师观测，不能直接传入 368 维 AMP 权重。评测通过只说明通用加载器能按相应宽度读取教师。

未来接入新路线 Stage 2 时，应使用相同的躯干前向扫描，或从同一坐标系、顺序和高度基准的未归一化全图中逐行提取前向列，再拼接原顺序的 96 维指令与本体并使用新教师的归一化器。当前没有改动 Baseline 的 Stage 2 至 5。
